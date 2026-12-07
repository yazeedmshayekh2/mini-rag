"""Shared fixtures for contract tests: every test runs once per database backend."""

import asyncio
import functools
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import AsyncContextManager

import pytest
from sqlalchemy import NullPool, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine

from src.domain.errors import DatabaseUnavailableError
from src.helpers.config import get_settings
from src.stores.database.DatabaseInterface import Database

from src.domain.entities import Asset


# ---------- one "builder" per backend: gives a fresh, empty database, then cleans up ----------
@asynccontextmanager
async def mongo_backend() -> AsyncIterator[Database]:
    from pymongo import AsyncMongoClient  # lazy: only loaded if this backend runs
    from src.stores.database.mongo.MongoDatabase import MongoDatabase

    url = get_settings().MONGO_URL
    name = f"contract_{uuid.uuid4().hex[:8]}"  # unique per test -> full isolation

    async with MongoDatabase(url=url, db_name=name) as database:
        try:
            await database.ensure_schema()
            yield database
        finally:
            admin = AsyncMongoClient(url)
            await admin.drop_database(name)
            await admin.close()


POSTGRES_TEST_DB = "minirag_contract"  # NEVER the dev database: every test empties it


@functools.cache  # once per test run
def prepare_postgres_test_db() -> str:
    """(Re)create an empty test database and migrate it to head. Returns its URL."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import make_url

    base_url = get_settings().POSTGRES_URL
    if not base_url:
        raise DatabaseUnavailableError("POSTGRES_URL is not set")

    async def recreate() -> None:
        # CREATE/DROP DATABASE cannot run inside a transaction -> AUTOCOMMIT
        engine = create_async_engine(base_url, isolation_level="AUTOCOMMIT")
        try:
            async with engine.connect() as conn:
                await conn.execute(
                    text(f'DROP DATABASE IF EXISTS "{POSTGRES_TEST_DB}" WITH (FORCE)')
                )
                await conn.execute(text(f'CREATE DATABASE "{POSTGRES_TEST_DB}"'))
        finally:
            await engine.dispose()

    asyncio.run(recreate())

    test_url = (
        make_url(base_url)
        .set(database=POSTGRES_TEST_DB)
        .render_as_string(hide_password=False)
    )
    alembic_cfg = Config()  # no alembic.ini -> Alembic leaves pytest's logging alone
    alembic_cfg.set_main_option(
        "script_location", "src/stores/database/postgres/migrations"
    )
    alembic_cfg.attributes["url"] = test_url
    command.upgrade(alembic_cfg, "head")  # the REAL migrations, not create_all()
    return test_url


@asynccontextmanager
async def postgres_backend() -> AsyncIterator[Database]:
    from src.stores.database.postgres.PostgresDatabase import PostgresDatabase

    try:
        # runs in a worker thread: it uses asyncio.run(), which can't nest in pytest's loop
        url = await asyncio.to_thread(prepare_postgres_test_db)
    except (OSError, SQLAlchemyError) as e:
        raise DatabaseUnavailableError(str(e)) from e

    # empty every table BEFORE the test: full isolation, and fast (no new database per test)
    engine = create_async_engine(url, poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE projects, assets, chunks CASCADE"))
    await engine.dispose()

    async with PostgresDatabase(url=url) as database:
        await database.ensure_schema()  # also proves ensure_schema accepts a migrated DB
        yield database


BACKENDS: dict[str, Callable[[], AsyncContextManager[Database]]] = {
    "mongo": mongo_backend,
    "postgres": postgres_backend,
}


# ---------- the parametrized fixture: pytest runs each test once per key above ----------
@pytest.fixture(params=list(BACKENDS))
async def database(request) -> AsyncIterator[Database]:
    async with AsyncExitStack() as stack:
        try:
            db = await stack.enter_async_context(BACKENDS[request.param]())
        except DatabaseUnavailableError:
            pytest.skip(f"{request.param} is not reachable")
        yield db


@pytest.fixture
def projects(database):
    return database.projects()


@pytest.fixture
def assets(database):
    return database.assets()


@pytest.fixture
def chunks(database):
    return database.chunks()


@pytest.fixture
async def project_id(projects) -> str:
    """A real project to attach assets/chunks to; returns its internal id."""
    return (await projects.get_or_create("contract1")).id


@pytest.fixture
async def asset_id(assets, project_id) -> str:
    """A real asset inside project_id; returns its internal id."""
    saved, _ = await assets.create_or_get_by_hash(
        Asset(
            asset_project_id=project_id,
            asset_type="file",
            asset_name="a.txt",
            asset_content_hash="h1",
        )
    )
    return saved.id
