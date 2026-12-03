"""Shared fixtures for contract tests: every test runs once per database backend."""

import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import AsyncContextManager

import pytest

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


BACKENDS: dict[str, Callable[[], AsyncContextManager[Database]]] = {
    "mongo": mongo_backend,
    # "postgres": postgres_backend,   <- Phase B adds ONE line here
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
