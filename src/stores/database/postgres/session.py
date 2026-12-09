"""Engine (connection pool) and session factory. Created once per app by PostgresDatabase."""

from contextlib import asynccontextmanager
from typing import AsyncContextManager, AsyncGenerator

from sqlalchemy.exc import DBAPIError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from src.domain.errors import DatabaseUnavailableError

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def make_engine(url: str) -> AsyncEngine:
    return create_async_engine(
        url,
        pool_size=5,  # connections kept open and ready
        max_overflow=10,  # extra ones allowed during a burst (closed afterwards)
        pool_pre_ping=True,  # test a connection before lending it: survives DB restarts
        pool_recycle=1800,  # replace connections older than 30 min
    )


def make_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False: objects stay readable after commit (see below)
    return async_sessionmaker(engine, expire_on_commit=False)


@asynccontextmanager
async def _unavailable_as_domain_error(
    session_cm: AsyncContextManager[AsyncSession],
) -> AsyncGenerator[AsyncSession]:
    try:
        async with session_cm as session:
            yield session
    except (OSError, PoolTimeoutError) as e:  # server down, refused, or pool exhausted
        raise DatabaseUnavailableError(f"PostgreSQL unavailable: {e}") from e
    except DBAPIError as e:
        if e.connection_invalidated:  # the connection died in the middle of a query
            raise DatabaseUnavailableError(f"PostgreSQL unavailable: {e.orig}") from e
        raise  # a real SQL problem (e.g. IntegrityError): let the repository handle it


class SafeSessions:
    """Wraps the session factory: losing the database becomes DatabaseUnavailableError."""

    def __init__(self, factory: async_sessionmaker[AsyncSession]):
        self._factory = factory

    def __call__(self) -> AsyncContextManager[AsyncSession]:
        return _unavailable_as_domain_error(self._factory())

    def begin(self) -> AsyncContextManager[AsyncSession]:
        return _unavailable_as_domain_error(self._factory.begin())
