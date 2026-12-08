"""Engine (connection pool) and session factory. Created once per app by PostgresDatabase."""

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
