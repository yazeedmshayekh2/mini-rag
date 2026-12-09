"""Losing PostgreSQL after startup must become DatabaseUnavailableError, not a crash."""

import pytest

from src.domain.errors import DatabaseUnavailableError
from src.stores.database.postgres.PostgresProjectRepository import (
    PostgresProjectRepository,
)
from src.stores.database.postgres.session import (
    SafeSessions,
    make_engine,
    make_session_factory,
)

NOTHING_LISTENS_HERE = "postgresql+asyncpg://user:pass@127.0.0.1:1/none"


async def test_unreachable_database_becomes_a_domain_error():
    engine = make_engine(NOTHING_LISTENS_HERE)
    projects = PostgresProjectRepository(SafeSessions(make_session_factory(engine)))
    try:
        with pytest.raises(DatabaseUnavailableError):
            await projects.get_by_public_id("p1")
        with pytest.raises(DatabaseUnavailableError):
            await projects.get_or_create("p1")
    finally:
        await engine.dispose()
