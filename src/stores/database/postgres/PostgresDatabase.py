from .session import SafeSessions, make_engine, make_session_factory

from pathlib import Path

from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.domain.errors import DatabaseUnavailableError


from ..DatabaseInterface import Database

from .PostgresProjectRepository import PostgresProjectRepository
from .PostgresChunkRepository import PostgresChunkRepository
from .PostgresAssetRepository import PostgresAssetRepository

from .session import make_engine, make_session_factory

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class PostgresDatabase(Database):
    def __init__(self, url: str):
        self._url = url
        self._engine: AsyncEngine | None = None
        self._sessions: async_sessionmaker[AsyncSession] | None = None

    # ---------- lifecycle ----------
    async def connect(self) -> None:
        self._sessions = SafeSessions(make_session_factory(self._engine))
        self._engine = make_engine(self._url)
        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except (SQLAlchemyError, OSError) as e:  # OSError: server down / refused
            await self._engine.dispose()
            raise DatabaseUnavailableError(f"PostgreSQL unreachable: {e}") from e

        self._sessions = make_session_factory(self._engine)

    async def ensure_schema(self):
        """VERIFY the schema is at the latest migration. Never creates or changes it."""
        expected = ScriptDirectory(str(MIGRATIONS_DIR)).get_current_head()
        async with self._engine.connect() as conn:
            current = await conn.run_sync(
                lambda sync_conn: MigrationContext.configure(
                    sync_conn
                ).get_current_revision()
            )
        if current != expected:
            raise RuntimeError(
                f"Database schema is at revision {current!r}, the code expects {expected!r}. "
                "Run: uv run python -m alembic upgrade head"
            )

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()

    # ---------- repositories ----------
    def projects(self) -> PostgresProjectRepository:
        return PostgresProjectRepository(self._sessions)

    def assets(self) -> PostgresAssetRepository:
        return PostgresAssetRepository(self._sessions)

    def chunks(self) -> PostgresChunkRepository:
        return PostgresChunkRepository(self._sessions)
