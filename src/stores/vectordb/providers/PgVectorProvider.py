import logging
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    Column,
    ColumnElement,
    Index,
    MetaData,
    Table,
    Text,
    delete,
    func,
    or_,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.schema import CreateIndex, CreateTable, DropTable

from src.stores.database.postgres.session import make_engine

from ..VectorDBEnums import DistanceMetric
from ..VectorDBExceptions import (
    CollectionConfigMismatchError,
    CollectionNotFoundError,
    VectorDimensionMismatchError,
    VectorStoreConnectionError,
    VectorStoreError,
)
from ..VectorDBInterface import VectorStore
from ..VectorDBSchemas import (
    CollectionInfo,
    CollectionSpec,
    MetadataFilter,
    RetrievedChunk,
    SearchQuery,
    VectorRecord,
)

logger = logging.getLogger(__name__)

SCHEMA = "vectors"  # our own drawer: Alembic only manages the "public" one

# Postgres error codes we understand
UNDEFINED_TABLE = "42P01"
WRONG_VECTOR_SIZE = "22000"


def _table(name: str, vector_size: int | None = None) -> Table:
    """Describe a collection's table. The size is only needed to CREATE it."""
    return Table(
        name,
        MetaData(schema=SCHEMA),
        Column("project_id", Text, primary_key=True),
        Column("record_id", Text, primary_key=True),
        Column("embedding", VECTOR(vector_size), nullable=False),
        Column("text", Text, nullable=False),
        Column("metadata", JSONB, nullable=False),
    )


class PgVectorProvider(VectorStore):
    def __init__(self, url: str):
        self._url = url
        self._engine: AsyncEngine | None = None

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None

    @property
    def engine(self) -> AsyncEngine:
        if self._engine is None:
            raise VectorStoreConnectionError(
                "PgVectorProvider is not connected; call connect() first"
            )
        return self._engine
