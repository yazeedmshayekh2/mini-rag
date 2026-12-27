import logging
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager

from itertools import batched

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
    cast,
)
from sqlalchemy.dialects.postgresql import JSONB, TSQUERY, TSVECTOR, insert
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.schema import CreateIndex, CreateTable, DropTable

from src.stores.llm.text_utils import normalize_for_embedding, remove_stopwords
from src.stores.database.postgres.session import make_engine

from ..VectorDBEnums import DistanceMetric
from ..VectorDBExceptions import (
    CollectionConfigMismatchError,
    CollectionNotFoundError,
    VectorDimensionMismatchError,
    VectorStoreConnectionError,
    VectorStoreError,
)
from ..KeywordSearchInterface import KeywordSearch
from ..VectorDBInterface import VectorStore
from ..VectorDBSchemas import (
    CollectionInfo,
    CollectionSpec,
    KeywordQuery,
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

ROWS_PER_INSERT = 500
TEXT_CONFIG = "simple"  # exact words, no stemming: our text mixes Arabic and English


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
        Column("search_vector", TSVECTOR),  # NULL until the row is indexed again
    )


class PgVectorProvider(VectorStore, KeywordSearch):
    def __init__(self, url: str):
        self._url = url
        self._engine: AsyncEngine | None = None

    async def connect(self) -> None:
        self._engine = make_engine(url=self._url)
        try:
            async with self._engine.connect() as conn:
                ready = await conn.scalar(
                    text(
                        "SELECT to_regtype('vector') IS NOT NULL"
                        " AND to_regnamespace(:schema) IS NOT NULL",
                    ),
                    {"schema": SCHEMA},
                )

                if not ready:
                    await self.close()
                    raise VectorStoreError(
                        "pgvector is not set up: run 'alembic upgrade head'"
                    )

                logger.info("Connect to PostgresSQL (pgvector)")

        except (SQLAlchemyError, OSError) as e:
            await self.close()
            raise VectorStoreConnectionError(f"Cannot reach PostgreSQL: {e}") from e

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

    async def ensure_collection(self, spec: CollectionSpec) -> None:
        if spec.distance is not DistanceMetric.COSINE:
            raise ValueError("PgVectorProvider supports only cosine distance")

        table = _table(spec.name, spec.vector_size)

        vector_index = Index(
            f"ix_{spec.name}_embedding",
            table.c.embedding,
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        )

        add_search_vector = text(
            f'ALTER TABLE {SCHEMA}."{spec.name}"'
            " ADD COLUMN IF NOT EXISTS search_vector tsvector"
        )

        words_index = Index(
            f"ix_{spec.name}_search_vector",
            table.c.search_vector,
            postgresql_using="gin",
        )

        async with self._errors(), self.engine.begin() as conn:
            # two workers starting together: the second waits for the first
            await conn.execute(
                select(func.pg_advisory_xact_lock(func.hashtext(spec.name)))
            )
            await conn.execute(CreateTable(table, if_not_exists=True))
            await conn.execute(add_search_vector)  # new
            await conn.execute(CreateIndex(vector_index, if_not_exists=True))
            await conn.execute(CreateIndex(words_index, if_not_exists=True))  # new

            missing_cards = await conn.scalar(
                select(func.count()).where(table.c.search_vector.is_(None))
            )

            if missing_cards:
                logger.warning(
                    "Collection '%s' has %d chunks without a word index: "
                    "re-index them with force to use keyword search",
                    spec.name,
                    missing_cards,
                )

        info = await self.get_collection_info(spec.name)
        if info.vector_size != spec.vector_size:
            raise CollectionConfigMismatchError(
                f"Collection '{spec.name}' has size={info.vector_size}; "
                f"expected size={spec.vector_size}"
            )

    async def delete_collection(self, name: str) -> None:
        async with self._errors(), self.engine.begin() as conn:
            await conn.execute(DropTable(_table(name), if_exists=True))

    async def get_collection_info(self, name: str) -> CollectionInfo:
        async with self._errors(), self.engine.connect() as conn:
            vector_size = await conn.scalar(
                text(
                    "SELECT atttypmod FROM pg_attribute"
                    " WHERE attrelid = to_regclass(:table)"
                    " AND attname = 'embedding'"
                ),
                {"table": f'{SCHEMA}."{name}"'},
            )
            if vector_size is None:
                raise CollectionNotFoundError(f"Collection '{name}' does not exist")

            points = await conn.scalar(select(func.count()).select_from(_table(name)))

        return CollectionInfo(
            name=name,
            vector_size=vector_size,
            distance=DistanceMetric.COSINE,
            points_count=points,
        )

    # ---------- data: coming in C3b ----------
    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
        if not records:
            return

        rows = [
            {
                "project_id": r.project_id,
                "record_id": r.id,
                "embedding": r.vector,
                "text": r.text,
                "metadata": r.metadata,
                "search_vector": func.to_tsvector(
                    TEXT_CONFIG, normalize_for_embedding(r.text)
                ),
            }
            for r in records
        ]

        new = insert(_table(collection))
        save = new.on_conflict_do_update(
            index_elements=["project_id", "record_id"],
            set_={
                "embedding": new.excluded.embedding,
                "text": new.excluded.text,
                "metadata": new.excluded.metadata,
                "search_vector": new.excluded.search_vector,
            },
        )

        async with self._errors(), self.engine.begin() as conn:  # all, or none
            for batch in batched(rows, ROWS_PER_INSERT):
                await conn.execute(save.values(list(batch)))

    async def search(self, collection: str, query: SearchQuery) -> list[RetrievedChunk]:
        table = _table(collection)
        distance = table.c.embedding.cosine_distance(query.vector)
        score = 1 - distance

        stmt = (
            select(
                table.c.record_id,
                table.c.project_id,
                table.c.text,
                table.c.metadata,
                score.label("score"),
            )
            .where(*self._conditions(table, query.project_id, query.filter))
            .order_by(distance)
            .limit(query.limit)
        )

        if query.score_threshold is not None:
            stmt = stmt.where(score >= query.score_threshold)

        async with self._errors(), self.engine.connect() as conn:
            # keep walking the index until we have enough matching rows
            await conn.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))

            rows = (await conn.execute(stmt)).all()

        return self._to_chunks(rows)

    async def keyword_search(
        self, collection: str, query: KeywordQuery
    ) -> list[RetrievedChunk]:
        table = _table(collection)
        any_word = self._any_word(query.text)
        score = func.ts_rank(table.c.search_vector, any_word)

        stmt = (
            select(
                table.c.record_id,
                table.c.project_id,
                table.c.text,
                table.c.metadata,
                score.label("score"),
            )
            .where(*self._conditions(table, query.project_id, query.filter))
            .where(table.c.search_vector.bool_op("@@")(any_word))
            .order_by(score.desc(), table.c.record_id)
            .limit(query.limit)
        )

        async with self._errors(), self.engine.connect() as conn:
            rows = (await conn.execute(stmt)).all()

        return self._to_chunks(rows)

    async def delete(
        self, collection: str, project_id: str, filter: MetadataFilter | None = None
    ) -> None:
        table = _table(collection)
        stmt = delete(table).where(*self._conditions(table, project_id, filter))
        async with self._errors(), self.engine.begin() as conn:
            await conn.execute(stmt)

    async def count(
        self, collection: str, project_id: str, filter: MetadataFilter | None = None
    ) -> int:
        table = _table(collection)
        stmt = (
            select(func.count())
            .select_from(table)
            .where(*self._conditions(table, project_id, filter))
        )
        async with self._errors(), self.engine.connect() as conn:
            return await conn.scalar(stmt)

    @staticmethod
    def _to_chunks(rows) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                id=row.record_id,
                project_id=row.project_id,
                text=row.text,
                score=row.score,
                metadata=row.metadata,
            )
            for row in rows
        ]

    @staticmethod
    def _any_word(question: str) -> ColumnElement:
        """A rule that matches when at least ONE word of the question is present."""
        keywords = remove_stopwords(normalize_for_embedding(question))
        all_words = func.plainto_tsquery(TEXT_CONFIG, keywords)
        return cast(func.replace(cast(all_words, Text), " & ", " | "), TSQUERY)

    @staticmethod
    def _conditions(
        table: Table, project_id: str, filter: MetadataFilter | None
    ) -> list[ColumnElement[bool]]:
        """Our small filter language -> SQL. The project is ALWAYS part of it."""
        if not project_id:
            raise ValueError("project_id is required for every data operation")

        conditions = [table.c.project_id == project_id]
        if filter is None:
            return conditions

        for key, value in filter.equals.items():
            if isinstance(value, float):
                raise ValueError(f"Exact match on float field '{key}' is not supported")
            conditions.append(table.c.metadata.contains({key: value}))

        for key, values in filter.any_of.items():
            if not values:
                raise ValueError(f"any_of['{key}'] must not be empty")
            conditions.append(
                or_(*[table.c.metadata.contains({key: v}) for v in values])
            )
        return conditions

    @asynccontextmanager
    async def _errors(self) -> AsyncGenerator[None, None]:
        """Translate Postgres errors into the vector store error family."""
        try:
            yield
        except OSError as e:
            raise VectorStoreConnectionError(f"Cannot reach PostgreSQL: {e}") from e
        except DBAPIError as e:
            code = getattr(e.orig, "sqlstate", None)
            if code == UNDEFINED_TABLE:
                raise CollectionNotFoundError(str(e.orig)) from e
            if code == WRONG_VECTOR_SIZE:
                raise VectorDimensionMismatchError(str(e.orig)) from e
            if e.connection_invalidated:
                raise VectorStoreConnectionError(str(e.orig)) from e
            raise VectorStoreError(str(e.orig)) from e
