from itertools import batched

from collections.abc import AsyncIterator, Sequence

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.domain.entities import DataChunk
from src.domain.repositories import ChunkRepository

from .mappers import chunk_from_row, chunk_to_values, to_uuid
from .tables import ChunkRow

ROWS_PER_INSERT = 500


class PostgresChunkRepository(ChunkRepository):
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self._sessions = sessions

    async def insert_many(self, chunks: Sequence[DataChunk]) -> int:
        if not chunks:
            return 0

        async with self._sessions.begin() as session:
            for batch in batched(chunks, ROWS_PER_INSERT):
                await session.execute(
                    insert(ChunkRow).values([chunk_to_values(c) for c in batch])
                )
        return len(chunks)

    async def iter_asset_chunks(
        self, project_id: str, asset_id: str, page_size: int = 64
    ) -> AsyncIterator[list[DataChunk]]:
        """Keyset pagination on id (uuid7 = time-ordered): memory stays constant."""
        query = (
            select(ChunkRow)
            .where(
                ChunkRow.chunk_project_id == to_uuid(project_id),
                ChunkRow.chunk_asset_id == to_uuid(asset_id),
            )
            .order_by(ChunkRow.id)
            .limit(page_size)
        )
        last_id = None
        while True:
            page_query = (
                query if last_id is None else query.where(ChunkRow.id > last_id)
            )
            async with self._sessions() as session:
                rows = (await session.scalars(page_query)).all()
            if not rows:
                return
            yield [chunk_from_row(r) for r in rows]
            last_id = rows[-1].id

    async def delete_by_project(self, project_id: str) -> int:
        return await self._delete(ChunkRow.chunk_project_id == to_uuid(project_id))

    async def delete_by_asset(self, project_id: str, asset_id: str) -> int:
        return await self._delete(
            ChunkRow.chunk_project_id == to_uuid(project_id),
            ChunkRow.chunk_asset_id == to_uuid(asset_id),
        )

    async def _delete(self, *conditions) -> int:
        async with self._sessions.begin() as session:
            result = await session.execute(delete(ChunkRow).where(*conditions))
        return result.rowcount
