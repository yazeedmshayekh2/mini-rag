from collections.abc import AsyncIterator, Sequence

from pymongo import ASCENDING
from pymongo.asynchronous.database import AsyncDatabase

from src.domain.entities import DataChunk
from src.domain.repositories import ChunkRepository

from .mappers import chunk_from_doc, chunk_to_doc, to_oid
from .schema import CHUNKS

from .errors import translate_connection_errors


@translate_connection_errors
class MongoChunkRepository(ChunkRepository):
    def __init__(self, db: AsyncDatabase, batch_size: int = 100):
        self.collection = db[CHUNKS]
        self.batch_size = batch_size

    async def insert_many(self, chunks: Sequence[DataChunk]) -> int:
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            await self.collection.insert_many([chunk_to_doc(c) for c in batch])
        return len(chunks)

    async def iter_asset_chunks(
        self, project_id: str, asset_id: str, page_size: int = 64
    ) -> AsyncIterator[list[DataChunk]]:
        """Keyset pagination on _id: memory stays constant."""
        query = {
            "chunk_project_id": to_oid(project_id),
            "chunk_asset_id": to_oid(asset_id),
        }
        last_id = None
        while True:
            page_query = (
                query if last_id is None else {**query, "_id": {"$gt": last_id}}
            )
            docs = (
                await self.collection.find(page_query)
                .sort("_id", ASCENDING)
                .limit(page_size)
                .to_list(length=page_size)
            )
            if not docs:
                return
            yield [chunk_from_doc(d) for d in docs]
            last_id = docs[-1]["_id"]  # stays an ObjectId: it never leaves this method

    async def delete_by_project(self, project_id: str) -> int:
        result = await self.collection.delete_many(
            {"chunk_project_id": to_oid(project_id)}
        )
        return result.deleted_count

    async def delete_by_asset(self, project_id: str, asset_id: str) -> int:
        result = await self.collection.delete_many(
            {"chunk_project_id": to_oid(project_id), "chunk_asset_id": to_oid(asset_id)}
        )
        return result.deleted_count
