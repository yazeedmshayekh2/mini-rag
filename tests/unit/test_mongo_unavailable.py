"""Losing MongoDB after startup must become DatabaseUnavailableError, not a crash."""

import pytest
from pymongo import AsyncMongoClient

from src.domain.errors import DatabaseUnavailableError
from src.stores.database.mongo.MongoChunkRepository import MongoChunkRepository
from src.stores.database.mongo.MongoProjectRepository import MongoProjectRepository

ANY_ID = "0123456789abcdef01234567"  # a valid ObjectId: the query must reach the server


@pytest.fixture
async def dead_db():
    client = AsyncMongoClient("mongodb://127.0.0.1:1", serverSelectionTimeoutMS=300)
    yield client["none"]
    await client.close()


async def test_unreachable_mongo_becomes_a_domain_error(dead_db):
    projects = MongoProjectRepository(dead_db)

    with pytest.raises(DatabaseUnavailableError):
        await projects.get_by_public_id("p1")
    with pytest.raises(DatabaseUnavailableError):
        await projects.get_or_create("p1")


async def test_paging_through_chunks_is_covered_too(dead_db):
    chunks = MongoChunkRepository(dead_db)

    with pytest.raises(DatabaseUnavailableError):
        async for _ in chunks.iter_asset_chunks(ANY_ID, ANY_ID):
            pass
