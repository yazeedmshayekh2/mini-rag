"""
Mongo storage layout: collection names and indexes.

This is Mongo's equivalent of what Alembic migrations will be for Postgres.
Index NAMES must stay exactly as before, so existing databases are untouched.
"""

from pymongo import ASCENDING, IndexModel
from pymongo.asynchronous.database import AsyncDatabase

PROJECTS = "projects"
ASSETS = "assets"
CHUNKS = "chunks"

INDEXES: dict[str, list[IndexModel]] = {
    PROJECTS: [
        IndexModel([("project_id", ASCENDING)], name="project_id_idx_1", unique=True),
    ],
    ASSETS: [
        IndexModel([("asset_project_id", ASCENDING)], name="asset_project_id_idx_1"),
        IndexModel(
            [("asset_project_id", ASCENDING), ("asset_name", ASCENDING)],
            name="asset_project_id_name_idx_1",
            unique=True,
        ),
        IndexModel(
            [
                ("asset_project_id", ASCENDING),
                ("asset_content_hash", ASCENDING),
            ],
            name="asset_project_id_content_hash_idx_1",
            unique=True,
            # only documents that HAVE a hash; old assets (no field) never collide
            partialFilterExpression={"asset_content_hash": {"$type": "string"}},
        ),
    ],
    CHUNKS: [
        IndexModel([("chunk_project_id", ASCENDING)], name="chunk_project_id_idx_1"),
        IndexModel(
            [
                ("chunk_project_id", ASCENDING),
                ("chunk_asset_id", ASCENDING),
                ("_id", ASCENDING),
            ],
            name="chunk_project_asset_id_idx_1",
        ),
    ],
}


async def ensure_indexes(db: AsyncDatabase) -> None:
    """Create any missing indexes. Idempotent: safe to run at every startup."""
    for collection_name, indexes in INDEXES.items():
        await db[collection_name].create_indexes(indexes=indexes)
