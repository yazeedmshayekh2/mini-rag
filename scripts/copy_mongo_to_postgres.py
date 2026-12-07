"""Copy one project from Mongo to Postgres. Mongo is only read. Safe to run again.

Run:  uv run python scripts/copy_mongo_to_postgres.py <project_id>
"""

import asyncio
import sys

from src.domain.entities import Asset
from src.helpers.config import get_settings
from src.models.enums.IndexStatusEnum import IndexStatusEnum
from src.stores.database.DatabaseInterface import Database
from src.stores.database.mongo.MongoDatabase import MongoDatabase
from src.stores.database.postgres.PostgresDatabase import PostgresDatabase


def as_new(asset: Asset, project_id: str) -> Asset:
    """Same file, new home: new ids, and not indexed yet."""
    return asset.model_copy(
        update={
            "id": None,
            "asset_project_id": project_id,
            "asset_index_status": IndexStatusEnum.PENDING,
            "asset_index_collection": None,
            "asset_indexed_chunks": 0,
            "asset_indexed_at": None,
            "asset_index_started_at": None,
            "asset_index_error": None,
        }
    )


async def copy_project(source: Database, target: Database, public_id: str) -> None:
    old_project = await source.projects().get_by_public_id(public_id)
    if old_project is None:
        raise SystemExit(f"Project '{public_id}' does not exist in the source")
    new_project = await target.projects().get_or_create(public_id)

    for old_asset in await source.assets().list_by_project(old_project.id):
        # 1. the asset: reuse it if an earlier run already copied it
        new_asset = await target.assets().get_by_name(
            new_project.id, old_asset.asset_name
        )
        if new_asset is None:
            new_asset, _ = await target.assets().create_or_get_by_hash(
                as_new(old_asset, new_project.id)
            )

        # 2. its chunks: replace, not append
        await target.chunks().delete_by_asset(new_project.id, new_asset.id)
        copied = 0
        async for page in source.chunks().iter_asset_chunks(
            old_project.id, old_asset.id
        ):
            copied += await target.chunks().insert_many(
                [
                    chunk.model_copy(
                        update={
                            "id": None,
                            "chunk_project_id": new_project.id,
                            "chunk_asset_id": new_asset.id,
                        }
                    )
                    for chunk in page
                ]
            )

        # 3. new chunks have new ids, so the vectors must be rebuilt
        await target.assets().mark_pending(new_asset.id)
        print(f"{old_asset.asset_name}: {copied} chunks copied")


async def main(public_id: str) -> None:
    s = get_settings()
    async with (
        MongoDatabase(url=s.MONGO_URL, db_name=s.MONGODB_DATABASE) as source,
        PostgresDatabase(url=s.POSTGRES_URL) as target,
    ):
        await target.ensure_schema()
        await copy_project(source, target, public_id)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    asyncio.run(main(sys.argv[1]))
