from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from src.domain.entities import Asset
from src.domain.errors import DuplicateError, UniqueRule
from src.domain.repositories import AssetRepository
from src.models.enums.IndexStatusEnum import IndexStatusEnum

from .mappers import asset_from_doc, asset_to_doc, to_oid
from .schema import ASSETS

from .errors import translate_connection_errors

ERROR_MAX_CHARS = 500  # never store huge tracebacks


def _broken_rule(e: DuplicateKeyError) -> UniqueRule | None:
    """Translate Mongo's 'which index broke' into our UniqueRule."""
    key_pattern = (e.details or {}).get("keyPattern", {})
    if "asset_content_hash" in key_pattern:
        return UniqueRule.ASSET_CONTENT_HASH
    if "asset_name" in key_pattern:
        return UniqueRule.ASSET_NAME
    return None


@translate_connection_errors
class MongoAssetRepository(AssetRepository):
    def __init__(self, db: AsyncDatabase):
        self.collection = db[ASSETS]

    # ---------- create / read ----------
    async def create_or_get_by_hash(self, asset: Asset) -> tuple[Asset, bool]:
        if asset.asset_content_hash is not None:
            existing = await self._get_by_hash(
                asset.asset_project_id, asset.asset_content_hash
            )
            if existing:  # fast path; NOT the guarantee (the unique index is)
                return existing, False

        try:
            result = await self.collection.insert_one(asset_to_doc(asset=asset))
        except DuplicateKeyError as e:
            rule = _broken_rule(e)
            if rule is None:
                raise  # an index we don't know: a real bug, don't hide it
            if rule is UniqueRule.ASSET_CONTENT_HASH:
                winner = await self._get_by_hash(
                    asset.asset_project_id, asset.asset_content_hash
                )
                if winner:
                    return winner, False

            raise DuplicateError(rule) from e

        return asset.model_copy(update={"id": str(result.inserted_id)}), True

    async def get_by_name(self, project_id: str, asset_name: str) -> Asset | None:
        doc = await self.collection.find_one(
            {"asset_project_id": to_oid(project_id), "asset_name": asset_name}
        )
        return asset_from_doc(doc) if doc else None

    async def get_by_names(self, project_id: str, names: Sequence[str]) -> list[Asset]:
        if not names:
            return (
                []
            )  # nothing asked -> nothing found (and pymongo refuses to_list(length=0))
        docs = await self.collection.find(
            {"asset_project_id": to_oid(project_id), "asset_name": {"$in": list(names)}}
        ).to_list(length=len(names))
        return [asset_from_doc(d) for d in docs]

    async def list_by_project(
        self, project_id: str, asset_type: str | None = None
    ) -> list[Asset]:
        query: dict = {"asset_project_id": to_oid(project_id)}
        if asset_type is not None:
            query["asset_type"] = asset_type

        docs = await self.collection.find(query).to_list(length=None)
        return [asset_from_doc(d) for d in docs]

    async def _get_by_hash(self, project_id: str, content_hash: str) -> Asset | None:
        doc = await self.collection.find_one(
            {"asset_project_id": to_oid(project_id), "asset_content_hash": content_hash}
        )
        return asset_from_doc(doc) if doc else None

    async def try_claim_indexing(
        self,
        asset_id: str,
        collection: str,
        stale_after: timedelta = timedelta(minutes=30),
    ) -> bool:
        now = datetime.now(timezone.utc)
        result = await self.collection.update_one(
            {
                "_id": to_oid(asset_id),
                "$or": [
                    {"asset_index_status": {"$ne": IndexStatusEnum.INDEXING.value}},
                    {
                        "asset_index_started_at": {"$lt": now - stale_after}
                    },  # crashed run
                ],
            },
            {
                "$set": {
                    "asset_index_status": IndexStatusEnum.INDEXING.value,
                    "asset_index_collection": collection,
                    "asset_index_started_at": now,
                    "asset_index_error": None,
                }
            },
        )
        return result.matched_count == 1  # 1 = we won the claim

    async def mark_indexed(self, asset_id: str, collection: str, chunks: int) -> None:
        await self._set(
            asset_id,
            {
                "asset_index_status": IndexStatusEnum.INDEXED.value,
                "asset_index_collection": collection,
                "asset_indexed_chunks": chunks,
                "asset_indexed_at": datetime.now(timezone.utc),
                "asset_index_error": None,
            },
        )

    async def mark_failed(self, asset_id: str, error: str) -> None:
        await self._set(
            asset_id,
            {
                "asset_index_status": IndexStatusEnum.FAILED.value,
                "asset_index_error": error[:ERROR_MAX_CHARS],
            },
        )

    async def mark_pending(self, asset_id: str) -> None:
        await self._set(
            asset_id,
            {
                "asset_index_status": IndexStatusEnum.PENDING.value,
                "asset_indexed_chunks": 0,
            },
        )

    async def _set(self, asset_id: str, fields: dict) -> None:
        await self.collection.update_one({"_id": to_oid(asset_id)}, {"$set": fields})

    # ---------- reporting ----------
    async def get_index_summary(self, project_id: str) -> dict[str, dict]:
        cursor = await self.collection.aggregate(
            [
                {"$match": {"asset_project_id": to_oid(project_id)}},
                {
                    "$group": {
                        "_id": "$asset_index_status",
                        "assets": {"$sum": 1},
                        "chunks": {"$sum": "$asset_indexed_chunks"},
                    }
                },
            ]
        )
        rows = await cursor.to_list()
        # old assets have no status field -> they count as pending
        return {
            (row["_id"] or IndexStatusEnum.PENDING.value): {
                "assets": row["assets"],
                "chunks": row["chunks"],
            }
            for row in rows
        }

    async def get_failed(self, project_id: str, limit: int = 20) -> list[Asset]:
        docs = (
            await self.collection.find(
                {
                    "asset_project_id": to_oid(project_id),
                    "asset_index_status": IndexStatusEnum.FAILED.value,
                }
            )
            .limit(limit)
            .to_list(length=limit)
        )
        return [asset_from_doc(d) for d in docs]
