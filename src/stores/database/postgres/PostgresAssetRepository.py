from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, insert, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.domain.entities import Asset
from src.domain.errors import DuplicateError, UniqueRule
from src.domain.repositories import AssetRepository
from src.models.enums.IndexStatusEnum import IndexStatusEnum

from .constraints import broken_rule
from .mappers import asset_from_row, asset_to_values, to_uuid
from .tables import AssetRow

ERROR_MAX_CHARS = 500  # never store huge tracebacks


class PostgresAssetRepository(AssetRepository):
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self._sessions = sessions

    # ---------- create / read ----------
    async def create_or_get_by_hash(self, asset: Asset) -> tuple[Asset, bool]:
        if asset.asset_content_hash is not None:
            existing = await self._get_by_hash(
                asset.asset_project_id, asset.asset_content_hash
            )
            if existing:  # fast path; NOT the guarantee (the unique constraint is)
                return existing, False

        try:
            async with self._sessions.begin() as session:
                row = await session.scalar(
                    insert(AssetRow)
                    .values(**asset_to_values(asset))
                    .returning(AssetRow)
                )
        except IntegrityError as e:
            rule = broken_rule(e)
            if rule is None:
                raise  # a constraint we don't know (e.g. a foreign key): a real bug, don't hide it
            if rule is UniqueRule.ASSET_CONTENT_HASH:
                winner = await self._get_by_hash(
                    asset.asset_project_id, asset.asset_content_hash
                )
                if winner:
                    return winner, False
            raise DuplicateError(rule) from e

        return asset_from_row(row), True

    async def get_by_name(self, project_id: str, asset_name: str) -> Asset | None:
        return await self._one(
            AssetRow.asset_project_id == to_uuid(project_id),
            AssetRow.asset_name == asset_name,
        )

    async def get_by_names(self, project_id: str, names: Sequence[str]) -> list[Asset]:
        if not names:
            return []
        return await self._many(
            select(AssetRow).where(
                AssetRow.asset_project_id == to_uuid(project_id),
                AssetRow.asset_name.in_(names),
            )
        )

    async def list_by_project(
        self, project_id: str, asset_type: str | None = None
    ) -> list[Asset]:
        query = select(AssetRow).where(AssetRow.asset_project_id == to_uuid(project_id))
        if asset_type is not None:
            query = query.where(AssetRow.asset_type == asset_type)
        return await self._many(query)

    async def _get_by_hash(self, project_id: str, content_hash: str) -> Asset | None:
        return await self._one(
            AssetRow.asset_project_id == to_uuid(project_id),
            AssetRow.asset_content_hash == content_hash,
        )

    # ---------- indexing state ----------
    async def try_claim_indexing(
        self,
        asset_id: str,
        collection: str,
        stale_after: timedelta = timedelta(minutes=30),
    ) -> bool:
        now = datetime.now(timezone.utc)
        claim = (
            update(AssetRow)
            .where(
                AssetRow.id == to_uuid(asset_id),
                or_(
                    AssetRow.asset_index_status != IndexStatusEnum.INDEXING.value,
                    AssetRow.asset_index_started_at < now - stale_after,  # crashed run
                ),
            )
            .values(
                asset_index_status=IndexStatusEnum.INDEXING.value,
                asset_index_collection=collection,
                asset_index_started_at=now,
                asset_index_error=None,
            )
            .returning(AssetRow.id)
        )
        async with self._sessions.begin() as session:
            claimed_id = await session.scalar(claim)
        return claimed_id is not None  # a row came back = we won the claim

    async def mark_indexed(self, asset_id: str, collection: str, chunks: int) -> None:
        await self._set(
            asset_id,
            asset_index_status=IndexStatusEnum.INDEXED.value,
            asset_index_collection=collection,
            asset_indexed_chunks=chunks,
            asset_indexed_at=datetime.now(timezone.utc),
            asset_index_error=None,
        )

    async def mark_failed(self, asset_id: str, error: str) -> None:
        await self._set(
            asset_id,
            asset_index_status=IndexStatusEnum.FAILED.value,
            asset_index_error=error[:ERROR_MAX_CHARS],
        )

    async def mark_pending(self, asset_id: str) -> None:
        await self._set(
            asset_id,
            asset_index_status=IndexStatusEnum.PENDING.value,
            asset_indexed_chunks=0,
        )

    # ---------- reporting ----------
    async def get_index_summary(self, project_id: str) -> dict[str, dict]:
        query = (
            select(
                AssetRow.asset_index_status,
                func.count(),
                func.sum(AssetRow.asset_indexed_chunks),
            )
            .where(AssetRow.asset_project_id == to_uuid(project_id))
            .group_by(AssetRow.asset_index_status)
        )
        async with self._sessions() as session:
            rows = (await session.execute(query)).all()
        return {
            status: {"assets": assets, "chunks": chunks}
            for status, assets, chunks in rows
        }

    async def get_failed(self, project_id: str, limit: int = 20) -> list[Asset]:
        return await self._many(
            select(AssetRow)
            .where(
                AssetRow.asset_project_id == to_uuid(project_id),
                AssetRow.asset_index_status == IndexStatusEnum.FAILED.value,
            )
            .limit(limit)
        )

    # ---------- small helpers ----------
    async def _one(self, *conditions) -> Asset | None:
        async with self._sessions() as session:
            row = await session.scalar(select(AssetRow).where(*conditions))
        return asset_from_row(row) if row else None

    async def _many(self, query) -> list[Asset]:
        async with self._sessions() as session:
            rows = (await session.scalars(query)).all()
        return [asset_from_row(r) for r in rows]

    async def _set(self, asset_id: str, **values) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(AssetRow)
                .where(AssetRow.id == to_uuid(asset_id))
                .values(**values)
            )
