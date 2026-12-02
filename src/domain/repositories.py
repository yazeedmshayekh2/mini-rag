"""
Repository interfaces: the 'sockets'.

They say WHAT the app may ask of storage, never HOW.
Every database (Mongo, Postgres, ...) provides one class per interface.
All ids are opaque strings (see entities.py).
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from datetime import timedelta

from .entities import Asset, Project, DataChunk


class ProjectRepository(ABC):
    @abstractmethod
    async def get_by_public_id(self, project_id: str) -> Project | None:
        """Return the project, or None if it does not exist."""

    @abstractmethod
    async def get_or_create(self, project_id: str) -> Project:
        """Return the project, creating it first if needed.
        Must be safe when two requests create the same project at once."""


class AssetRepository(ABC):
    # ---------- create / read ----------
    @abstractmethod
    async def create_or_get_by_hash(self, asset: Asset) -> tuple[Asset, bool]:
        """Save the asset, or return the existing asset with the same
        content hash in the same project. Returns (asset, created).
        Must be safe under concurrent identical uploads."""

    @abstractmethod
    async def get_by_name(self, project_id: str, asset_name: str) -> Asset | None: ...

    @abstractmethod
    async def get_by_names(
        self, project_id: str, names: Sequence[str]
    ) -> list[Asset]: ...

    @abstractmethod
    async def list_by_project(
        self, project_id: str, asset_type: str | None = None
    ) -> list[Asset]: ...

    # ---------- indexing state ----------
    @abstractmethod
    async def try_claim_indexing(
        self,
        asset_id: str,
        collection: str,
        stale_after: timedelta = timedelta(minutes=30),
    ) -> bool:
        """ATOMICALLY move the asset to INDEXING.
        True  -> we now own the claim.
        False -> another run holds a live claim (started < stale_after ago)."""

    @abstractmethod
    async def mark_indexed(
        self, asset_id: str, collection: str, chunks: int
    ) -> None: ...

    @abstractmethod
    async def mark_failed(self, asset_id: str, error: str) -> None:
        """Store at most the first 500 characters of the error."""

    @abstractmethod
    async def mark_pending(self, asset_id: str) -> None:
        """The asset's chunks changed: its vectors are stale."""

    # ---------- reporting ----------
    @abstractmethod
    async def get_index_summary(self, project_id: str) -> dict[str, dict]:
        """{status: {"assets": int, "chunks": int}} for each status present."""

    @abstractmethod
    async def get_failed(self, project_id: str, limit: int = 20) -> list[Asset]: ...


class ChunkRepository(ABC):
    @abstractmethod
    async def insert_many(self, chunks: Sequence[DataChunk]) -> int:
        """Save all chunks. Returns how many were saved."""

    @abstractmethod
    def iter_asset_chunks(
        self, project_id: str, asset_id: str, page_size: int = 64
    ) -> AsyncIterator[list[DataChunk]]:
        """Yield the asset's chunks page by page, in a stable order.
        Memory must stay constant no matter how many chunks the asset has."""

    @abstractmethod
    async def delete_by_project(self, project_id: str) -> int: ...

    @abstractmethod
    async def delete_by_asset(self, project_id: str, asset_id: str) -> int: ...
