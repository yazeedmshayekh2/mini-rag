from abc import abstractmethod

from src.domain.repositories import AssetRepository, ChunkRepository, ProjectRepository

from ..AsyncResource import AsyncResource


class Database(AsyncResource):
    """One database backend: its lifecycle, plus the repositories it provides."""

    # ---------- lifecycle ----------
    @abstractmethod
    async def connect(self) -> None:
        """Open connections and verify the server answers.
        Raise DatabaseUnavailableError if it does not."""

    @abstractmethod
    async def ensure_schema(self) -> None:
        """Make sure the storage structure is ready (or verify it is). Idempotent."""

    # ---------- repositories (a family that belongs together) ----------
    @abstractmethod
    def projects(self) -> ProjectRepository: ...

    @abstractmethod
    def assets(self) -> AssetRepository: ...

    @abstractmethod
    def chunks(self) -> ChunkRepository: ...

    # ---------- convenience ----------
    async def __aenter__(self):
        await self.connect()
        return self
