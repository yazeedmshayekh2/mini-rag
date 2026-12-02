from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from src.domain.errors import DatabaseUnavailableError

from ..DatabaseInterface import Database
from .MongoAssetRepository import MongoAssetRepository
from .MongoChunkRepository import MongoChunkRepository
from .MongoProjectRepository import MongoProjectRepository
from .schema import ensure_indexes


class MongoDatabase(Database):
    def __init__(self, url: str, db_name: str):
        self._url = url
        self._db_name = db_name
        self._client: AsyncMongoClient | None = None
        self._db: AsyncDatabase | None = None

    # ---------- lifecycle ----------
    async def connect(self) -> None:
        self._client = AsyncMongoClient(self._url)
        try:
            await self._client.admin.command("ping")
        except PyMongoError as e:
            await self._client.close()
            raise DatabaseUnavailableError(f"MongoDB unreachable: {e}") from e

        self._db = self._client[self._db_name]

    async def ensure_schema(self) -> None:
        await ensure_indexes(self._db)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    # ---------- repositories ----------
    def projects(self) -> MongoProjectRepository:
        return MongoProjectRepository(self._db)

    def assets(self) -> MongoAssetRepository:
        return MongoAssetRepository(self._db)

    def chunks(self) -> MongoChunkRepository:
        return MongoChunkRepository(self._db)

    # ---------- TEMPORARY (Strangler Fig): removed in step 5b ----------
    @property
    def db(self) -> AsyncDatabase:
        """Raw Mongo handle for the old src/models code. Not part of the Database interface."""
        return self._db
