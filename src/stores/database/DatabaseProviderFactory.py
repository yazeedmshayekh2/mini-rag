from __future__ import annotations

from typing import TYPE_CHECKING

from .DatabaseEnums import DatabaseBackend
from .DatabaseInterface import Database

if TYPE_CHECKING:
    from src.helpers.config import Settings


class DatabaseProviderFactory:
    def __init__(self, settings: Settings):
        self.settings = settings

    def create(self) -> Database:
        """Create (but do NOT connect) the configured database."""
        s = self.settings
        match s.DATABASE_BACKEND:
            case DatabaseBackend.MONGO:
                from .mongo.MongoDatabase import MongoDatabase

                return MongoDatabase(url=s.MONGO_URL, db_name=s.MONGODB_DATABASE)

            case DatabaseBackend.POSTGRES:
                from .postgres.PostgresDatabase import PostgresDatabase

                if not s.POSTGRES_URL:
                    raise ValueError(
                        "DATABASE_BACKEND=POSTGRES needs POSTGRES_URL in .env"
                    )
                return PostgresDatabase(url=s.POSTGRES_URL)

            case _:
                raise ValueError(f"Unsupported database backend: {s.DATABASE_BACKEND}")
