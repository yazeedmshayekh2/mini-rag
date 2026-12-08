"""
Domain entities: WHAT our data is, not WHERE it is stored.

Golden rule for everything in src/domain/:
    never import pymongo, bson, or sqlalchemy.
"""

from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator

from src.models.enums.IndexStatusEnum import IndexStatusEnum


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Project(BaseModel):
    id: str | None = None  # None until the database saves it and assigns one
    project_id: str = Field(..., min_length=1)  # the public name used in URLs

    @field_validator("project_id")
    @classmethod
    def validate_project_ids(cls, value: str) -> str:
        if not value.isalnum():
            raise ValueError("project_id must be alphanumeric")
        return value


class Asset(BaseModel):
    id: str | None = None
    asset_project_id: str  # points to Project.id (a "foreign key" in SQL terms)
    asset_type: str = Field(..., min_length=1)
    asset_name: str = Field(..., min_length=1)
    asset_size: int | None = Field(default=None, ge=0)
    asset_config: dict | None = None
    asset_pushed_at: datetime = Field(default_factory=_utcnow)
    asset_content_hash: str | None = None  # sha256 of the file bytes

    # ---------- indexing state ----------
    asset_index_status: IndexStatusEnum = IndexStatusEnum.PENDING
    asset_index_collection: str | None = None
    asset_indexed_chunks: int = 0
    asset_indexed_at: datetime | None = None
    asset_index_started_at: datetime | None = None
    asset_index_error: str | None = None


class DataChunk(BaseModel):
    id: str | None = None
    chunk_text: str = Field(..., min_length=1)
    chunk_metadata: dict
    chunk_order: int = Field(..., gt=0)
    chunk_project_id: str  # -> Project.id
    chunk_asset_id: str  # -> Asset.id
