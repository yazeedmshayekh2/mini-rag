"""
Postgres table definitions (SQLAlchemy ORM models).

These are NOT domain entities: they live only inside postgres/.
mappers.py converts Row <-> entity, exactly like mongo/mappers.py does for documents.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Every constraint/index gets a predictable name.
# We NEED this: when Postgres reports "uq_assets_asset_project_id_asset_name was violated",
# the repository turns that exact name into UniqueRule.ASSET_NAME.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {
        dict: JSONB,  # Mapped[dict] -> a JSONB column
        datetime: DateTime(
            timezone=True
        ),  # Mapped[datetime] -> TIMESTAMPTZ (timezone-aware!)
    }


class ProjectRow(Base):
    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid7)
    project_id: Mapped[str] = mapped_column(String(255), unique=True)


class AssetRow(Base):
    __tablename__ = "assets"
    __table_args__ = (
        UniqueConstraint("asset_project_id", "asset_name"),
        UniqueConstraint(
            "asset_project_id", "asset_content_hash"
        ),  # NULL hashes never clash
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid7)
    asset_project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE")
    )
    asset_type: Mapped[str] = mapped_column(String(50))
    asset_name: Mapped[str] = mapped_column(String(255))
    asset_size: Mapped[int | None] = mapped_column(BigInteger)
    asset_config: Mapped[dict | None]
    asset_pushed_at: Mapped[datetime] = mapped_column(default=_utcnow)
    asset_content_hash: Mapped[str | None] = mapped_column(
        String(64)
    )  # sha256 hex = 64 chars

    # ---------- indexing state ----------
    asset_index_status: Mapped[str] = mapped_column(
        String(20), default="pending", server_default="pending"
    )
    asset_index_collection: Mapped[str | None] = mapped_column(String(255))
    asset_indexed_chunks: Mapped[int] = mapped_column(
        default=0, server_default=text("0")
    )
    asset_indexed_at: Mapped[datetime | None]
    asset_index_started_at: Mapped[datetime | None]
    asset_index_error: Mapped[str | None] = mapped_column(Text)


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        # one index serves: paging an asset's chunks, delete_by_asset, delete_by_project
        Index(None, "chunk_project_id", "chunk_asset_id", "id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid7)
    chunk_text: Mapped[str] = mapped_column(Text)
    chunk_metadata: Mapped[dict]
    chunk_order: Mapped[int]
    chunk_project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE")
    )
    chunk_asset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("assets.id", ondelete="CASCADE")
    )
