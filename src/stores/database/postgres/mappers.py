"""
Data Mapper: domain entity  <->  Postgres row.

The ONLY place where uuid.UUID and str ids are converted.
"""

import uuid

from src.domain.entities import Asset, Project, DataChunk

from .tables import AssetRow, ChunkRow, ProjectRow


def to_uuid(value: str) -> uuid.UUID:
    return uuid.UUID(value)


# ---------- Project ----------
def project_from_row(row: ProjectRow) -> Project:
    return Project(id=str(row.id), project_id=row.project_id)


# ---------- Asset ----------
def asset_to_values(asset: Asset) -> dict:
    """Column values for an INSERT. No id: Postgres rows get a fresh uuid7."""
    values = asset.model_dump(exclude={"id"})
    values["asset_project_id"] = to_uuid(asset.asset_project_id)
    values["asset_index_status"] = asset.asset_index_status.value
    return values


def asset_from_row(row: AssetRow) -> Asset:
    return Asset(
        id=str(row.id),
        asset_project_id=str(row.asset_project_id),
        asset_type=row.asset_type,
        asset_name=row.asset_name,
        asset_size=row.asset_size,
        asset_config=row.asset_config,
        asset_pushed_at=row.asset_pushed_at,
        asset_content_hash=row.asset_content_hash,
        asset_index_status=row.asset_index_status,
        asset_index_collection=row.asset_index_collection,
        asset_indexed_chunks=row.asset_indexed_chunks,
        asset_indexed_at=row.asset_indexed_at,
        asset_index_started_at=row.asset_index_started_at,
        asset_index_error=row.asset_index_error,
    )


# ---------- DataChunk ----------
def chunk_to_values(chunk: DataChunk) -> dict:
    values = chunk.model_dump(exclude={"id"})
    values["chunk_project_id"] = to_uuid(chunk.chunk_project_id)
    values["chunk_asset_id"] = to_uuid(chunk.chunk_asset_id)
    return values


def chunk_from_row(row: ChunkRow) -> DataChunk:
    return DataChunk(
        id=str(row.id),
        chunk_text=row.chunk_text,
        chunk_metadata=row.chunk_metadata,
        chunk_order=row.chunk_order,
        chunk_project_id=str(row.chunk_project_id),
        chunk_asset_id=str(row.chunk_asset_id),
    )
