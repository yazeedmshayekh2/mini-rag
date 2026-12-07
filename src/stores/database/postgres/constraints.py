"""Translate 'which Postgres constraint broke' into our domain UniqueRule."""

from sqlalchemy.exc import IntegrityError

from src.domain.errors import UniqueRule

# names come from NAMING_CONVENTION in tables.py (and appear in the migration)
CONSTRAINT_RULES: dict[str, UniqueRule] = {
    "uq_projects_project_id": UniqueRule.PROJECT_ID,
    "uq_assets_asset_project_id_asset_name": UniqueRule.ASSET_NAME,
    "uq_assets_asset_project_id_asset_content_hash": UniqueRule.ASSET_CONTENT_HASH,
}


def broken_rule(e: IntegrityError) -> UniqueRule | None:
    # e.orig = the driver's error wrapped by SQLAlchemy; its __cause__ = asyncpg's own error
    driver_error = getattr(e.orig, "__cause__", None)
    name = getattr(driver_error, "constraint_name", None)
    return CONSTRAINT_RULES.get(name)
