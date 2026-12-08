"""
Domain errors: what can go wrong, in OUR words, not the database's.

Every repository (Mongo, Postgres, ...) must translate its driver's
errors into these. Services and routes catch ONLY these.
"""

from enum import StrEnum


class UniqueRule(StrEnum):
    """Every 'this must be unique' rule in our data, named once, here."""

    PROJECT_ID = "project_id"  # project_id unique globally
    ASSET_NAME = "asset_name"  # asset_name unique per project
    ASSET_CONTENT_HASH = "asset_content_hash"  # same file bytes once per project


class RepositoryError(Exception):
    """Base class: catch this to handle ANY storage failure."""


class DatabaseUnavailableError(RepositoryError):
    """Database unreachable, timed out, or rejected our credentials."""


class DuplicateError(RepositoryError):
    """A uniqueness rule was broken."""

    def __init__(self, rule: UniqueRule):
        self.rule = rule
        super().__init__(f"duplicate value violates unique rule '{rule}'")
