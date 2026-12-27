"""pgvector only: ensure_collection upgrades a table made by an older version."""

import pytest
from sqlalchemy import text

from src.stores.vectordb.VectorDBSchemas import VectorRecord

pytestmark = pytest.mark.parametrize("store", ["pgvector"], indirect=True)


async def test_old_table_gets_the_search_column(store, spec):
    table = f'vectors."{spec.name}"'
    old_row = VectorRecord(
        id="old", project_id="p1", vector=[1.0, 0.0, 0.0], text="old text"
    )
    await store.upsert(spec.name, [old_row])
    async with store.engine.begin() as conn:  # back to the old shape
        await conn.execute(
            text(f"ALTER TABLE {table} DROP COLUMN IF EXISTS search_vector")
        )

    await store.ensure_collection(spec)

    async with store.engine.connect() as conn:
        rows = (await conn.execute(text(f"SELECT search_vector FROM {table}"))).all()
        indexes = await conn.scalars(
            text("SELECT indexname FROM pg_indexes WHERE tablename = :name"),
            {"name": spec.name},
        )
    assert len(rows) == 1  # the old row is still there
    assert f"ix_{spec.name}_search_vector" in indexes.all()


async def test_rows_without_a_word_card_are_reported(store, spec, caplog):
    old_row = VectorRecord(
        id="old", project_id="p1", vector=[1.0, 0.0, 0.0], text="old text"
    )
    await store.upsert(spec.name, [old_row])
    async with store.engine.begin() as conn:  # an old row: no card yet
        await conn.execute(
            text(f'UPDATE vectors."{spec.name}" SET search_vector = NULL')
        )

    await store.ensure_collection(spec)

    assert "re-index" in caplog.text


async def test_a_fully_indexed_table_is_not_reported(store, spec, caplog):
    await store.ensure_collection(spec)

    assert "re-index" not in caplog.text
