"""Contract: what EVERY VectorStore must do, whatever database is behind it."""

from dataclasses import replace

import pytest

from src.stores.vectordb.VectorDBExceptions import (
    CollectionConfigMismatchError,
    CollectionNotFoundError,
    VectorDimensionMismatchError,
)
from src.stores.vectordb.VectorDBSchemas import (
    MetadataFilter,
    SearchQuery,
    VectorRecord,
)

# the small map from C1: animals on one side, vehicles on the other
CAT = [0.9, 0.1, 0.0]
DOG = [0.8, 0.3, 0.0]
CAR = [0.0, 0.2, 0.9]
KITTEN = [0.9, 0.2, 0.0]  # what we search for


def record(id, vector, project="p1", asset="a1", order=1) -> VectorRecord:
    return VectorRecord(
        id=id,
        project_id=project,
        vector=vector,
        text=f"text of {id}",
        metadata={"asset_id": asset, "chunk_order": order},
    )


def query(project="p1", **options) -> SearchQuery:
    return SearchQuery(project_id=project, vector=KITTEN, **options)


@pytest.fixture
async def animals(store, spec) -> str:
    """A collection that already holds cat, dog (asset a1) and car (asset a2)."""
    await store.upsert(
        spec.name,
        [
            record("cat", CAT, asset="a1", order=1),
            record("dog", DOG, asset="a1", order=2),
            record("car", CAR, asset="a2", order=1),
        ],
    )
    return spec.name


# ---------- collections ----------
async def test_ensure_collection_twice_is_safe(store, spec):
    await store.ensure_collection(spec)

    info = await store.get_collection_info(spec.name)

    assert info.vector_size == 3
    assert info.distance is spec.distance


async def test_ensure_collection_refuses_a_different_vector_size(store, spec):
    with pytest.raises(CollectionConfigMismatchError):
        await store.ensure_collection(replace(spec, vector_size=4))


async def test_missing_collection_raises_not_found(store):
    with pytest.raises(CollectionNotFoundError):
        await store.get_collection_info("contract_missing")
    with pytest.raises(CollectionNotFoundError):
        await store.search("contract_missing", query())


# ---------- search ----------
async def test_search_returns_nearest_first(store, animals):
    hits = await store.search(animals, query())

    assert [h.id for h in hits] == ["cat", "dog", "car"]


async def test_score_is_cosine_similarity(store, animals):
    hits = await store.search(animals, query())

    assert [h.score for h in hits] == pytest.approx([0.994, 0.990, 0.047], abs=0.001)


async def test_search_returns_the_stored_data(store, animals):
    [hit] = await store.search(animals, query(limit=1))

    assert hit.id == "cat"
    assert hit.project_id == "p1"
    assert hit.text == "text of cat"
    assert hit.metadata == {"asset_id": "a1", "chunk_order": 1}


async def test_score_threshold_drops_weak_hits(store, animals):
    hits = await store.search(animals, query(score_threshold=0.5))

    assert [h.id for h in hits] == ["cat", "dog"]


async def test_search_can_filter_by_metadata(store, animals):
    equals = MetadataFilter(equals={"asset_id": "a1", "chunk_order": 2})
    any_of = MetadataFilter(any_of={"asset_id": ["a2", "a3"]})

    assert [h.id for h in await store.search(animals, query(filter=equals))] == ["dog"]
    assert [h.id for h in await store.search(animals, query(filter=any_of))] == ["car"]


async def test_empty_any_of_is_refused(store, animals):
    with pytest.raises(ValueError):
        await store.search(
            animals, query(filter=MetadataFilter(any_of={"asset_id": []}))
        )


# ---------- upsert ----------
async def test_same_id_overwrites_instead_of_duplicating(store, animals):
    await store.upsert(animals, [replace(record("cat", CAT), text="new text")])

    [hit] = await store.search(animals, query(limit=1))

    assert hit.text == "new text"
    assert await store.count(animals, "p1") == 3


async def test_upsert_nothing_is_allowed(store, spec):
    await store.upsert(spec.name, [])

    assert await store.count(spec.name, "p1") == 0


async def test_wrong_vector_size_is_refused_and_nothing_is_saved(store, spec):
    with pytest.raises(VectorDimensionMismatchError):
        await store.upsert(spec.name, [record("cat", CAT), record("bad", [1.0, 2.0])])

    assert await store.count(spec.name, "p1") == 0


# ---------- projects stay separate ----------
async def test_projects_never_see_each_other(store, animals):
    await store.upsert(animals, [record("cat", CAT, project="p2")])  # same id!

    assert [h.project_id for h in await store.search(animals, query("p2"))] == ["p2"]
    assert await store.count(animals, "p1") == 3
    assert await store.count(animals, "p2") == 1


async def test_project_id_is_required(store, animals):
    with pytest.raises(ValueError):
        await store.search(animals, query(project=""))


# ---------- delete and count ----------
async def test_delete_one_asset_keeps_the_others(store, animals):
    a1 = MetadataFilter(equals={"asset_id": "a1"})
    assert await store.count(animals, "p1", a1) == 2

    await store.delete(animals, "p1", a1)

    assert [h.id for h in await store.search(animals, query())] == ["car"]


async def test_delete_project_keeps_other_projects(store, animals):
    await store.upsert(animals, [record("cat", CAT, project="p2")])

    await store.delete(animals, "p1")

    assert await store.count(animals, "p1") == 0
    assert await store.count(animals, "p2") == 1
