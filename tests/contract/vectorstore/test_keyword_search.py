"""Contract: what every store that supports KeywordSearch must do."""

import pytest

from src.stores.vectordb.VectorDBSchemas import (
    KeywordQuery,
    MetadataFilter,
    VectorRecord,
)

KEYWORD_BACKENDS = ["pgvector"]  # Qdrant does not implement KeywordSearch

pytestmark = pytest.mark.parametrize("store", KEYWORD_BACKENDS, indirect=True)


def record(id, text, project="p1", asset="a1") -> VectorRecord:
    return VectorRecord(
        id=id,
        project_id=project,
        vector=[1.0, 0.0, 0.0],  # the same for all: only the words matter here
        text=text,
        metadata={"asset_id": asset},
    )


def words(text, project="p1", **options) -> KeywordQuery:
    return KeywordQuery(project_id=project, text=text, **options)


@pytest.fixture
async def invoices(store, spec) -> str:
    await store.upsert(
        spec.name,
        [
            record("inv42", "Invoice INV-2024-0042 total 900 riyals"),
            record("inv43", "Invoice INV-2024-0043 total 150 riyals"),
            record("lunch", "Lunch menu for Sunday", asset="a2"),
        ],
    )
    return spec.name


async def test_exact_code_comes_first(store, invoices):
    hits = await store.keyword_search(invoices, words("INV-2024-0042"))

    assert hits[0].id == "inv42"


async def test_a_full_question_still_finds_the_chunks(store, invoices):
    question = "What does invoice INV-2024-0042 cost?"

    hits = await store.keyword_search(invoices, words(question))

    assert hits[0].id == "inv42"


async def test_no_shared_word_finds_nothing(store, invoices):
    assert await store.keyword_search(invoices, words("giraffe")) == []


@pytest.mark.parametrize("text", ["", "  ", "?!"])
async def test_question_without_words_finds_nothing(store, invoices, text):
    assert await store.keyword_search(invoices, words(text)) == []


@pytest.mark.parametrize("word", ["اغسطس", "فاتوره", "فَاتُورَة", "900"])
async def test_arabic_spelling_variants_match(store, spec, word):
    await store.upsert(spec.name, [record("bill", "فاتورة أغسطس بمبلغ ٩٠٠ ريال")])

    hits = await store.keyword_search(spec.name, words(word))

    assert [h.id for h in hits] == ["bill"]


async def test_projects_never_see_each_other(store, invoices):
    await store.upsert(invoices, [record("secret", "Invoice for p2", project="p2")])

    p1 = await store.keyword_search(invoices, words("invoice"))
    p2 = await store.keyword_search(invoices, words("invoice", project="p2"))

    assert {h.id for h in p1} == {"inv42", "inv43"}
    assert {h.id for h in p2} == {"secret"}


async def test_project_id_is_required(store, invoices):
    with pytest.raises(ValueError):
        await store.keyword_search(invoices, words("invoice", project=""))


async def test_can_filter_by_asset(store, invoices):
    only_a2 = MetadataFilter(equals={"asset_id": "a2"})

    hits = await store.keyword_search(invoices, words("invoice lunch", filter=only_a2))

    assert [h.id for h in hits] == ["lunch"]


async def test_small_words_do_not_match(store, invoices):
    await store.upsert(invoices, [record("cat", "The cat is on the mat")])

    hits = await store.keyword_search(invoices, words("What is the invoice total?"))

    assert {h.id for h in hits} == {"inv42", "inv43"}
