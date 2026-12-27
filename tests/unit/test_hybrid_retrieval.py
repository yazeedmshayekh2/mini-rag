"""RetrievalService with and without keyword search."""

from src.services.RetrievalService import RetrievalService
from src.stores.vectordb.VectorDBSchemas import KeywordQuery, SearchQuery
from tests.fakes import FakeEmbedder, FakeSearch


def service(search: FakeSearch, *, hybrid: bool) -> RetrievalService:
    return RetrievalService(
        embedder=FakeEmbedder(),
        vector_store=search,
        keyword_search=search if hybrid else None,
        collection="chunks",
    )


async def test_hybrid_merges_both_rankings(make_chunk):
    c, a, b, d = (make_chunk(n) for n in (3, 1, 2, 4))
    search = FakeSearch(meaning=[c, a, b], words=[a, d, c])

    hits = await service(search, hybrid=True).retrieve("p1", "question", top_k=4)

    assert [h.id for h in hits] == ["chunk-1", "chunk-3", "chunk-4", "chunk-2"]


async def test_without_keyword_search_only_meaning_is_used(make_chunk):
    c, a, b, d = (make_chunk(n) for n in (3, 1, 2, 4))
    search = FakeSearch(meaning=[c, a, b], words=[a, d, c])

    hits = await service(search, hybrid=False).retrieve("p1", "question", top_k=4)

    assert [h.id for h in hits] == ["chunk-3", "chunk-1", "chunk-2"]
    assert all(isinstance(q, SearchQuery) for q in search.queries)


async def test_both_searches_get_the_same_project_and_files(make_chunk):
    search = FakeSearch(meaning=[], words=[])

    await service(search, hybrid=True).retrieve(
        "p1", "question", top_k=2, asset_ids=["a1"]
    )

    meaning, words = search.queries
    assert isinstance(words, KeywordQuery)
    assert words.text == "question"
    assert words.project_id == meaning.project_id == "p1"
    assert words.filter == meaning.filter
    assert words.limit == meaning.limit == 6  # top_k × overfetch_factor


async def test_hybrid_still_removes_duplicate_text(make_chunk):
    first = make_chunk(1, "Same text")
    copy = make_chunk(2, "same   TEXT")
    search = FakeSearch(meaning=[first, copy], words=[copy])

    hits = await service(search, hybrid=True).retrieve("p1", "question", top_k=5)

    assert len(hits) == 1
