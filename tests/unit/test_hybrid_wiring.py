"""Which word search does the composition root hand to RetrievalService?"""

from src.dependencies import keyword_search_for
from tests.fakes import FakeSearch


def test_a_store_that_searches_by_words_is_used():
    store = FakeSearch(meaning=[], words=[])

    assert keyword_search_for(store, enabled=True) is store


def test_turned_off_means_meaning_only():
    store = FakeSearch(meaning=[], words=[])

    assert keyword_search_for(store, enabled=False) is None


def test_a_store_without_word_search_means_meaning_only():
    meaning_only = object()  # like Qdrant: no KeywordSearch

    assert keyword_search_for(meaning_only, enabled=True) is None
