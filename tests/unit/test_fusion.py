"""Reciprocal Rank Fusion: merge ranked lists by position, not by score."""

import pytest

from src.services.fusion import reciprocal_rank_fusion
from src.stores.vectordb.VectorDBSchemas import RetrievedChunk


def ranking(ids: str, score=0.5) -> list[RetrievedChunk]:
    """'CAB' means: chunk C is first, then A, then B."""
    return [RetrievedChunk(id, "p1", f"text of {id}", score, {}) for id in ids]


def ids(chunks) -> str:
    return "".join(c.id for c in chunks)


def test_chunks_in_both_lists_come_first():
    assert ids(reciprocal_rank_fusion(ranking("CAB"), ranking("ADC"))) == "ACDB"


def test_the_paper_exercise():
    assert ids(reciprocal_rank_fusion(ranking("XYZQ"), ranking("QX"))) == "XQYZ"


def test_original_scores_do_not_matter():
    meaning = ranking("CAB", score=0.7)
    words = ranking("ADC", score=99.0)

    assert ids(reciprocal_rank_fusion(meaning, words)) == "ACDB"


def test_score_becomes_the_sum_of_points():
    [first, *_] = reciprocal_rank_fusion(ranking("CAB"), ranking("ADC"))

    assert first.score == pytest.approx(1 / 62 + 1 / 61)


def test_one_empty_list_keeps_the_other_order():
    assert ids(reciprocal_rank_fusion(ranking("CAB"), [])) == "CAB"


def test_nothing_in_nothing_out():
    assert reciprocal_rank_fusion([], []) == []
