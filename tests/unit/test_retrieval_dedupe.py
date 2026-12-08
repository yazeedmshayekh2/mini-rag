from src.services.RetrievalService import RetrievalService


def test_keeps_best_scoring_copy_in_rank_order(make_chunk):
    chunks = [
        make_chunk(1, "Same text", score=0.9),
        make_chunk(2, "same   TEXT", score=0.8),  # whitespace/case differ: still a duplicate
        make_chunk(3, "Other text", score=0.7),
    ]
    unique = RetrievalService._dedupe(chunks)
    assert [c.id for c in unique] == ["chunk-1", "chunk-3"]


def test_arabic_letter_forms_count_as_the_same_text(make_chunk):
    chunks = [
        make_chunk(1, "إجازة سنوية", score=0.9),
        make_chunk(2, "اجازه سنويه", score=0.8),  # same words, different alef / ta marbuta
    ]
    assert [c.id for c in RetrievalService._dedupe(chunks)] == ["chunk-1"]
