import pytest

from src.stores.llm.LLMEnums import Language
from src.stores.llm.text_utils import (
    detect_language,
    normalize_for_embedding,
    remove_stopwords,
)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("How big is the KV cache?", Language.EN),
        ("كيف يعمل KV cache؟", Language.AR),
        # regression: counting LETTERS called this English (long English terms won)
        ("ما هو PagedAttention in vLLM?", Language.AR),
        ("What does كاش mean in caching systems and memory?", Language.EN),
        ("123?", Language.EN),  # no letters at all -> default
        ("", Language.EN),
    ],
)
def test_detect_language(question, expected):
    assert detect_language(question) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("مُحَمَّد", "محمد"),  # diacritics (tashkeel) removed
        ("كـــتاب", "كتاب"),  # tatweel removed
        ("أحمد إبراهيم آمنة", "احمد ابراهيم امنه"),  # alef forms unified, ة -> ه
        ("مستشفى", "مستشفي"),  # alef maqsura -> ya
        ("٣ أيام", "3 ايام"),  # Arabic-Indic digits -> ASCII
        ("ﻻ", "لا"),  # presentation-form ligature (common in PDFs) -> letters
        ("  many   spaces\n\tand lines ", "many spaces and lines"),
        ("KV Cache", "KV Cache"),  # English untouched, case kept
    ],
)
def test_normalize_for_embedding(raw, expected):
    assert normalize_for_embedding(raw) == expected


def test_normalization_is_idempotent():
    """Index time and query time may normalize text that was already normalized:
    doing it twice must change nothing, or the two sides drift apart."""
    once = normalize_for_embedding("أَهْلاً بِكُمْ فِي ٢٠٢٦ — KV Cache")
    assert normalize_for_embedding(once) == once


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is the Gini impurity?", "Gini impurity?"),
        ("ما هي قيمه الفاتوره؟", "قيمه الفاتوره؟"),
        ("Find A-12", "Find A-12"),  # a code stays whole, even with an "a" in it
        ("What is it?", ""),  # only small words: nothing left
    ],
)
def test_remove_stopwords(question, expected):
    assert remove_stopwords(question) == expected
