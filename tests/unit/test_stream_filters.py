import pytest

from src.services.PromptBuilder import NO_ANSWER_TOKEN
from src.services.StreamFilters import (
    CitationNormalizer,
    NoAnswerDetector,
    normalize_citations,
)


def run(stream_filter, pieces: list[str]) -> str:
    """Feed tokens one by one, then flush: everything the client would receive."""
    return "".join(stream_filter.feed(p) for p in pieces) + stream_filter.flush()


class TestNormalizeCitations:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("heads【1†L1-L2】", "heads[1]"),
            ("【1†L1-L2】【2†L1-L2】", "[1][2]"),
            ("cache【3】.", "cache[3]."),
            ("already [1] fine", "already [1] fine"),
            ("no citations here", "no citations here"),
        ],
    )
    def test_whole_text(self, raw, expected):
        assert normalize_citations(raw) == expected


class TestCitationNormalizer:
    @pytest.mark.parametrize(
        "pieces, expected",
        [
            (["heads【1†L", "1-L2】"], "heads[1]"),  # marker split across tokens
            (["【", "2", "】"], "[2]"),  # one character per token
            (["a【1】b【2†x", "】c"], "a[1]b[2]c"),  # closed marker, then an open one
            (["plain ", "[1] text"], "plain [1] text"),
        ],
    )
    def test_split_markers(self, pieces, expected):
        assert run(CitationNormalizer(), pieces) == expected

    def test_holds_only_while_a_marker_is_open(self):
        n = CitationNormalizer()
        assert n.feed("text 【1†L") == "text "  # the open marker is held back...
        assert n.feed("1】 more") == "[1] more"  # ...and released, normalized, once closed

    def test_unclosed_bracket_is_released_not_swallowed(self):
        long_tail = "x" * 60
        out = run(CitationNormalizer(), ["math 【open bracket ", long_tail, " end"])
        assert out == "math 【open bracket " + long_tail + " end"


class TestNoAnswerDetector:
    @pytest.mark.parametrize(
        "pieces",
        [
            ["NO_ANSWER"],
            ["NO", "_ANSWER"],
            ["NO_ANS", "WER", "."],
            ["  NO_ANSWER  "],
        ],
    )
    def test_sentinel_is_never_streamed(self, pieces):
        # regression: `self._candidate == ...` (missing parentheses) compared a method
        # to a string, so the sentinel was never recognized
        d = NoAnswerDetector(NO_ANSWER_TOKEN)
        streamed = "".join(d.feed(p) for p in pieces)
        assert streamed == ""  # nothing reached the client...
        assert d.is_no_answer()  # ...and it was recognized

    @pytest.mark.parametrize(
        "pieces",
        [
            ["The ", "KV cache"],
            ["No, ", "the cache grows"],  # "No" is not "NO_ANSWER" (case matters)
            ["N", "o"],
            ["NO_ANSWER", " but then more text"],  # sentinel followed by text: real answer
        ],
    )
    def test_real_answers_pass_through_unchanged(self, pieces):
        d = NoAnswerDetector(NO_ANSWER_TOKEN)
        streamed = "".join(d.feed(p) for p in pieces) + d.flush()
        assert streamed == "".join(pieces)
        assert not d.is_no_answer()

    def test_a_prefix_that_ends_early_is_flushed_not_lost(self):
        d = NoAnswerDetector(NO_ANSWER_TOKEN)
        assert d.feed("NO") == ""  # could still become NO_ANSWER: held
        assert not d.is_no_answer()  # but the stream ended: it wasn't the sentinel
        assert d.flush() == "NO"  # so the held text is still delivered
