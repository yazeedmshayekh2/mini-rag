import re

# gpt-oss sometimes falls back to its trained-in citation style: 【1†L1-L2】 or 【3】
NATIVE_CITATION = re.compile(r"【\s*(\d{1,2})(?:†[^】]*)?】")


def normalize_citations(text: str) -> str:
    return NATIVE_CITATION.sub(r"[\1]", text)


class CitationNormalizer:
    """Rewrites 【n…】 to [n] in a token stream, even when a marker is split across tokens."""

    _MAX_HOLD = 40  # an unclosed 【 longer than this is not a citation: release it

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, text: str) -> str:
        self._pending += text
        start = self._pending.rfind("【")
        is_open = start != -1 and "】" not in self._pending[start:]
        if is_open and len(self._pending) - start <= self._MAX_HOLD:
            ready, self._pending = (
                self._pending[:start],
                self._pending[start:],
            )  # hold the open marker
        else:
            ready, self._pending = self._pending, ""
        return normalize_citations(ready)

    def flush(self) -> str:
        ready, self._pending = self._pending, ""
        return normalize_citations(ready)


class NoAnswerDetector:
    """Holds back the start of the stream while it could still be the NO_ANSWER sentinel."""

    def __init__(self, sentinel: str) -> None:
        self._sentinel = sentinel
        self._buffer = ""
        self._released = False  # True once we know it's a real answer

    def _candidate(self) -> str:
        return self._buffer.strip().rstrip(".")  # tolerate "NO_ANSWER."

    def feed(self, text: str) -> str:
        if self._released:
            return text
        self._buffer += text
        if self._sentinel.startswith(self._candidate()):
            return ""  # could still become NO_ANSWER: hold
        self._released = True
        out, self._buffer = self._buffer, ""
        return out

    def is_no_answer(self) -> bool:
        """Call at end of stream."""
        return not self._released and self._candidate() == self._sentinel

    def flush(self) -> str:
        out, self._buffer = self._buffer, ""
        return out
