import logging
import time
import re
from dataclasses import dataclass, field
from collections.abc import AsyncIterator

from bson import ObjectId

from src.services.PromptBuilder import (
    RagPrompt,
    NO_ANSWER_MESSAGES,
    NO_ANSWER_TOKEN,
    PromptBuilder,
    SourceRef,
)
from src.services.RetrievalService import RetrievalService
from src.stores.llm.LLMEnums import Language, MessageRole
from src.stores.llm.LLMExceptions import ProviderResponseError
from src.stores.llm.LLMInterace import GenerationProvider
from src.stores.llm.text_utils import detect_language
from src.services.StreamFilters import (
    CitationNormalizer,
    NoAnswerDetector,
    normalize_citations,
)

logger = logging.getLogger(__name__)

_CITATION = re.compile(r"\[(\d{1,2})\]")


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    language: Language
    answerable: bool
    citations: list[SourceRef] = field(default_factory=list)  # cited AND real
    sources: list[SourceRef] = field(default_factory=list)  # everything the model saw


@dataclass(frozen=True, slots=True)
class PreparedAnswer:
    """Everything that can fail with an HTTP status is done by the time this exists."""

    language: Language
    prompt: RagPrompt | None  # None -> nothing retrieved: no LLM call


# ---------- domain events: the route decides how they look on the wire ----------
@dataclass(frozen=True, slots=True)
class SourcesEvent:
    language: Language
    sources: list[SourceRef]


@dataclass(frozen=True, slots=True)
class TokenEvent:
    text: str


@dataclass(frozen=True, slots=True)
class DoneEvent:
    result: AnswerResult


AnswerEvent = SourcesEvent | TokenEvent | DoneEvent


class AnswerService:
    """Retrieve -> build a grounded prompt -> generate -> verify citations."""

    def __init__(
        self,
        *,
        retrieval: RetrievalService,
        generator: GenerationProvider,
        prompt_builder: PromptBuilder,
    ):
        self.retrieval = retrieval
        self.generator = generator
        self.prompt_builder = prompt_builder

    # ---------- phase 1: retrieval + prompt (errors here become HTTP statuses) ----------
    async def prepare(
        self,
        project_id: ObjectId,
        question: str,
        *,
        top_k: int | None = None,
        asset_ids: list[ObjectId] | None = None,
    ) -> PreparedAnswer:
        language = detect_language(question)
        chunks = await self.retrieval.retrieve(
            project_id, question, top_k=top_k, asset_ids=asset_ids
        )
        if not chunks:  # level 1: nothing to ground on
            return PreparedAnswer(language=language, prompt=None)
        return PreparedAnswer(
            language=language,
            prompt=self.prompt_builder.build(question, chunks, language),
        )

    # ---------- phase 2a: non-streaming ----------
    async def answer(
        self,
        project_id: ObjectId,
        question: str,
        *,
        top_k: int | None = None,
        asset_ids: list[ObjectId] | None = None,
    ) -> AnswerResult:
        prepared = await self.prepare(
            project_id, question, top_k=top_k, asset_ids=asset_ids
        )
        if prepared.prompt is None:
            return self._no_answer(prepared.language, sources=[])
        raw = await self.generator.generate_text(**self._messages(prepared.prompt))
        return self._finalize(prepared.prompt, normalize_citations(raw).strip())

    # ---------- phase 2b: streaming ----------
    async def stream(self, prepared: PreparedAnswer) -> AsyncIterator[AnswerEvent]:
        prompt = prepared.prompt
        yield SourcesEvent(
            language=prepared.language, sources=prompt.sources if prompt else []
        )

        if prompt is None:  # nothing retrieved: no LLM call
            result = self._no_answer(prepared.language, sources=[])
            yield TokenEvent(result.answer)
            yield DoneEvent(result)
            return

        detector = NoAnswerDetector(NO_ANSWER_TOKEN)
        normalizer = CitationNormalizer()
        parts: list[str] = []
        started = time.perf_counter()
        first_token_at: float | None = None
        completed = False
        try:
            async for delta in self.generator.stream_text(**self._messages(prompt)):
                text = normalizer.feed(detector.feed(delta))
                if text:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    parts.append(text)
                    yield TokenEvent(text)

            if detector.is_no_answer():  # level 2, detected without leaking "NO_ANSWER"
                result = self._no_answer(prepared.language, sources=prompt.sources)
                yield TokenEvent(result.answer)
            else:
                tail = normalizer.feed(detector.flush()) + normalizer.flush()
                if tail:
                    parts.append(tail)
                    yield TokenEvent(tail)
                result = self._finalize(prompt, "".join(parts).strip())

            completed = True
            yield DoneEvent(result)
        finally:
            ttft_ms = (first_token_at - started) * 1000 if first_token_at else None
            logger.info(
                "Answer stream %s (ttft_ms=%s, total_ms=%.0f, tokens=%d)",
                "completed" if completed else "cancelled or failed",
                f"{ttft_ms:.0f}" if ttft_ms is not None else "-",
                (time.perf_counter() - started) * 1000,
                len(parts),
            )

    # ---------- shared ----------
    def _messages(self, prompt: RagPrompt) -> dict:
        return {
            "prompt": prompt.user,
            "chat_history": [
                self.generator.construct_prompt(prompt.system, MessageRole.SYSTEM)
            ],
        }

    def _finalize(self, prompt: RagPrompt, answer: str) -> AnswerResult:
        """Same checks for both paths: empty -> error, sentinel -> no answer, verify citations."""
        if not answer:
            raise ProviderResponseError("Generation returned no text")
        if answer.strip(" .") == NO_ANSWER_TOKEN:
            return self._no_answer(prompt.language, sources=prompt.sources)

        citations, invalid = self._verify_citations(answer, prompt.sources)
        if invalid:
            logger.warning("Model cited sources that don't exist: %s", invalid)
        logger.info(
            "Answered (lang=%s, sources=%d, cited=%d, answer_len=%d)",
            prompt.language.value,
            len(prompt.sources),
            len(citations),
            len(answer),
        )
        return AnswerResult(
            answer=answer,
            language=prompt.language,
            answerable=True,
            citations=citations,
            sources=prompt.sources,
        )

    @staticmethod
    def _verify_citations(
        answer: str,
        sources: list[SourceRef],
    ) -> tuple[list[SourceRef], list[int]]:
        by_number = {s.number: s for s in sources}
        cited = sorted({int(n) for n in _CITATION.findall(answer)})
        valid = [by_number[n] for n in cited if n in by_number]
        invalid = [n for n in cited if n not in by_number]
        return valid, invalid

    @staticmethod
    def _no_answer(language: Language, sources: list[SourceRef]) -> AnswerResult:
        return AnswerResult(
            answer=NO_ANSWER_MESSAGES[language],
            language=language,
            answerable=False,
            sources=sources,
        )
