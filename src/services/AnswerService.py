import logging
import re
from dataclasses import dataclass, field

from bson import ObjectId

from src.services.PromptBuilder import (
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

logger = logging.getLogger(__name__)

_CITATION = re.compile(r"\[(\d{1,2})\]")
# gpt-oss sometimes falls back to its trained-in citation style: 【1†L1-L2】 or 【3】
_NATIVE_CITATION = re.compile(r"【\s*(\d{1,2})(?:†[^】]*)?】")


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    language: Language
    answerable: bool
    citations: list[SourceRef] = field(default_factory=list)  # cited AND real
    sources: list[SourceRef] = field(default_factory=list)  # everything the model saw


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

    async def answer(
        self,
        project_id: ObjectId,
        question: str,
        *,
        top_k: int | None = None,
        asset_ids: list[ObjectId] | None = None,
    ) -> AnswerResult:
        language = detect_language(question)

        chunks = await self.retrieval.retrieve(
            project_id=project_id,
            query=question,
            top_k=top_k,
            asset_ids=asset_ids,
        )
        if not chunks:  # level 1: nothing to ground on -> don't call the LLM at all
            return self._no_answer(language, sources=[])

        prompt = self.prompt_builder.build(
            question=question,
            chunks=chunks,
            language=language,
        )
        raw = await self.generator.generate_text(
            prompt=prompt.user,
            chat_history=[
                self.generator.construct_prompt(prompt.system, MessageRole.SYSTEM)
            ],
        )
        answer = _NATIVE_CITATION.sub(r"[\1]", raw).strip()  # one citation format for clients
        if not answer:
            raise ProviderResponseError("Generation returned no text")

        if (
            answer.strip(" .") == NO_ANSWER_TOKEN
        ):  # level 2: the model says it isn't there
            return self._no_answer(
                language,
                sources=prompt.sources,
            )

        citations, invalid = self._verify_citations(answer, prompt.sources)
        if invalid:
            logger.warning("Model cited sources that don't exist: %s", invalid)

        logger.info(
            "Answered (lang=%s, sources=%d, cited=%d, answer_len=%d)",
            language.value,
            len(prompt.sources),
            len(citations),
            len(answer),
        )

        return AnswerResult(
            answer=answer,
            language=language,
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
