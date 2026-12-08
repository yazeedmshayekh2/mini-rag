import pytest

from src.services.AnswerService import (
    AnswerService,
    DoneEvent,
    SourcesEvent,
    TokenEvent,
)
from src.services.PromptBuilder import NO_ANSWER_MESSAGES, PromptBuilder
from src.stores.llm.LLMEnums import Language
from src.stores.llm.LLMExceptions import ProviderResponseError, ProviderUnavailableError
from tests.fakes import FakeGenerator, FakeRetrieval

PROJECT = "project-1"


def make_service(chunks, generator) -> AnswerService:
    return AnswerService(
        retrieval=FakeRetrieval(chunks),
        generator=generator,
        prompt_builder=PromptBuilder(),
    )


async def collect(service: AnswerService, question: str) -> list:
    prepared = await service.prepare(PROJECT, question)
    return [event async for event in service.stream(prepared)]


def streamed_text(events) -> str:
    return "".join(e.text for e in events if isinstance(e, TokenEvent))


class TestAnswer:
    async def test_citations_are_verified(self, make_chunk):
        gen = FakeGenerator("Use FP8 [1] and low-rank [2], see also [7].")
        result = await make_service([make_chunk(1), make_chunk(2)], gen).answer(
            PROJECT, "How?"
        )
        assert result.answerable
        assert [s.number for s in result.citations] == [1, 2]  # [7] doesn't exist

    async def test_native_citation_style_is_normalized(self, make_chunk):
        gen = FakeGenerator("heads【1†L1-L2】【2†L3】")
        result = await make_service([make_chunk(1), make_chunk(2)], gen).answer(
            PROJECT, "How?"
        )
        assert result.answer == "heads[1][2]"
        assert [s.number for s in result.citations] == [1, 2]

    async def test_nothing_retrieved_means_no_llm_call(self):
        gen = FakeGenerator("should never be used")
        result = await make_service([], gen).answer(PROJECT, "ما هي الكبسة؟")
        assert not result.answerable
        assert result.answer == NO_ANSWER_MESSAGES[Language.AR]  # localized
        assert gen.calls == []  # the LLM was never called

    async def test_sentinel_becomes_localized_message(self, make_chunk):
        gen = FakeGenerator("NO_ANSWER.")
        result = await make_service([make_chunk(1)], gen).answer(
            PROJECT, "What is kabsa?"
        )
        assert not result.answerable
        assert result.answer == NO_ANSWER_MESSAGES[Language.EN]

    async def test_empty_generation_is_an_error(self, make_chunk):
        with pytest.raises(ProviderResponseError):
            await make_service([make_chunk(1)], FakeGenerator("   ")).answer(
                PROJECT, "q?"
            )

    async def test_what_the_model_is_sent(self, make_chunk):
        gen = FakeGenerator("ok [1]")
        await make_service([make_chunk(1)], gen).answer(PROJECT, "ما هو الكاش؟")
        system, prompt = gen.calls[0]["chat_history"][0], gen.calls[0]["prompt"]
        assert system["role"] == "system"
        assert "Answer in Arabic" in system["content"]
        assert prompt.endswith("Question: ما هو الكاش؟")


class TestStream:
    async def test_event_order_and_normalized_text(self, make_chunk):
        gen = FakeGenerator(
            stream_pieces=["Use FP8 ", "【1†L", "2】 and low-rank【2】."]
        )
        events = await collect(
            make_service([make_chunk(1), make_chunk(2)], gen), "How?"
        )
        assert isinstance(events[0], SourcesEvent)
        assert isinstance(events[-1], DoneEvent)
        assert all(isinstance(e, TokenEvent) for e in events[1:-1])
        assert streamed_text(events) == "Use FP8 [1] and low-rank[2]."
        assert [s.number for s in events[-1].result.citations] == [1, 2]

    async def test_sentinel_never_reaches_the_client(self, make_chunk):
        gen = FakeGenerator(stream_pieces=["NO_", "ANS", "WER"])
        events = await collect(make_service([make_chunk(1)], gen), "ما هي الكبسة؟")
        assert "NO_" not in streamed_text(events)
        assert streamed_text(events) == NO_ANSWER_MESSAGES[Language.AR]
        assert events[-1].result.answerable is False

    async def test_streamed_text_matches_final_answer(self, make_chunk):
        # the client builds the answer from tokens; the `done` result must agree with it
        gen = FakeGenerator(stream_pieces=["The ", "KV cache ", "grows [1]", "."])
        events = await collect(make_service([make_chunk(1)], gen), "How?")
        assert streamed_text(events).strip() == events[-1].result.answer

    async def test_nothing_retrieved_streams_message_without_llm(self):
        gen = FakeGenerator(stream_pieces=["never"])
        events = await collect(make_service([], gen), "How?")
        assert [type(e) for e in events] == [SourcesEvent, TokenEvent, DoneEvent]
        assert gen.calls == []

    async def test_mid_stream_failure_after_partial_output(self, make_chunk):
        gen = FakeGenerator(
            stream_pieces=["Partial ", "answer"],
            error=ProviderUnavailableError("Groq died"),
        )
        service = make_service([make_chunk(1)], gen)
        prepared = await service.prepare(PROJECT, "How?")
        received = []
        with pytest.raises(
            ProviderUnavailableError
        ):  # the route turns this into `error`
            async for event in service.stream(prepared):
                received.append(event)
        assert streamed_text(received) == "Partial answer"
        assert not any(isinstance(e, DoneEvent) for e in received)  # no false "done"
