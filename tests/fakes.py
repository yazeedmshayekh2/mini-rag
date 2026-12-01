"""
Hand-written fakes: real (tiny) implementations of the ports, for tests.

They SUBCLASS the interfaces on purpose: if GenerationProvider gains an abstract
method, every fake fails to instantiate, so tests can't silently drift from the contract.
"""

from collections.abc import AsyncIterator

from bson import ObjectId

from src.stores.llm.LLMEnums import MessageRole
from src.stores.llm.LLMInterace import GenerationProvider
from src.stores.vectordb.VectorDBSchemas import RetrievedChunk


class FakeGenerator(GenerationProvider):
    """Returns scripted text and records every call, so tests can assert what the model was sent."""

    def __init__(
        self,
        reply: str = "",
        *,
        stream_pieces: list[str] | None = None,
        error: Exception | None = None,
    ):
        self.reply = reply
        self.stream_pieces = stream_pieces if stream_pieces is not None else [reply]
        self.error = error
        self.calls: list[dict] = []

    def set_generation_model(self, model_id: str) -> None:
        pass

    def construct_prompt(self, prompt: str, role: MessageRole) -> dict:
        return {"role": role.value, "content": prompt}

    async def generate_text(
        self, prompt, chat_history=None, max_output_tokens=None, temperature=None
    ) -> str:
        self.calls.append({"prompt": prompt, "chat_history": chat_history})
        if self.error:
            raise self.error
        return self.reply

    async def stream_text(
        self, prompt, chat_history=None, max_output_tokens=None, temperature=None
    ) -> AsyncIterator[str]:
        self.calls.append({"prompt": prompt, "chat_history": chat_history})
        for piece in self.stream_pieces:
            yield piece
        if self.error:  # fail AFTER some tokens: the mid-stream case
            raise self.error

    async def close(self) -> None:
        pass


class FakeRetrieval:
    """Duck-typed stand-in for RetrievalService: returns the chunks it was given."""

    def __init__(self, chunks: list[RetrievedChunk]):
        self.chunks = chunks

    async def retrieve(
        self,
        project_id: ObjectId,
        query: str,
        *,
        top_k: int | None = None,
        asset_ids: list[ObjectId] | None = None,
    ) -> list[RetrievedChunk]:
        return self.chunks
