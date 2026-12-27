"""
Hand-written fakes: real (tiny) implementations of the ports, for tests.

They SUBCLASS the interfaces on purpose: if GenerationProvider gains an abstract
method, every fake fails to instantiate, so tests can't silently drift from the contract.
"""

from collections.abc import AsyncIterator


from src.stores.llm.LLMEnums import MessageRole
from src.stores.llm.LLMInterace import EmbeddingProvider, GenerationProvider
from src.stores.vectordb.KeywordSearchInterface import KeywordSearch
from src.stores.vectordb.VectorDBInterface import VectorStore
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
        project_id: str,
        query: str,
        *,
        top_k: int | None = None,
        asset_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        return self.chunks


class FakeEmbedder(EmbeddingProvider):
    """Every text becomes the same tiny vector: retrieval tests don't need real meaning."""

    def set_embedding_model(self, model_id: str, embedding_size: int) -> None:
        pass

    async def embed_text(self, texts, document_type=None) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    async def close(self) -> None:
        pass


class FakeSearch(VectorStore, KeywordSearch):
    """Returns scripted rankings and records the queries it was asked."""

    def __init__(self, meaning: list[RetrievedChunk], words: list[RetrievedChunk]):
        self.meaning = meaning
        self.words = words
        self.queries: list = []

    async def search(self, collection, query):
        self.queries.append(query)
        return self.meaning

    async def keyword_search(self, collection, query):
        self.queries.append(query)
        return self.words

    # not used by retrieval
    async def connect(self): ...
    async def close(self): ...
    async def ensure_collection(self, spec): ...
    async def get_collection_info(self, name): ...
    async def delete_collection(self, name): ...
    async def upsert(self, collection, records): ...
    async def delete(self, collection, project_id, filter=None): ...
    async def count(self, collection, project_id, filter=None): ...
