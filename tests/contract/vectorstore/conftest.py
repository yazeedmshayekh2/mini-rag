"""Fixtures for vector store contract tests: every test runs once per vector backend."""

import uuid
from collections.abc import AsyncIterator, Callable

import pytest

from src.helpers.config import get_settings
from src.stores.vectordb.VectorDBEnums import PayloadFieldType
from src.stores.vectordb.VectorDBExceptions import VectorStoreConnectionError
from src.stores.vectordb.VectorDBInterface import VectorStore
from src.stores.vectordb.VectorDBSchemas import CollectionSpec


def qdrant_store() -> VectorStore:
    from src.stores.vectordb.providers.QdrantProvider import QdrantProvider

    s = get_settings()
    api_key = s.QDRANT_API_KEY.get_secret_value() if s.QDRANT_API_KEY else None
    return QdrantProvider(url=s.QDRANT_URL, api_key=api_key)


VECTOR_BACKENDS: dict[str, Callable[[], VectorStore]] = {
    "qdrant": qdrant_store,
    # "pgvector": pgvector_store,   <- C3 adds this line
}


@pytest.fixture(params=list(VECTOR_BACKENDS))
async def store(request) -> AsyncIterator[VectorStore]:
    store = VECTOR_BACKENDS[request.param]()
    try:
        await store.connect()
    except VectorStoreConnectionError:
        pytest.skip(f"{request.param} is not reachable")
    yield store
    await store.close()


@pytest.fixture
async def spec(store) -> AsyncIterator[CollectionSpec]:
    """A fresh, empty collection for tiny 3-number vectors. Deleted after the test."""
    spec = CollectionSpec(
        name=f"contract_{uuid.uuid4().hex[:8]}",
        vector_size=3,
        indexed_fields={
            "asset_id": PayloadFieldType.KEYWORD,
            "chunk_order": PayloadFieldType.INTEGER,
        },
    )
    await store.ensure_collection(spec)
    yield spec
    await store.delete_collection(spec.name)
