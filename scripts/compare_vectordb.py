"""Ask Qdrant and pgvector the same questions and compare the results. Only reads.

Run:  uv run python -m scripts.compare_vectordb <project_id>
"""

import asyncio
import sys
import time

from src.helpers.config import get_settings
from src.stores.database.DatabaseProviderFactory import DatabaseProviderFactory
from src.stores.llm.LLMEnums import DocumentType
from src.stores.llm.LLMProviderFactory import LLMProviderFactory
from src.stores.vectordb.collections import chunks_collection_name
from src.stores.vectordb.VectorDBEnums import VectorDBProvider
from src.stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.stores.vectordb.VectorDBSchemas import SearchQuery

QUESTIONS = [
    "What is data leakage?",
    "What are the kinds of missing data?",
    "What is the bias-variance tradeoff?",
    "ما هو تسرب البيانات؟",
]
ROUNDS = 20  # repeat each search, then take the middle time


def make_store(settings, backend: VectorDBProvider):
    chosen = settings.model_copy(update={"VECTOR_DB_BACKEND": backend})
    return VectorDBProviderFactory(chosen).create()


async def timed_search(store, collection: str, query: SearchQuery):
    times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        hits = await store.search(collection, query)
        times.append((time.perf_counter() - start) * 1000)
    return hits, sorted(times)[ROUNDS // 2]


async def main(public_id: str) -> None:
    s = get_settings()
    collection = chunks_collection_name(
        s.VECTOR_DB_COLLECTION_PREFIX, s.EMBEDDING_MODEL_ID, s.EMBEDDING_MODEL_SIZE
    )
    async with DatabaseProviderFactory(s).create() as database:
        project = await database.projects().get_by_public_id(public_id)
    if project is None:
        raise SystemExit(f"Project '{public_id}' does not exist")

    embedder = LLMProviderFactory(s).create_embedding_client()
    vectors = await embedder.embed_text(QUESTIONS, DocumentType.QUERY)
    await embedder.close()

    async with (
        make_store(s, VectorDBProvider.QDRANT) as qdrant,
        make_store(s, VectorDBProvider.PGVECTOR) as pgvector,
    ):
        print("Stored: qdrant", await qdrant.count(collection, project.id), end=", ")
        print("pgvector", await pgvector.count(collection, project.id))

        for question, vector in zip(QUESTIONS, vectors, strict=True):
            query = SearchQuery(project_id=project.id, vector=vector, limit=5)
            q_hits, q_ms = await timed_search(qdrant, collection, query)
            p_hits, p_ms = await timed_search(pgvector, collection, query)

            same = len({h.id for h in q_hits} & {h.id for h in p_hits})
            print(f"\n{question}")
            print(f"  same chunks: {same} of {len(q_hits)}")
            print(f"  top score:   qdrant {q_hits[0].score:.4f}, pgvector {p_hits[0].score:.4f}")
            print(f"  time:        qdrant {q_ms:.1f} ms, pgvector {p_ms:.1f} ms")


if len(sys.argv) != 2:
    raise SystemExit(__doc__)
asyncio.run(main(sys.argv[1]))
