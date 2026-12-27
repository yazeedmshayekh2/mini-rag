"""Ask the same questions with meaning-only and with hybrid search. Only reads.

Run:  uv run python -m scripts.compare_hybrid <project_id> ["question" ...]
"""

import asyncio
import sys

from src.helpers.config import get_settings
from src.services.RetrievalService import RetrievalService
from src.stores.database.DatabaseProviderFactory import DatabaseProviderFactory
from src.stores.llm.LLMProviderFactory import LLMProviderFactory
from src.stores.vectordb.collections import chunks_collection_name
from src.stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory

QUESTIONS = sys.argv[2:] or [
    "What is the bias-variance tradeoff?",
    "RMSE",
    "Lasso",
    "ما هو تسرب البيانات؟",
]


def show(chunks) -> list[str]:
    return [" ".join(c.text.split())[:48] for c in chunks]


async def main(public_id: str) -> None:
    s = get_settings()
    collection = chunks_collection_name(
        s.VECTOR_DB_COLLECTION_PREFIX, s.EMBEDDING_MODEL_ID, s.EMBEDDING_MODEL_SIZE
    )
    async with DatabaseProviderFactory(s).create() as database:
        project = await database.projects().get_by_public_id(public_id)
    if project is None:
        raise SystemExit(f"Project '{public_id}' does not exist")

    async with (
        LLMProviderFactory(s).create_embedding_client() as embedder,
        VectorDBProviderFactory(s).create() as store,
    ):

        def service(keyword_search) -> RetrievalService:
            return RetrievalService(
                embedder=embedder,
                vector_store=store,
                keyword_search=keyword_search,
                collection=collection,
            )

        meaning_only, hybrid = service(None), service(store)

        for question in QUESTIONS:
            before = await meaning_only.retrieve(project.id, question, top_k=3)
            after = await hybrid.retrieve(project.id, question, top_k=3)
            same = [c.id for c in before] == [c.id for c in after]
            print(f"\n{question}   ->  {'SAME' if same else 'CHANGED'}")
            for n, (b, a) in enumerate(zip(show(before), show(after)), start=1):
                print(f"  {n}. {b:<50} | {a}")


if len(sys.argv) < 2:
    raise SystemExit(__doc__)
asyncio.run(main(sys.argv[1]))
