import logging

from bson import ObjectId

from src.stores.llm.LLMEnums import DocumentType
from src.stores.llm.LLMInterace import EmbeddingProvider
from src.stores.vectordb.VectorDBInterface import VectorStore
from src.stores.vectordb.VectorDBSchemas import (
    MetadataFilter,
    RetrievedChunk,
    SearchQuery,
)

from src.stores.llm.text_utils import normalize_for_embedding

logger = logging.getLogger(__name__)


class RetrievalService:
    """Question in, relevant chunks out. Shared by /search, /answer and evaluation."""

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        collection: str,
        default_top_k: int = 5,
        score_threshold: float | None = None,
        overfetch_factor: int = 3,
        max_candidates: int = 100,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.collection = collection
        self.default_top_k = default_top_k
        self.score_threshold = score_threshold
        self.overfetch_factor = overfetch_factor
        self.max_candidates = max_candidates

    async def retrieve(
        self,
        project_id: ObjectId,
        query: str,
        *,
        top_k: int | None = None,
        asset_ids: list[ObjectId] | None = None,
    ) -> list[RetrievedChunk]:
        query = query.strip()
        if not query:
            return []

        # same model + same normalization as indexing; QUERY side of the asymmetry
        [vector] = await self.embedder.embed_text(
            [query], document_type=DocumentType.QUERY
        )

        metadata_filter = (
            MetadataFilter(any_of={"asset_id": [str(a) for a in asset_ids]})
            if asset_ids  # None or [] -> no asset filter (the adapter rejects an empty any_of)
            else None
        )

        k = top_k or self.default_top_k
        candidates = await self.vector_store.search(
            self.collection,
            SearchQuery(
                project_id=str(project_id),
                vector=vector,
                limit=min(k * self.overfetch_factor, self.max_candidates),
                score_threshold=self.score_threshold,
                filter=metadata_filter,
            ),
        )
        unique = self._dedupe(candidates)
        chunks = unique[:k]

        logger.info(
            "Retrieved %d chunks for project %s (query_len=%d, top_k=%d, candidates=%d, duplicates=%d)",
            len(chunks),
            project_id,
            len(query),
            k,
            len(candidates),
            len(candidates) - len(unique),
        )
        return chunks

    @staticmethod
    def _dedupe(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Keep the best-scoring copy of each distinct text (input is sorted by score)."""
        seen: set[str] = set()
        unique: list[RetrievedChunk] = []
        for chunk in chunks:
            key = normalize_for_embedding(chunk.text).casefold()
            if key in seen:
                continue
            seen.add(key)
            unique.append(chunk)
        return unique
