from abc import ABC, abstractmethod

from .VectorDBSchemas import KeywordQuery, RetrievedChunk


class KeywordSearch(ABC):
    """Optional ability: find chunks by their exact words."""

    @abstractmethod
    async def keyword_search(
        self,
        collection: str,
        query: KeywordQuery,
    ) -> list[RetrievedChunk]:
        """Best match first. One shared word is enough to match."""
