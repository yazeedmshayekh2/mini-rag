from collections.abc import Sequence
from dataclasses import replace

from src.stores.vectordb.VectorDBSchemas import RetrievedChunk

RRF_K = 60  # the usual default: keeps one first place from winning alone


def reciprocal_rank_fusion(
    *rankings: Sequence[RetrievedChunk], k: int = RRF_K
) -> list[RetrievedChunk]:
    """Merge ranked lists. Only positions count; the original scores are ignored."""
    points: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}

    for ranking in rankings:
        for place, chunk in enumerate(ranking, start=1):
            points[chunk.id] = points.get(chunk.id, 0.0) + 1 / (k + place)
            chunks.setdefault(chunk.id, chunk)

    best_first = sorted(points, key=lambda id: points[id], reverse=True)
    return [replace(chunks[id], score=points[id]) for id in best_first]
