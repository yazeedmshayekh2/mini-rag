import pytest

from src.stores.vectordb.VectorDBSchemas import RetrievedChunk


def _make_chunk(
    n: int,
    text: str | None = None,
    *,
    score: float = 0.5,
    page: int | None = 0,
    asset: str = "doc.pdf",
) -> RetrievedChunk:
    metadata: dict = {"asset_name": asset, "chunk_order": n}
    if page is not None:  # text files have no page
        metadata["page"] = page
    return RetrievedChunk(
        id=f"chunk-{n}",
        project_id="project-1",
        text=text if text is not None else f"fact number {n}",
        score=score,
        metadata=metadata,
    )


@pytest.fixture
def make_chunk():
    """Factory fixture: make_chunk(1), make_chunk(2, "custom text", page=None), ..."""
    return _make_chunk
