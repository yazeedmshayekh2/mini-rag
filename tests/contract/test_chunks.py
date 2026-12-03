"""Contract: what EVERY ChunkRepository must do, whatever database is behind it."""

from src.domain.entities import Asset, DataChunk


def make_chunks(project_id: str, asset_id: str, count: int) -> list[DataChunk]:
    return [
        DataChunk(
            chunk_text=f"text {i}",
            chunk_metadata={"page": i},
            chunk_order=i,
            chunk_project_id=project_id,
            chunk_asset_id=asset_id,
        )
        for i in range(1, count + 1)
    ]


async def read_pages(
    chunks, project_id: str, asset_id: str, page_size: int = 64
) -> list[list[DataChunk]]:
    return [
        page
        async for page in chunks.iter_asset_chunks(
            project_id, asset_id, page_size=page_size
        )
    ]


async def count_chunks(chunks, project_id: str, asset_id: str) -> int:
    return sum(len(page) for page in await read_pages(chunks, project_id, asset_id))


async def create_asset(assets, project_id: str, name: str, content_hash: str) -> str:
    saved, _ = await assets.create_or_get_by_hash(
        Asset(
            asset_project_id=project_id,
            asset_type="file",
            asset_name=name,
            asset_content_hash=content_hash,
        )
    )
    return saved.id


# ---------- insert ----------
async def test_insert_many_returns_how_many_were_saved(chunks, project_id, asset_id):
    assert await chunks.insert_many(make_chunks(project_id, asset_id, 150)) == 150


async def test_insert_many_with_nothing_returns_zero(chunks):
    assert await chunks.insert_many([]) == 0


# ---------- iterate ----------
async def test_chunks_come_back_in_pages(chunks, project_id, asset_id):
    await chunks.insert_many(make_chunks(project_id, asset_id, 150))

    pages = await read_pages(chunks, project_id, asset_id, page_size=64)

    assert [len(page) for page in pages] == [64, 64, 22]


async def test_every_chunk_comes_back_exactly_once(chunks, project_id, asset_id):
    await chunks.insert_many(make_chunks(project_id, asset_id, 150))

    all_chunks = [
        c for page in await read_pages(chunks, project_id, asset_id) for c in page
    ]

    assert sorted(c.chunk_order for c in all_chunks) == list(range(1, 151))
    assert len({c.id for c in all_chunks}) == 150  # 150 different ids: no repeats


async def test_no_empty_page_at_the_end(chunks, project_id, asset_id):
    await chunks.insert_many(make_chunks(project_id, asset_id, 128))

    pages = await read_pages(chunks, project_id, asset_id, page_size=64)

    assert [len(page) for page in pages] == [64, 64]


async def test_asset_without_chunks_yields_no_pages(chunks, project_id, asset_id):
    assert await read_pages(chunks, project_id, asset_id) == []


async def test_chunk_data_survives_the_round_trip(chunks, project_id, asset_id):
    await chunks.insert_many(make_chunks(project_id, asset_id, 1))

    [[chunk]] = await read_pages(chunks, project_id, asset_id)

    assert isinstance(chunk.id, str)
    assert chunk.chunk_text == "text 1"
    assert chunk.chunk_metadata == {"page": 1}
    assert chunk.chunk_project_id == project_id
    assert chunk.chunk_asset_id == asset_id


async def test_iterating_one_asset_ignores_other_assets(
    chunks, assets, project_id, asset_id
):
    other_asset_id = await create_asset(assets, project_id, "b.txt", "h2")
    await chunks.insert_many(make_chunks(project_id, asset_id, 5))
    await chunks.insert_many(make_chunks(project_id, other_asset_id, 3))

    assert await count_chunks(chunks, project_id, asset_id) == 5


# ---------- delete ----------
async def test_delete_by_asset_only_deletes_that_asset(
    chunks, assets, project_id, asset_id
):
    other_asset_id = await create_asset(assets, project_id, "b.txt", "h2")
    await chunks.insert_many(make_chunks(project_id, asset_id, 5))
    await chunks.insert_many(make_chunks(project_id, other_asset_id, 3))

    assert await chunks.delete_by_asset(project_id, asset_id) == 5

    assert await count_chunks(chunks, project_id, asset_id) == 0
    assert await count_chunks(chunks, project_id, other_asset_id) == 3


async def test_delete_by_project_only_deletes_that_project(
    chunks, assets, projects, project_id, asset_id
):
    other_project_id = (await projects.get_or_create("other")).id
    other_asset_id = await create_asset(assets, other_project_id, "c.txt", "h3")
    await chunks.insert_many(make_chunks(project_id, asset_id, 5))
    await chunks.insert_many(make_chunks(other_project_id, other_asset_id, 2))

    assert await chunks.delete_by_project(project_id) == 5

    assert await count_chunks(chunks, other_project_id, other_asset_id) == 2


async def test_deleting_nothing_returns_zero(chunks, project_id, asset_id):
    assert await chunks.delete_by_asset(project_id, asset_id) == 0
