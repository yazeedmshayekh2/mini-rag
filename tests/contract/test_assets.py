"""Contract: what EVERY AssetRepository must do, whatever database is behind it."""

import asyncio

import pytest

from src.domain.entities import Asset
from src.domain.errors import DuplicateError, UniqueRule


def make_asset(
    project_id: str,
    name: str = "a.txt",
    content_hash: str | None = "h1",
    asset_type: str = "file",
) -> Asset:
    return Asset(
        asset_project_id=project_id,
        asset_type=asset_type,
        asset_name=name,
        asset_size=3,
        asset_content_hash=content_hash,
    )


# ---------- create_or_get_by_hash ----------
async def test_new_asset_is_created_with_a_string_id(assets, project_id):
    saved, created = await assets.create_or_get_by_hash(make_asset(project_id))

    assert created is True
    assert isinstance(saved.id, str)
    assert saved.asset_name == "a.txt"


async def test_same_content_returns_the_existing_asset(assets, project_id):
    first, _ = await assets.create_or_get_by_hash(make_asset(project_id, name="a.txt"))

    second, created = await assets.create_or_get_by_hash(
        make_asset(project_id, name="b.txt")
    )

    assert created is False
    assert second.id == first.id
    assert second.asset_name == "a.txt"  # the ORIGINAL is returned, not the new name


async def test_same_content_in_another_project_is_a_new_asset(
    assets, projects, project_id
):
    other_project_id = (await projects.get_or_create("other")).id
    await assets.create_or_get_by_hash(make_asset(project_id))

    _, created = await assets.create_or_get_by_hash(make_asset(other_project_id))

    assert created is True


async def test_same_name_with_different_content_raises_duplicate_error(
    assets, project_id
):
    await assets.create_or_get_by_hash(make_asset(project_id, content_hash="h1"))

    with pytest.raises(DuplicateError) as exc_info:
        await assets.create_or_get_by_hash(make_asset(project_id, content_hash="h2"))

    assert exc_info.value.rule is UniqueRule.ASSET_NAME


async def test_assets_without_a_hash_are_never_duplicates(assets, project_id):
    _, first_created = await assets.create_or_get_by_hash(
        make_asset(project_id, name="a.txt", content_hash=None)
    )
    _, second_created = await assets.create_or_get_by_hash(
        make_asset(project_id, name="b.txt", content_hash=None)
    )

    assert first_created and second_created


async def test_concurrent_identical_uploads_create_only_one_asset(assets, project_id):
    # real uploads get unique names (generate_unique_file_path) but the same content
    results = await asyncio.gather(
        *[
            assets.create_or_get_by_hash(make_asset(project_id, name=f"copy{i}.txt"))
            for i in range(10)
        ]
    )

    assert len({asset.id for asset, _ in results}) == 1
    assert sum(created for _, created in results) == 1


# ---------- reads ----------
async def test_get_by_name(assets, project_id):
    saved, _ = await assets.create_or_get_by_hash(make_asset(project_id))

    assert (await assets.get_by_name(project_id, "a.txt")).id == saved.id
    assert await assets.get_by_name(project_id, "missing.txt") is None


async def test_get_by_names_returns_only_existing_names(assets, project_id):
    saved, _ = await assets.create_or_get_by_hash(make_asset(project_id))

    found = await assets.get_by_names(project_id, ["a.txt", "missing.txt"])

    assert [a.id for a in found] == [saved.id]


async def test_get_by_names_with_no_names_returns_empty_list(assets, project_id):
    assert await assets.get_by_names(project_id, []) == []


async def test_list_by_project_can_filter_by_type(assets, project_id):
    await assets.create_or_get_by_hash(
        make_asset(project_id, name="a.txt", content_hash="h1")
    )
    await assets.create_or_get_by_hash(
        make_asset(project_id, name="site", content_hash="h2", asset_type="url")
    )

    all_assets = await assets.list_by_project(project_id)
    files_only = await assets.list_by_project(project_id, asset_type="file")

    assert len(all_assets) == 2
    assert [a.asset_name for a in files_only] == ["a.txt"]


async def test_reads_never_leak_across_projects(assets, projects, project_id):
    other_project_id = (await projects.get_or_create("other")).id
    await assets.create_or_get_by_hash(make_asset(project_id))

    assert await assets.get_by_name(other_project_id, "a.txt") is None
    assert await assets.get_by_names(other_project_id, ["a.txt"]) == []
    assert await assets.list_by_project(other_project_id) == []
