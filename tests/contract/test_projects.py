"""Contract: what EVERY ProjectRepository must do, whatever database is behind it."""

import asyncio


async def test_get_or_create_returns_a_string_id(projects):
    project = await projects.get_or_create("demo1")

    assert isinstance(project.id, str)
    assert project.project_id == "demo1"


async def test_get_or_create_twice_returns_the_same_project(projects):
    first = await projects.get_or_create("demo1")
    second = await projects.get_or_create("demo1")

    assert first.id == second.id


async def test_different_public_ids_get_different_projects(projects):
    a = await projects.get_or_create("alpha")
    b = await projects.get_or_create("beta")

    assert a.id != b.id


async def test_get_by_public_id_finds_a_created_project(projects):
    created = await projects.get_or_create("demo1")

    found = await projects.get_by_public_id("demo1")

    assert found is not None
    assert found.id == created.id


async def test_get_by_public_id_returns_none_when_missing(projects):
    assert await projects.get_by_public_id("nope") is None


async def test_concurrent_get_or_create_creates_only_one_project(projects):
    results = await asyncio.gather(
        *[projects.get_or_create("race1") for _ in range(10)]
    )

    assert len({p.id for p in results}) == 1
