from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.domain.entities import Project
from src.domain.repositories import ProjectRepository

from .mappers import project_from_row
from .tables import ProjectRow


class PostgresProjectRepository(ProjectRepository):
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self._sessions = sessions

    async def get_by_public_id(self, project_id: str) -> Project | None:
        async with self._sessions() as session:
            row = await session.scalar(
                select(ProjectRow).where(ProjectRow.project_id == project_id)
            )
        return project_from_row(row) if row else None

    async def get_or_create(self, project_id: str) -> Project:
        Project(project_id=project_id)  # validate BEFORE touching the database

        insert_if_new = (
            insert(ProjectRow)
            .values(project_id=project_id)
            .on_conflict_do_nothing(index_elements=[ProjectRow.project_id])
            .returning(ProjectRow)
        )
        async with (
            self._sessions.begin() as session
        ):  # one transaction, committed at the end
            row = await session.scalar(insert_if_new)
            if (
                row is None
            ):  # it already existed (maybe created a moment ago by another request)
                row = await session.scalar(
                    select(ProjectRow).where(ProjectRow.project_id == project_id)
                )

        return project_from_row(row=row)
