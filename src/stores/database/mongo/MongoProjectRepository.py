from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from src.domain.entities import Project
from src.domain.repositories import ProjectRepository

from .mappers import project_from_doc, project_to_doc
from .schema import PROJECTS

from .errors import translate_connection_errors


@translate_connection_errors
class MongoProjectRepository(ProjectRepository):
    def __init__(self, db: AsyncDatabase):
        self.collection = db[PROJECTS]

    async def get_by_public_id(self, project_id: str) -> Project | None:
        doc = await self.collection.find_one({"project_id": project_id})
        return project_from_doc(doc) if doc else None

    async def get_or_create(self, project_id: str) -> Project:
        existing = await self.get_by_public_id(project_id)
        if existing:
            return existing

        project = Project(project_id=project_id)
        try:
            result = await self.collection.insert_one(project_to_doc(project))
        except DuplicateKeyError:
            # a concurrent request created it between our find and our insert
            winner = await self.get_by_public_id(project_id)
            if winner is None:
                raise  # the conflict wasn't on project_id: a real bug, don't hide it
            return winner

        return project.model_copy(update={"id": str(result.inserted_id)})
