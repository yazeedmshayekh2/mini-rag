import asyncio
import logging

from bson import ObjectId
from pymongo.asynchronous.database import AsyncDatabase
from fastapi import APIRouter, BackgroundTasks, Request, status, HTTPException

from src.models.db_schemas.project import Project
from src.routes.schemas.nlp import AnswerRequest, AnswerResponse, Citation

from ..dependencies import (
    AnswerServiceDep,
    ChunksCollectionDep,
    DbDep,
    IndexingServiceDep,
    ProjectDep,
    RetrievalServiceDep,
    VectorStoreDep,
)
from ..models import AssetModel
from ..models.enums import IndexStatusEnum, ResponseEnum
from ..services.IndexingService import IndexingService
from .schemas import (
    FailedAsset,
    IndexInfoResponse,
    IndexPushResponse,
    PushRequest,
    StatusBucket,
    SearchHit,
    SearchRequest,
    SearchResponse,
)

logger = logging.getLogger(__name__)

nlp_router = APIRouter(prefix="/api/v1/nlp", tags=["api_v1", "nlp"])


async def run_indexing(
    service: IndexingService, project_id: ObjectId, force: bool
) -> None:
    """Background entry point. Nobody is listening for this exception, so log it."""
    try:
        await service.index_project(project_id=project_id, force=force)
    except Exception:
        logger.exception("Background indexing crashed for project %s", project_id)


async def resolve_asset_ids(
    db: AsyncDatabase, project: Project, file_ids: list[str] | None
) -> list[ObjectId] | None:
    """Public file_ids -> internal asset _ids, scoped to the project. 404 on unknown names."""
    if not file_ids:
        return None
    assets = await AssetModel(db).get_asset_by_names(project.id, file_ids)
    missing = set(file_ids) - {a.asset_name for a in assets}
    if missing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "signal": ResponseEnum.ASSET_NOT_FOUND.value,
                "missing": sorted(missing),
            },
        )
    return [a.id for a in assets]


@nlp_router.post(
    "/index/push/{project_id}",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IndexPushResponse,
)
async def push_index(
    request: Request,
    project: ProjectDep,
    service: IndexingServiceDep,
    backgroud_tasks: BackgroundTasks,
    push: PushRequest = PushRequest(),
):
    backgroud_tasks.add_task(
        run_indexing, service=service, project_id=project.id, force=push.force
    )
    return IndexPushResponse(
        signal=ResponseEnum.INDEXING_STARTED.value,
        project_id=project.project_id,
        status_url=str(request.url_for("index_info", project_id=project.project_id)),
    )


@nlp_router.get(
    "/index/info/{project_id}",
    name="index_info",
    response_model=IndexInfoResponse,
)
async def index_info(
    project: ProjectDep,
    db: DbDep,
    vector_store: VectorStoreDep,
    collection: ChunksCollectionDep,
):
    asset_model = AssetModel(db=db)
    summary, failed, points = await asyncio.gather(  # Mongo and Qdrant concurrently
        asset_model.get_index_summary(project.id),
        asset_model.get_failed_assets(project_id=project.id),
        vector_store.count(collection=collection, project_id=str(project.id)),
    )

    # stable shape: every status is present, even with zero assets
    statuses = {s: StatusBucket(**summary.get(s.value, {})) for s in IndexStatusEnum}
    is_indexing = statuses[IndexStatusEnum.INDEXING].assets > 0

    return IndexInfoResponse(
        signal=ResponseEnum.INDEX_INFO_SUCCESS.value,
        project_id=project.project_id,
        collection=collection,
        statuses=statuses,
        vector_points=points,
        is_indexing=is_indexing,
        in_sync=not is_indexing and points == statuses[IndexStatusEnum.INDEXED].chunks,
        failed_assets=[
            FailedAsset(asset_name=a.asset_name, error=a.asset_index_error)
            for a in failed
        ],
    )


@nlp_router.post("/index/search/{project_id}", response_model=SearchResponse)
async def search_index(
    project: ProjectDep,
    search: SearchRequest,
    service: RetrievalServiceDep,
    db: DbDep,
):
    asset_ids = await resolve_asset_ids(db, project, search.file_ids)
    chunks = await service.retrieve(
        project.id, search.query, top_k=search.top_k, asset_ids=asset_ids
    )

    return SearchResponse(
        signal=ResponseEnum.SEARCH_SUCCESS.value,
        project_id=project.project_id,
        hits=[SearchHit.from_chunk(c) for c in chunks],
    )


@nlp_router.post("/answer/{project_id}", response_model=AnswerResponse)
async def answer_question(
    project: ProjectDep,
    body: AnswerRequest,
    service: AnswerServiceDep,
    db: DbDep,
):
    asset_ids = await resolve_asset_ids(db, project, body.file_ids)
    result = await service.answer(
        project.id, body.query, top_k=body.top_k, asset_ids=asset_ids
    )
    return AnswerResponse(
        signal=(
            ResponseEnum.ANSWER_SUCCESS
            if result.answerable
            else ResponseEnum.ANSWER_NOT_FOUND
        ).value,
        project_id=project.project_id,
        language=result.language.value,
        answerable=result.answerable,
        answer=result.answer,
        citations=[
            Citation(number=s.number, **SearchHit.from_chunk(s.chunk).model_dump())
            for s in result.citations
        ],
    )
