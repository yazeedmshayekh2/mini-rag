from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from src.helpers.config import Settings, get_settings
from src.domain.entities import Project
from src.models.enums import ResponseEnum
from src.services.IndexingService import IndexingService
from src.stores.llm.LLMInterace import EmbeddingProvider, GenerationProvider
from src.stores.vectordb.VectorDBInterface import VectorStore
from src.services.RetrievalService import RetrievalService

from src.services.AnswerService import AnswerService
from src.services.PromptBuilder import PromptBuilder

from src.domain.repositories import AssetRepository, ChunkRepository, ProjectRepository
from src.stores.database.DatabaseInterface import Database

from src.stores.vectordb.KeywordSearchInterface import KeywordSearch


# ---------- app-scoped singletons (created once in lifespan) ----------
def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_chunks_collection(request: Request) -> str:
    return request.app.state.chunks_collection


def get_embedding_client(request: Request) -> EmbeddingProvider:
    return request.app.state.embedding_client


def get_generation_client(request: Request) -> GenerationProvider:
    return request.app.state.generation_client


def get_database(request: Request) -> Database:
    return request.app.state.database


# ---------- per-request lookups ----------
async def get_project(project_id: str, projects: ProjectRepoDep) -> Project:
    """Resolve the public project_id from the path; 404 instead of creating it."""
    project = await projects.get_by_public_id(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"signal": ResponseEnum.PROJECT_NOT_FOUND.value},
        )
    return project


# Short aliases for route signatures
SettingsDep = Annotated[Settings, Depends(get_settings)]

VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
ChunksCollectionDep = Annotated[str, Depends(get_chunks_collection)]
EmbeddingDep = Annotated[EmbeddingProvider, Depends(get_embedding_client)]
GenerationDep = Annotated[GenerationProvider, Depends(get_generation_client)]

DatabaseDep = Annotated[Database, Depends(get_database)]

ProjectDep = Annotated[Project, Depends(get_project)]


def get_answer_service(
    retrieval: RetrievalServiceDep,
    generator: GenerationDep,
    settings: SettingsDep,
) -> AnswerService:
    return AnswerService(
        retrieval=retrieval,
        generator=generator,
        prompt_builder=PromptBuilder(context_max_chars=settings.RAG_CONTEXT_MAX_CHARS),
    )


# ---------- services (the composition point) ----------
def get_indexing_service(
    chunks: ChunkRepoDep,
    assets: AssetRepoDep,
    embedder: EmbeddingDep,
    vector_store: VectorStoreDep,
    collection: ChunksCollectionDep,
    settings: SettingsDep,
) -> IndexingService:
    return IndexingService(
        chunks=chunks,
        assets=assets,
        embedder=embedder,
        vector_store=vector_store,
        collection=collection,
        page_size=settings.INDEXING_PAGE_SIZE,
    )


def keyword_search_for(
    vector_store: VectorStore, enabled: bool
) -> KeywordSearch | None:
    """The word search, if it is turned on AND this vector store can do it."""
    if enabled and isinstance(vector_store, KeywordSearch):
        return vector_store
    return None


def get_retrieval_service(
    embedder: EmbeddingDep,
    vector_store: VectorStoreDep,
    collection: ChunksCollectionDep,
    settings: SettingsDep,
) -> RetrievalService:
    return RetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        keyword_search=keyword_search_for(vector_store, settings.HYBRID_SEARCH_ENABLED),
        collection=collection,
        default_top_k=settings.RETRIEVAL_TOP_K,
        score_threshold=settings.RETRIEVAL_SCORE_THRESHOLD,
        overfetch_factor=settings.RETRIEVAL_OVERFETCH_FACTOR,
    )


IndexingServiceDep = Annotated[IndexingService, Depends(get_indexing_service)]
RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]
AnswerServiceDep = Annotated[AnswerService, Depends(get_answer_service)]


# ---------- repositories: routes and services ask for THESE, never for a db ----------
def get_project_repo(database: DatabaseDep) -> ProjectRepository:
    return database.projects()


def get_asset_repo(database: DatabaseDep) -> AssetRepository:
    return database.assets()


def get_chunk_repo(database: DatabaseDep) -> ChunkRepository:
    return database.chunks()


ProjectRepoDep = Annotated[ProjectRepository, Depends(get_project_repo)]
AssetRepoDep = Annotated[AssetRepository, Depends(get_asset_repo)]
ChunkRepoDep = Annotated[ChunkRepository, Depends(get_chunk_repo)]
