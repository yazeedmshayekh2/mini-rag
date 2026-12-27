from src.stores.vectordb.VectorDBEnums import VectorDBProvider

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from functools import lru_cache

from src.stores.llm.LLMEnums import LLMProvider
from src.stores.database.DatabaseEnums import DatabaseBackend

QUESTION_MAX_CHARS = (
    2_000  # module constant: shared by request schemas and the check below
)


class Settings(BaseSettings):

    APP_NAME: str
    APP_VERSION: str

    FILE_ALLOWED_TYPES: list
    FILE_MAX_SIZE: int

    FILE_DEFAULT_CHUNK_SIZE: int

    DATABASE_BACKEND: DatabaseBackend = DatabaseBackend.MONGO

    MONGO_URL: str
    MONGODB_DATABASE: str

    POSTGRES_URL: str | None = None  # required only when DATABASE_BACKEND=POSTGRES

    HYBRID_SEARCH_ENABLED: bool = True  # also search by words, when the store can

    GENERATION_BACKEND: LLMProvider = LLMProvider.GROQ
    EMBEDDING_BACKEND: LLMProvider = LLMProvider.OLLAMA

    # Groq: generation
    GROQ_API_KEY: SecretStr
    GENERATION_MODEL_ID: str = "openai/gpt-oss-120b"
    INPUT_DEFAULT_MAX_CHARS: int = 10_000
    GENERATION_DEFAULT_MAX_TOKENS: int = 4096
    GENERATION_DEFAULT_TEMPERATURE: float = 0.1
    GENERATION_REASONING_EFFORT: str | None = "low"

    # Ollama: embeddings
    OLLAMA_HOST: str = "http://localhost:11434"
    EMBEDDING_MODEL_ID: str = "bge-m3"
    EMBEDDING_MODEL_SIZE: int = 1024
    EMBEDDING_MAX_CHARS: int = 8_000
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_NUM_CTX: int = 8192

    # Vector store
    VECTOR_DB_BACKEND: VectorDBProvider = VectorDBProvider.QDRANT
    VECTOR_DB_COLLECTION_PREFIX: str = "chunks"

    # Qdrant
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_TIMEOUT: int = 30
    QDRANT_UPSERT_BATCH_SIZE: int = 256

    # Indexing
    INDEXING_PAGE_SIZE: int = 64

    # Retrieval
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_SCORE_THRESHOLD: float | None = (
        None  # set from an eval set, not by guessing
    )
    RETRIEVAL_OVERFETCH_FACTOR: int = 3  # fetch k×N candidates, dedupe, keep k

    # RAG
    RAG_CONTEXT_MAX_CHARS: int = 6_000

    @model_validator(mode="after")
    def _check_prompt_budget(self) -> "Settings":
        # the provider silently truncates each message at INPUT_DEFAULT_MAX_CHARS;
        # make sure context + question can never reach that limit
        needed = (
            self.RAG_CONTEXT_MAX_CHARS + QUESTION_MAX_CHARS + 1_000
        )  # +1000: framing overhead
        if needed > self.INPUT_DEFAULT_MAX_CHARS:
            raise ValueError(
                f"RAG_CONTEXT_MAX_CHARS={self.RAG_CONTEXT_MAX_CHARS} is too large: "
                f"needs {needed} chars, but INPUT_DEFAULT_MAX_CHARS={self.INPUT_DEFAULT_MAX_CHARS}"
            )
        return self

    model_config = SettingsConfigDict(env_file=".env")


@lru_cache
def get_settings() -> Settings:
    return Settings()
