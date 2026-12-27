# mini-rag

A Retrieval-Augmented Generation (RAG) API built with FastAPI. Upload documents, index them, and ask questions in English or Arabic. Answers are grounded in your documents and cite their sources.

The project is also a study in software architecture: the database, the vector store and the LLM providers all sit behind interfaces, so the business logic does not depend on any of them. MongoDB and PostgreSQL are interchangeable through one setting, and so are Qdrant and pgvector. The same contract tests run against each pair.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Design patterns](#design-patterns)
- [Design decisions](#design-decisions)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [API](#api)
- [Testing](#testing)
- [Database migrations](#database-migrations)
- [Extending the project](#extending-the-project)
- [Status and limitations](#status-and-limitations)

## Features

- **Ingestion:** `.txt` and `.pdf` uploads, with duplicate files detected by content hash
- **Indexing:** runs in the background, reports its progress, and isolates failures per file
- **Retrieval:** hybrid search per project: chunks close in meaning and chunks sharing the question's exact words, merged with Reciprocal Rank Fusion. It can be limited to specific files, and repeated text is removed
- **Answers:** grounded in the retrieved text, with citations checked against the real sources and an explicit "not found" result
- **Streaming:** answers over Server-Sent Events (SSE)
- **Interchangeable database:** MongoDB or PostgreSQL, chosen by `DATABASE_BACKEND`
- **Interchangeable vector store:** Qdrant or pgvector, chosen by `VECTOR_DB_BACKEND`

| Concern | Technology |
| --- | --- |
| API | FastAPI, Uvicorn, Pydantic |
| Database | MongoDB (PyMongo async) or PostgreSQL 18 (SQLAlchemy 2 async, asyncpg, Alembic) |
| Vector store | Qdrant, or PostgreSQL with pgvector and full-text search |
| Embeddings | Ollama, `bge-m3` by default |
| Generation | Groq, `openai/gpt-oss-120b` by default |
| Document loading | LangChain loaders and text splitters, PyMuPDF |

## How it works

```mermaid
flowchart LR
    A[Upload] --> B[Process<br/>split into chunks]
    B --> C[Index<br/>embed and store vectors]
    C --> D[Search or answer]
    A -.-> F[(Files on disk)]
    A -.-> DB[(Database)]
    B -.-> DB
    C -.-> V[(Vector store)]
    D -.-> V
```

| Step | What happens |
| --- | --- |
| **Upload** | The file is saved to disk and recorded as an *asset*. The same content uploaded again to a project returns the existing asset. |
| **Process** | The file is split into overlapping *chunks*, which are stored in the database. The asset becomes `pending`. |
| **Index** | Chunks are read page by page, embedded, and written to the vector store. The asset becomes `indexed` or `failed`. |
| **Answer** | The question is embedded, and two searches run at the same time: by meaning (nearest vectors) and by exact words (full-text). Their rankings are merged, and the LLM answers from the best chunks only. |

The database is the source of truth. The vector store is derived data and can be rebuilt from the chunks at any time.

## Architecture

The code follows **Ports and Adapters** (Hexagonal Architecture). The core defines the interfaces it needs (*ports*), and each technology implements them (*adapters*). Dependencies point towards the interfaces.

```mermaid
flowchart TB
    R["Routes<br/>HTTP in and out"] --> S["Services<br/>indexing, retrieval, answers"]
    R --> P
    S --> P

    subgraph P["Ports (interfaces)"]
        direction LR
        P1["Project, Asset and<br/>Chunk repositories"]
        P2["VectorStore<br/>KeywordSearch (optional)"]
        P3["EmbeddingProvider<br/>GenerationProvider"]
    end

    M["MongoDB adapter"] -. implements .-> P1
    G["PostgreSQL adapter"] -. implements .-> P1
    Q["Qdrant adapter"] -. implements .-> P2
    V["pgvector adapter"] -. implements .-> P2
    O["Ollama and Groq adapters"] -. implements .-> P3
```

Three rules keep the layers separate:

1. **The domain imports no database driver.** Nothing in `src/domain/` knows about PyMongo or SQLAlchemy.
2. **Ids are opaque strings outside the adapters.** `ObjectId` and `UUID` are converted only in each adapter's `mappers.py`.
3. **Driver errors are translated by the adapters.** A duplicate key in MongoDB and a broken constraint in PostgreSQL both become the same `DuplicateError`.

`KeywordSearch` is a separate, optional port. pgvector implements it beside `VectorStore`, and Qdrant does not, so with Qdrant the app searches by meaning only.

### Hybrid search

```mermaid
flowchart LR
    Q[Question] --> M["Search by meaning<br/>VectorStore.search"]
    Q --> W["Search by words<br/>KeywordSearch.keyword_search"]
    M --> F["Merge by rank<br/>Reciprocal Rank Fusion"]
    W --> F
    F --> D[Remove duplicate text<br/>keep top_k]
```

Meaning search finds chunks that say the same thing in other words, or in another language. Word search finds exact terms that embeddings blur, such as names, codes and acronyms (`INV-2024-0042`, `RMSE`).

The two scores have different scales, so they are not added together. Each chunk gets `1 / (60 + rank)` points from each list it appears in, and the totals decide the order. A chunk ranked high by both searches wins.

### Project structure

```text
mini-rag/
├── src/
│   ├── main.py                 # App and lifespan: opens and closes every resource
│   ├── dependencies.py         # Composition root: connects interfaces to implementations
│   ├── domain/                 # Entities, errors and repository interfaces
│   ├── services/               # Indexing, retrieval, prompt building, answers
│   ├── routes/                 # HTTP endpoints and request/response schemas
│   ├── controllers/            # File validation, storage paths, text splitting
│   ├── stores/
│   │   ├── database/           # Database interface and factory
│   │   │   ├── mongo/          # MongoDB adapter
│   │   │   └── postgres/       # PostgreSQL adapter, tables and Alembic migrations
│   │   ├── vectordb/           # VectorStore interface, factory and providers
│   │   └── llm/                # Embedding and generation interfaces, factory and providers
│   ├── helpers/                # Settings and HTTP error handlers
│   └── models/enums/           # Response signals and status values
├── tests/
│   ├── unit/                   # Pure logic, no external services
│   └── contract/               # The same tests for every adapter
├── scripts/                    # Diagnostics and data copy
├── mini-rag-docker/            # MongoDB, Qdrant and PostgreSQL
└── alembic.ini
```

## Design patterns

### Structure

| Pattern | Where | Why |
| --- | --- | --- |
| **Ports and Adapters** | [domain/](src/domain/), [stores/](src/stores/) | Technologies can be replaced without touching the business logic |
| **Repository** | [repositories.py](src/domain/repositories.py) | The app asks for what it needs ("claim this asset"), not how to query it |
| **Data Mapper** | [mongo/mappers.py](src/stores/database/mongo/mappers.py), [postgres/mappers.py](src/stores/database/postgres/mappers.py) | Entities stay independent of documents and rows |
| **Abstract Factory** | [DatabaseInterface.py](src/stores/database/DatabaseInterface.py) | One `Database` provides a matching family of repositories |
| **Factory** | [DatabaseProviderFactory.py](src/stores/database/DatabaseProviderFactory.py) and its vector store and LLM equivalents | A setting selects the implementation, and database and vector store drivers are imported only when chosen |
| **Dependency Injection** | [dependencies.py](src/dependencies.py) | Services receive interfaces, so tests can pass fakes |
| **Service layer** | [services/](src/services/) | Indexing, retrieval and answering logic knows nothing about HTTP |
| **Interface Segregation** | [KeywordSearchInterface.py](src/stores/vectordb/KeywordSearchInterface.py) | Only stores that can search by words implement `KeywordSearch`; Qdrant is not forced to |
| **Capability check** | `keyword_search_for` in [dependencies.py](src/dependencies.py) | Hybrid search is used when the store implements `KeywordSearch`, not when a backend name matches |

### Reliability

| Pattern | Where | Why |
| --- | --- | --- |
| **Exception translation** | [constraints.py](src/stores/database/postgres/constraints.py), [helpers/errors.py](src/helpers/errors.py) | Driver errors become domain errors, then HTTP statuses |
| **Decorator** | `SafeSessions` in [postgres/session.py](src/stores/database/postgres/session.py), `@translate_connection_errors` in [mongo/errors.py](src/stores/database/mongo/errors.py) | Losing the database at runtime becomes `DatabaseUnavailableError` in every repository method, without a `try` in each one |
| **Atomic compare-and-set** | `try_claim_indexing` | Checking and claiming are one operation, so only one worker can index an asset |
| **Uniqueness enforced by the database** | [mongo/schema.py](src/stores/database/mongo/schema.py), [postgres/tables.py](src/stores/database/postgres/tables.py) | Concurrent uploads cannot create duplicates, even when both requests see "not found" |
| **Idempotent writes** | `upsert`, `get_or_create` | Repeating an operation does not create duplicates |
| **Keyset pagination** | `iter_asset_chunks` | Memory use stays flat for large documents |
| **Multi-row inserts** | `insert_many` and pgvector `upsert` | Rows travel in one statement. Sending them separately lost rows silently on Windows with `uvicorn --reload` |
| **Advisory lock** | `ensure_collection` (pgvector) | Workers starting together cannot collide while creating a collection |
| **Additive schema upgrade** | `ensure_collection` (pgvector) | Tables made by an older version get the `search_vector` column and its GIN index with `ADD COLUMN IF NOT EXISTS`. Rows without a word index are reported at startup |
| **Short transactions** | PostgreSQL repositories | Each write is all-or-nothing, and no connection is held while embeddings are computed |
| **Fail fast** | [main.py](src/main.py) | A missing service or an outdated PostgreSQL schema stops startup with a clear message |

### RAG

| Technique | Why |
| --- | --- |
| **One collection per embedding model** | Vectors from different models are never mixed |
| **Project id required on every vector operation** | One project cannot retrieve another project's data |
| **Over-fetch, then remove duplicates** | Repeated text does not use up the places in the result |
| **Hybrid retrieval with Reciprocal Rank Fusion** | Exact terms are found as well as meaning, and the merge needs no score calibration |
| **Same normalisation for text and question** | Arabic letter forms, diacritics and Arabic-Indic digits match on both sides, for embeddings and for full-text search |
| **Common words removed from the question** | Words like "what" and "the" would otherwise match almost every chunk. The stored index keeps them, so the list can change without re-indexing |
| **Citation verification** | Only citations that match a retrieved source are returned as citations |
| **Explicit no-answer path** | The model can say the documents do not contain the answer |
| **Document text treated as data** | The prompt delimits sources and tells the model to ignore instructions inside them, which reduces the risk of prompt injection |

### How the design evolved

The project began with MongoDB-specific model classes used directly by the routes and services. It moved to the current design with the **Strangler Fig** approach: the new layer was built beside the old one, callers were moved one at a time, and the old code was deleted once nothing used it. PostgreSQL was then added without changes to the routes, the services or the domain.

## Design decisions

Each choice had reasonable alternatives. This table records what was chosen, what was not, and the cost accepted.

| Decision | Alternatives | Why this choice | Trade-off |
| --- | --- | --- | --- |
| **Repositories behind interfaces** | Use an ORM or ODM directly in the services | The services work with a document database and a relational one | More code: interfaces, mappers and one implementation per database |
| **Separate entities and table classes** | One class for both, as in SQLModel | Schema details stay inside the adapter | Every field is mapped by hand |
| **Contract tests on real databases** | Mocks or in-memory substitutes | Race conditions, constraints and time zones behave as they do in production | Slower, and Docker must be running |
| **Migrations run as a separate command** | Create or migrate tables at startup | Schema changes are reviewed, and several app instances cannot migrate at once | One more deployment step |
| **Claim stored on the asset** | A distributed lock, such as Redis | No extra service, and an abandoned claim expires | A crashed run blocks its asset for up to 30 minutes |
| **In-process background tasks** | A task queue, such as Celery | Simple to run and enough for one instance | Work is not resumed automatically after a restart |
| **Vector store separate from the database** | Keep vectors beside the chunks | Either side can be replaced, and the index can be rebuilt | The two can drift apart, so `index/info` reports `in_sync` |
| **Two vector stores** | Support only one | pgvector needs no extra service to run and back up. Qdrant is a dedicated engine that can be scaled separately | Two adapters to maintain |
| **HNSW index in pgvector** | Exact search only | Search stays fast as a project grows | Results are approximate when the index is used, and writes are slower |
| **SSE for streaming** | WebSockets | Answers flow one way, over plain HTTP | The client cannot send messages on the same connection |
| **Hybrid search** | Meaning search only | Names, codes and acronyms are found even when embeddings blur them | Not better for every question: a word that appears in many chunks can push a better chunk out. Changes should be judged on an evaluation set |
| **Merge by rank (RRF)** | Add or weight the two scores | Cosine similarity and full-text rank have different scales; ranks need no tuning | The `score` in results is the RRF total, not a similarity |
| **`KeywordSearch` as a separate port** | Add `keyword_search` to `VectorStore` | Qdrant has no ranked full-text search, and would have to fake one | Qdrant searches by meaning only |
| **Merge in the service, in Python** | One SQL query that searches and merges | Works with any store and is unit-tested without a database | Two queries instead of one, run at the same time |
| **`simple` text search configuration** | PostgreSQL's `english` or `arabic` stemmers | Chunks mix Arabic and English, and exact terms are the point of word search | No stemming: "payment" does not match "pay", and "الكتاب" does not match "كتاب". Meaning search covers those |
| **Common words removed in Python, from the question only** | Stop words in the stored index | The list can change without re-indexing | A small hand-written list for English and Arabic |

## Getting started

### Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- Docker with Docker Compose
- [Ollama](https://ollama.com/), running locally
- A [Groq](https://console.groq.com/) API key

### 1. Install the dependencies

```bash
uv sync
ollama pull bge-m3
```

### 2. Start the services

Create `mini-rag-docker/.env`:

```dotenv
MONGO_INITDB_ROOT_USERNAME=admin
MONGO_INITDB_ROOT_PASSWORD=change-me
QDRANT_API_KEY=change-me
POSTGRES_USER=minirag
POSTGRES_PASSWORD=change-me
POSTGRES_DB=minirag
```

```bash
cd mini-rag-docker
docker compose up -d
cd ..
```

| Service | Host port |
| --- | --- |
| MongoDB | 27007 |
| PostgreSQL | 5433 |
| Qdrant | 6333 (REST and dashboard), 6334 (gRPC) |

### 3. Configure the app

Copy the example settings:

```bash
cp .env.example .env
```

Then edit `.env`: use the credentials from step 2 and add your Groq API key.

### 4. Prepare PostgreSQL

This creates the tables and enables pgvector. Skip it only if you use MongoDB with Qdrant.

```bash
uv run python -m alembic upgrade head
```

### 5. Run the API

```bash
uv run uvicorn src.main:app --reload
```

Interactive documentation is at <http://127.0.0.1:8000/docs>.

### 6. Try it

```bash
BASE=http://127.0.0.1:8000/api/v1

curl -X POST "$BASE/data/upload/demo1" -F "file=@notes.pdf;type=application/pdf"
curl -X POST "$BASE/data/process/demo1" -H "Content-Type: application/json" \
     -d '{"chunk_size": 800, "overlap_size": 100}'
curl -X POST "$BASE/nlp/index/push/demo1"
curl "$BASE/nlp/index/info/demo1"        # repeat until "in_sync" is true
curl -X POST "$BASE/nlp/answer/demo1" -H "Content-Type: application/json" \
     -d '{"query": "What is this document about?"}'
```

## Configuration

Settings are read from `.env` by [src/helpers/config.py](src/helpers/config.py), which lists every option and its default.

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME`, `APP_VERSION` | required | Returned by the welcome endpoint |
| `FILE_ALLOWED_TYPES` | required | Accepted MIME types, as a JSON list |
| `FILE_MAX_SIZE` | required | Maximum upload size in MB |
| `FILE_DEFAULT_CHUNK_SIZE` | required | Bytes read at a time while saving an upload |
| `DATABASE_BACKEND` | `MONGO` | `MONGO` or `POSTGRES` |
| `MONGO_URL`, `MONGODB_DATABASE` | required | MongoDB connection. Must be set even when PostgreSQL is used |
| `POSTGRES_URL` | none | Required when `DATABASE_BACKEND=POSTGRES` or `VECTOR_DB_BACKEND=PGVECTOR` |
| `VECTOR_DB_BACKEND` | `QDRANT` | `QDRANT` or `PGVECTOR` |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant address |
| `QDRANT_API_KEY` | none | Must match the key in `mini-rag-docker/.env` |
| `GROQ_API_KEY` | required | Groq API key |
| `GENERATION_MODEL_ID` | `openai/gpt-oss-120b` | Model that writes the answers |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama address |
| `EMBEDDING_MODEL_ID`, `EMBEDDING_MODEL_SIZE` | `bge-m3`, `1024` | Changing the model creates a new collection, so projects must be indexed again |
| `RETRIEVAL_TOP_K` | `5` | Chunks returned when a request does not set `top_k` |
| `RETRIEVAL_SCORE_THRESHOLD` | none | Minimum similarity score. Applied to the meaning search, before the merge |
| `RETRIEVAL_OVERFETCH_FACTOR` | `3` | Each search fetches `top_k` × this many candidates, before duplicates are removed |
| `HYBRID_SEARCH_ENABLED` | `true` | Also search by exact words, when the vector store supports it (pgvector). The startup log shows `Search mode: hybrid` or `meaning only` |
| `RAG_CONTEXT_MAX_CHARS` | `6000` | Maximum characters of source text sent to the LLM |

Switching `DATABASE_BACKEND` does not move data. To copy a project from MongoDB to PostgreSQL, run this command and then index the project again:

```bash
uv run python -m scripts.copy_mongo_to_postgres <project_id>
```

Switching `VECTOR_DB_BACKEND` does not move vectors either. Index each project again with `{"force": true}`, then check that `index/info` reports `in_sync`. When both stores hold the same project, this command compares their results:

```bash
uv run python -m scripts.compare_vectordb <project_id>
```

pgvector tables created before hybrid search get the word index column at startup, but their existing rows stay empty, and the log warns about them. Index the project again with `{"force": true}` to fill them. To compare meaning-only and hybrid results on the same questions:

```bash
uv run python -X utf8 -m scripts.compare_hybrid <project_id> ["question" ...]
```

## API

All endpoints are under `/api/v1`. A `project_id` contains only letters and digits.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Application name and version |
| `POST` | `/data/upload/{project_id}` | Upload a file; creates the project if needed |
| `POST` | `/data/process/{project_id}` | Split files into chunks |
| `POST` | `/nlp/index/push/{project_id}` | Start indexing in the background (`202`) |
| `GET` | `/nlp/index/info/{project_id}` | Indexing progress and failed files |
| `POST` | `/nlp/index/search/{project_id}` | Search: hybrid with pgvector, meaning only with Qdrant |
| `POST` | `/nlp/answer/{project_id}` | Answer with citations |
| `POST` | `/nlp/answer/stream/{project_id}` | The same answer as an SSE stream |

### Request bodies

**Process** (all fields optional)

| Field | Default | Description |
| --- | --- | --- |
| `file_id` | all files | The `file_id` returned by the upload |
| `chunk_size` | `100` | Maximum characters per chunk |
| `overlap_size` | `10` | Characters shared by neighbouring chunks |
| `do_reset` | `0` | `1` deletes the project's existing chunks first |

**Index push** (optional): `{"force": true}` also re-indexes files that are already up to date.

**Search and answer**

| Field | Default | Description |
| --- | --- | --- |
| `query` | required | The question, up to 2,000 characters |
| `top_k` | `RETRIEVAL_TOP_K` | Number of chunks, from 1 to 20 |
| `file_ids` | all files | Limit the search to these files |

### Example answer

```json
{
  "signal": "answer_success",
  "project_id": "demo1",
  "language": "en",
  "answerable": true,
  "answer": "The KV cache stores past keys and values [1].",
  "citations": [
    {
      "number": 1,
      "chunk_id": "019a0b1c-0000-7000-8000-000000000000",
      "score": 0.0325,
      "text": "...",
      "asset_name": "aB3dE5fG7hJ9_notes.pdf",
      "chunk_order": 12,
      "page": 3
    }
  ]
}
```

When the documents do not contain the answer, `answerable` is `false` and the signal is `answer_not_found`.

The meaning of `score` depends on the search mode. With hybrid search it is the RRF total, at most about `0.033` (first in both searches). With meaning only it is the cosine similarity, from `0` to `1`. Compare scores only within one response.

### Stream events

| Event | Content |
| --- | --- |
| `sources` | The detected language and the numbered sources, sent first |
| `token` | The next piece of the answer |
| `done` | The final signal and the numbers of the cited sources |
| `error` | Sent if generation fails after the stream has started |

### Errors

Application errors carry a `signal` from [ResponseEnums.py](src/models/enums/ResponseEnums.py). For `project_not_found` and `asset_not_found` it is inside `detail`.

| Status | Signals |
| --- | --- |
| `400` | `file_type_not_supported`, `file_size_exceeded`, `file_upload_failed`, `file_processing_failed` |
| `404` | `project_not_found`, `asset_not_found`, `no_files_to_process`, `no_file_found_with_this_id` |
| `409` | `duplicate_resource`, with the broken `rule` |
| `422` | Request validation errors, in FastAPI's standard format |
| `500` | `vectordb_error` |
| `502` | `llm_error` |
| `503` | `database_unavailable`, `vectordb_unavailable`, `llm_unavailable`, with a `Retry-After` header |

## Testing

```bash
uv run python -m pytest                  # everything
uv run python -m pytest tests/unit       # fast, no services needed
uv run python -m pytest tests/contract   # against real services
```

| Suite | What it proves |
| --- | --- |
| **Unit** | Services and text handling are correct, using fakes |
| **Contract** | Every adapter keeps the promises of its interface |

Contract tests are written against the interfaces and run once per backend, so a test appears as both `[mongo]` and `[postgres]`, or `[qdrant]` and `[pgvector]`. They cover race conditions, duplicate handling, pagination and isolation between projects. The `KeywordSearch` contract runs only for the stores listed in `KEYWORD_BACKENDS` in [test_keyword_search.py](tests/contract/vectorstore/test_keyword_search.py), currently pgvector.

They never use the app's own data. MongoDB and Qdrant tests create temporary databases and collections, and PostgreSQL tests use a separate database, `minirag_contract`, which is **deleted and recreated on every run**. Tests for a service that is not running are skipped.

## Database migrations

The PostgreSQL schema is versioned with [Alembic](https://alembic.sqlalchemy.org/). At startup the app only checks that the schema is up to date; it never changes it.

```bash
# after editing src/stores/database/postgres/tables.py
uv run python -m alembic revision --autogenerate -m "add project description"

# review the generated file, then apply it
uv run python -m alembic upgrade head

# confirm that the tables and the code match
uv run python -m alembic check
```

Autogenerate cannot detect everything. It sees a renamed column as a drop and an add, which would lose data, and it does not see extensions. Write those migrations by hand.

## Extending the project

**Add a database**

1. Implement `Database` and the three repositories in a new folder under `src/stores/database/`.
2. Add a value to `DatabaseBackend` and a case to `DatabaseProviderFactory`.
3. Add the backend to `BACKENDS` in [tests/contract/conftest.py](tests/contract/conftest.py).

The adapter is ready when the contract tests pass.

**Add a vector store:** implement `VectorStore`, then extend `VectorDBProvider`, `VectorDBProviderFactory` and `VECTOR_BACKENDS` in [tests/contract/vectorstore/conftest.py](tests/contract/vectorstore/conftest.py) in the same way. If it can rank chunks by exact words, also implement `KeywordSearch` and add it to `KEYWORD_BACKENDS`; hybrid search then turns on without other changes.

**Add an LLM provider:** implement `EmbeddingProvider`, `GenerationProvider` or both, then extend `LLMProvider` and `LLMProviderFactory`. There are no contract tests for LLM providers yet.

## Status and limitations

| Area | Status |
| --- | --- |
| MongoDB and PostgreSQL adapters | Complete, covered by the same contract tests |
| Qdrant and pgvector adapters | Complete, covered by the same contract tests |
| Hybrid search | pgvector only. Qdrant searches by meaning only |

Known limitations:

- There is no authentication. Do not expose the API publicly as it is.
- There is no evaluation set yet, so hybrid search was checked on example questions, not measured. On one of them ("Lasso") it ranked a weaker chunk higher.
- Word search does no stemming, and its list of common words is small and hand-written.
- Indexing runs inside the API process. If the process stops during a run, the asset stays `indexing` and can be claimed again after 30 minutes.

## License

Licensed under the [Apache License 2.0](LICENSE).
