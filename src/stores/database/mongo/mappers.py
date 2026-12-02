"""
Data Mapper: domain entity  <->  Mongo document.

The ONLY place where ObjectId and str ids are converted.
"""

from bson import ObjectId
from pydantic import BaseModel

from src.domain.entities import DataChunk, Project

CHUNK_REFS = ("chunks_project_id", "chunk_asset_id")


def to_oid(value: str) -> ObjectId:
    return ObjectId(value)


def _to_doc(entity: BaseModel, refs: tuple[str, ...] = ()) -> dict:
    doc = entity.model_dump(exclude={"id"})
    if entity.id is not None:
        doc["_id"] = to_oid(entity.id)
    for field in refs:
        doc[field] = to_oid(doc[field])
    return doc


def _from_doc(doc: dict, refs: tuple[str, ...] = ()) -> dict:
    data = dict(doc)  # copy: never modify what the driver gave us
    data["id"] = str(data.pop("_id"))
    for field in refs:
        data[field] = str(data[field])
    return data


# ---------- Project ----------
def project_to_doc(project: Project) -> dict:
    return _to_doc(project)


def project_from_doc(doc: dict) -> Project:
    return Project(**_from_doc(doc))


# ---------- DataChunk ----------
def chunk_to_doc(chunk: DataChunk) -> dict:
    return _to_doc(chunk, CHUNK_REFS)


def chunk_from_doc(doc: dict) -> DataChunk:
    return DataChunk(**_from_doc(doc, CHUNK_REFS))
