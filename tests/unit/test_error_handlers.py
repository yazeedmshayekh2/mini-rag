"""Our errors must reach the user with the right HTTP status."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.errors import DatabaseUnavailableError
from src.helpers.errors import register_exception_hanlders
from src.stores.llm.LLMExceptions import ProviderResponseError, ProviderUnavailableError
from src.stores.vectordb.VectorDBExceptions import (
    VectorStoreConnectionError,
    VectorStoreError,
)


def response_for(error: Exception):
    """Build a tiny app whose only page raises this error, then visit it."""
    app = FastAPI()
    register_exception_hanlders(app)

    @app.get("/")
    async def broken_page():
        raise error

    return TestClient(app, raise_server_exceptions=False).get("/")


@pytest.mark.parametrize(
    "error, status, signal",
    [
        (VectorStoreConnectionError("down"), 503, "vectordb_unavailable"),
        (VectorStoreError("broken"), 500, "vectordb_error"),
        (ProviderUnavailableError("busy"), 503, "llm_unavailable"),
        (ProviderResponseError("bad key"), 502, "llm_error"),
        (DatabaseUnavailableError("down"), 503, "database_unavailable"),
    ],
)
def test_error_becomes_the_right_response(error, status, signal):
    response = response_for(error)

    assert response.status_code == status
    assert response.json() == {"signal": signal}


def test_llm_wait_time_is_passed_on():
    response = response_for(ProviderUnavailableError("busy", retry_after=41.2))

    assert response.headers["Retry-After"] == "42"


@pytest.mark.parametrize(
    "error, status, signal",
    [
        (VectorStoreConnectionError("down"), 503, "vectordb_unavailable"),
        (VectorStoreError("broken"), 500, "vectordb_error"),
        (ProviderUnavailableError("busy"), 503, "llm_unavailable"),
        (ProviderResponseError("bad key"), 502, "llm_error"),
        (DatabaseUnavailableError("down"), 503, "database_unavailable"),
    ],
)
def test_error_becomes_the_right_response(error, status, signal):
    response = response_for(error)

    assert response.status_code == status
    assert response.json() == {"signal": signal}
