"""
API endpoint tests using FastAPI TestClient.
"""

import os
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("LLM_PROVIDER", "random")

from app.api.main import app

client = TestClient(app, raise_server_exceptions=False)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_summarize_missing_body():
    response = client.post("/v1/summarize", json={})
    assert response.status_code == 422  # Pydantic validation error


def test_summarize_too_short():
    response = client.post("/v1/summarize", json={"document": "Hi"})
    assert response.status_code == 422


def test_authorize_invalid_cpt():
    response = client.post("/v1/authorize", json={
        "patient_id": "P-001",
        "procedure_code": "INVALID",
        "payer": "BlueCross",
    })
    assert response.status_code == 422


def test_authorize_invalid_icd10():
    response = client.post("/v1/authorize", json={
        "patient_id": "P-001",
        "procedure_code": "90837",
        "payer": "BlueCross",
        "diagnosis_codes": ["NOT_VALID"],
    })
    assert response.status_code == 422


def test_query_too_short():
    response = client.post("/v1/query", json={"question": "hi"})
    assert response.status_code == 422


def test_docs_available():
    response = client.get("/docs")
    assert response.status_code == 200
