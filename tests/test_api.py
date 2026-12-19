"""API contract tests: authenticated, tenant-isolated requests."""
import json

import pytest
from fastapi.testclient import TestClient

from rag_eval.api import TenantStore, app

DEMO_KEY = "demo-" + "x" * 40
HEADERS = {"Authorization": f"Bearer {DEMO_KEY}"}


@pytest.fixture(autouse=True)
def reset_api(monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS_JSON", json.dumps({"demo": DEMO_KEY}))
    app.state.store = TenantStore()


def client() -> TestClient:
    return TestClient(app)


def test_health():
    response = client().get("/health", headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "documents": 0, "chunks": 0}


def test_query_requires_documents():
    response = client().post(
        "/query", headers=HEADERS,
        json={"question": "What is RAG?", "top_k": 3},
    )
    assert response.status_code == 409


def test_document_ingest_and_query():
    test_client = client()
    ingest = test_client.post(
        "/documents",
        headers=HEADERS,
        json={"documents": [{"doc_id": "rag",
            "text": "RAG combines retrieval with generation.",
            "metadata": {"topic": "rag"}}]},
    )
    assert ingest.status_code == 200
    query = test_client.post(
        "/query", headers=HEADERS,
        json={"question": "What does RAG combine?", "top_k": 3},
    )
    assert query.status_code == 200
    assert query.json()["sources"][0]["doc_id"] == "rag"


def test_stopwords_only_document_returns_422_not_500():
    test_client = client()
    response = test_client.post("/documents", headers=HEADERS, json={
        "documents": [{"doc_id": "words", "text": "the and or"}]
    })
    assert response.status_code == 422
    assert test_client.get("/health", headers=HEADERS).json()["documents"] == 0


def test_health_rejects_missing_bearer_token():
    response = client().get("/health")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_health_rejects_unknown_bearer_token():
    response = client().get(
        "/health",
        headers={"Authorization": "Bearer " + "unknown-" + "x" * 40},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_documents_are_isolated_between_authenticated_tenants(monkeypatch):
    tenant_a_key = "tenant-a-" + "a" * 40
    tenant_b_key = "tenant-b-" + "b" * 40
    monkeypatch.setenv(
        "RAG_API_KEYS_JSON",
        json.dumps({"tenant-a": tenant_a_key, "tenant-b": tenant_b_key}),
    )
    test_client = client()

    ingest = test_client.post(
        "/documents",
        headers={"Authorization": f"Bearer {tenant_a_key}"},
        json={"documents": [{"doc_id": "private",
            "text": "Tenant A private retrieval document."}]},
    )
    assert ingest.status_code == 200

    tenant_a_health = test_client.get(
        "/health", headers={"Authorization": f"Bearer {tenant_a_key}"}
    )
    tenant_b_health = test_client.get(
        "/health", headers={"Authorization": f"Bearer {tenant_b_key}"}
    )

    assert tenant_a_health.status_code == 200
    assert tenant_a_health.json()["documents"] == 1
    assert tenant_b_health.status_code == 200
    assert tenant_b_health.json()["documents"] == 0

def test_query_does_not_expose_another_tenants_documents(monkeypatch):
    tenant_a_key = "tenant-a-" + "a" * 40
    tenant_b_key = "tenant-b-" + "b" * 40
    monkeypatch.setenv(
        "RAG_API_KEYS_JSON",
        json.dumps({"tenant-a": tenant_a_key, "tenant-b": tenant_b_key}),
    )
    test_client = client()

    ingest = test_client.post(
        "/documents",
        headers={"Authorization": f"Bearer {tenant_a_key}"},
        json={"documents": [{
            "doc_id": "tenant-a-private",
            "text": "Asterion spacecraft uses a private thermal shielding design.",
        }]},
    )
    assert ingest.status_code == 200

    tenant_a_query = test_client.post(
        "/query",
        headers={"Authorization": f"Bearer {tenant_a_key}"},
        json={"question": "What does Asterion spacecraft use?", "top_k": 3},
    )
    assert tenant_a_query.status_code == 200
    assert any(
        source["doc_id"] == "tenant-a-private"
        for source in tenant_a_query.json()["sources"]
    )

    tenant_b_query = test_client.post(
        "/query",
        headers={"Authorization": f"Bearer {tenant_b_key}"},
        json={"question": "What does Asterion spacecraft use?", "top_k": 3},
    )
    assert tenant_b_query.status_code == 409
    assert "tenant-a-private" not in tenant_b_query.text
    assert "Asterion spacecraft uses a private thermal shielding design." not in tenant_b_query.text

