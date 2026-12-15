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


def test_delete_all_documents_is_scoped_to_authenticated_tenant(monkeypatch):
    tenant_a_key = "tenant-a-" + "a" * 40
    tenant_b_key = "tenant-b-" + "b" * 40
    monkeypatch.setenv(
        "RAG_API_KEYS_JSON",
        json.dumps({"tenant-a": tenant_a_key, "tenant-b": tenant_b_key}),
    )
    headers_a = {"Authorization": f"Bearer {tenant_a_key}"}
    headers_b = {"Authorization": f"Bearer {tenant_b_key}"}
    test_client = client()

    for headers, doc_id in ((headers_a, "private-a"), (headers_b, "private-b")):
        response = test_client.post(
            "/documents",
            headers=headers,
            json={"documents": [{
                "doc_id": doc_id,
                "text": f"Tenant-specific document for {doc_id}.",
            }]},
        )
        assert response.status_code == 200

    deleted = test_client.delete("/documents", headers=headers_a)
    assert deleted.status_code == 204
    assert test_client.get("/health", headers=headers_a).json()["documents"] == 0
    assert test_client.get("/health", headers=headers_b).json()["documents"] == 1

    query_b = test_client.post(
        "/query",
        headers=headers_b,
        json={"question": "Which tenant-specific document is indexed?", "top_k": 3},
    )
    assert query_b.status_code == 200
    assert query_b.json()["sources"][0]["doc_id"] == "private-b"
