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


def test_health_requires_valid_bearer_token():
    test_client = client()

    missing = test_client.get("/health")
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"

    invalid = test_client.get(
        "/health", headers={"Authorization": "Bearer invalid-token"}
    )
    assert invalid.status_code == 401
    assert invalid.headers["www-authenticate"] == "Bearer"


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



def test_testclient_import_has_no_starlette_http_deprecation():
    """Catch the dependency warning in a fresh interpreter, not a cached import."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-W", "always", "-c", "from fastapi.testclient import TestClient"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "StarletteDeprecationWarning" not in result.stderr

def test_tenant_documents_are_isolated():
    """A second tenant must not see, query, or delete the first tenant's documents."""
    tenant_a_key = "tenant-a-" + "a" * 40
    tenant_b_key = "tenant-b-" + "b" * 40
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setenv(
            "RAG_API_KEYS_JSON",
            json.dumps({"tenant-a": tenant_a_key, "tenant-b": tenant_b_key}),
        )
        app.state.store = TenantStore()
        tenant_a = TestClient(app)
        tenant_b = TestClient(app)
        headers_a = {"Authorization": f"Bearer {tenant_a_key}"}
        headers_b = {"Authorization": f"Bearer {tenant_b_key}"}

        ingest = tenant_a.post(
            "/documents",
            headers=headers_a,
            json={"documents": [{
                "doc_id": "private-a",
                "text": "Tenant A confidential retrieval material.",
            }]},
        )
        assert ingest.status_code == 200

        assert tenant_a.get("/health", headers=headers_a).json()["documents"] == 1
        assert tenant_b.get("/health", headers=headers_b).json()["documents"] == 0
        assert tenant_b.post(
            "/query", headers=headers_b,
            json={"question": "confidential retrieval material", "top_k": 3},
        ).status_code == 409
        assert tenant_b.delete(
            "/documents/private-a", headers=headers_b,
        ).status_code == 404
        assert tenant_a.get("/health", headers=headers_a).json()["documents"] == 1
    finally:
        monkeypatch.undo()
