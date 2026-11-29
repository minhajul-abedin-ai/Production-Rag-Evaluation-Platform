"""Regression coverage for TestClient transport construction in a fresh process."""

import subprocess
import sys


def test_testclient_construction_has_no_starlette_httpx_deprecation():
    """An import-only check cannot detect warnings raised when constructing a client."""
    script = """
import json
import os
import warnings

# Keep the subprocess independent of developer/CI secret-file and storage settings.
os.environ.pop("RAG_API_KEYS_FILE", None)
os.environ.pop("RAG_STORAGE_PATH", None)
os.environ["RAG_API_KEYS_JSON"] = json.dumps({"test": "test-" + "x" * 40})

from fastapi.testclient import TestClient
from rag_eval.api import app
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    with TestClient(app) as client:
        response = client.get(
            "/health",
            headers={"Authorization": "Bearer test-" + "x" * 40},
        )
assert response.status_code == 200, response.text
# HTTPX historically emitted a plain DeprecationWarning for the
# deprecated app= shortcut; checking Starlette's warning name alone misses it.
transport_warnings = [
    str(w.message) for w in caught
    if w.category.__name__ == "StarletteDeprecationWarning"
    or (
        issubclass(w.category, DeprecationWarning)
        and "deprecated" in str(w.message).lower()
        and "app" in str(w.message).lower()
        and (
            "transport" in str(w.message).lower()
            or "shortcut" in str(w.message).lower()
        )
    )
]
assert not transport_warnings, transport_warnings
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,  # Fail promptly if TestClient startup or shutdown deadlocks.
    )
    assert result.returncode == 0, result.stdout + result.stderr
