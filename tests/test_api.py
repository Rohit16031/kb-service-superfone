"""
Tests for the KB Service API.
Run with:  pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "total_chunks" in data


# ---------------------------------------------------------------------------
# Ingest - Raw Text
# ---------------------------------------------------------------------------

def test_ingest_text():
    resp = client.post(
        "/api/v1/ingest/text",
        json={
            "text": "Superfone is a business phone system. It supports IVR and call recording.",
            "source": "test_doc",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["chunks_added"] >= 1
    assert data["source"] == "test_doc"


def test_ingest_empty_text():
    resp = client.post(
        "/api/v1/ingest/text",
        json={"text": "", "source": "empty_doc"},
    )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Ingest - File Upload
# ---------------------------------------------------------------------------

def test_ingest_txt_file():
    txt_content = b"This is a test document. It contains information about Superfone features."
    resp = client.post(
        "/api/v1/ingest/file",
        files={"file": ("test.txt", txt_content, "text/plain")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["source"] == "test.txt"


def test_ingest_unsupported_file():
    resp = client.post(
        "/api/v1/ingest/file",
        files={"file": ("test.csv", b"col1,col2\n1,2", "text/csv")},
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def test_stats():
    resp = client.get("/api/v1/ingest/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_chunks" in data
    assert "sources" in data


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def test_query_kb():
    # Ensure something is ingested first
    client.post(
        "/api/v1/ingest/text",
        json={
            "text": "Superfone pricing: Starter ₹999/month, Growth ₹2499/month, Enterprise custom.",
            "source": "pricing_doc",
        },
    )

    resp = client.post(
        "/api/v1/query",
        json={"query": "What is the pricing for Superfone?", "top_k": 3},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == "What is the pricing for Superfone?"
    assert len(data["results"]) >= 1
    assert "text" in data["results"][0]
    assert "score" in data["results"][0]
    assert "source" in data["results"][0]


def test_query_with_source_filter():
    resp = client.post(
        "/api/v1/query",
        json={
            "query": "pricing plans",
            "top_k": 2,
            "source_filter": "pricing_doc",
        },
    )
    assert resp.status_code == 200


def test_query_top_k_limit():
    resp = client.post(
        "/api/v1/query",
        json={"query": "features", "top_k": 25},  # exceeds max=20
    )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------

def test_delete_source():
    # Ingest something to delete
    client.post(
        "/api/v1/ingest/text",
        json={"text": "Temporary doc to be deleted.", "source": "delete_me"},
    )
    resp = client.delete("/api/v1/ingest/delete_me")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["source"] == "delete_me"
