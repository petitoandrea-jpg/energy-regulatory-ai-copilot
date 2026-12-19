"""FastAPI endpoint integration tests via TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from copilot.api.main import create_app
from copilot.config import Settings


def test_fastapi_end_to_end_endpoints() -> None:
    app = create_app(settings=Settings(database_url=None), bootstrap_corpus=True)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert "X-Request-ID" in h.headers

        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["indexed_documents"] == 10

        ing = client.post(
            "/api/v1/documents/ingest",
            json={
                "doc_id": "custom_arera_note",
                "title": "Custom ARERA Metering Note",
                "content": (
                    "Smart meters (2G Open Meter) transmit 15-minute electricity consumption "
                    "curves to the Sistema Informativo Integrato (SII) for accurate settlement."
                ),
                "category": "regulation",
            },
        )
        assert ing.status_code == 200
        assert ing.json()["status"] == "indexed"

        q = client.post(
            "/api/v1/query",
            json={
                "question": (
                    "How do 2G Open Meter smart meters report 15-minute consumption to SII?"
                ),
                "top_k": 3,
                "retrieval_mode": "hybrid",
            },
        )
        assert q.status_code == 200
        body = q.json()
        assert body["guardrail"]["grounded"] is True
        assert any(c["doc_id"] == "custom_arera_note" for c in body["citations"])

        ag = client.post(
            "/api/v1/agent/ask",
            json={
                "question": "Which ARERA time band applies on 2026-12-08T11:00:00?",
                "local_iso_timestamp": "2026-12-08T11:00:00",
            },
        )
        assert ag.status_code == 200
        assert ag.json()["quantitative_result"]["arera_band"] == "F3"

        tel = client.get("/api/v1/metrics/telemetry")
        assert tel.status_code == 200
        assert tel.json()["total_requests"] >= 2


def test_ingest_requires_api_key_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGEST_API_KEY", "demo-secret-key")
    app = create_app(settings=Settings(database_url=None), bootstrap_corpus=True)
    payload = {
        "doc_id": "protected_note",
        "title": "Protected Ingestion Note",
        "content": "Smart meters send 15-minute consumption curves to the SII for settlement.",
        "category": "regulation",
    }
    url = "/api/v1/documents/ingest"
    with TestClient(app) as client:
        assert client.post(url, json=payload).status_code == 401
        assert client.post(url, json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
        ok = client.post(url, json=payload, headers={"X-API-Key": "demo-secret-key"})
        assert ok.status_code == 200
        # le altre rotte restano pubbliche
        assert client.get("/health").status_code == 200
