import json

from fastapi.testclient import TestClient

from app.api.routes import policy
from app.jobs.service import AnalysisJobs
from app.main import app


def test_workspace_reads_configuration_library_and_saved_reports(monkeypatch, tmp_path):
    jobs = AnalysisJobs(runtime_dir=tmp_path)
    monkeypatch.setattr(policy, "jobs", jobs)
    job_id = "job_" + "a" * 32
    directory = tmp_path / "analysis_results" / job_id
    directory.mkdir(parents=True)
    report = {
        "status": "COMPLETED", "company_name": "Offline fixture", "policy_name": "Policy",
        "timestamp": "2026-01-01T12:00:00+00:00", "overall_score": 64,
        "article_results": {}, "statistics": {"MET": 2},
    }
    (directory / "final_report.json").write_text(json.dumps(report), encoding="utf-8")
    (directory / f"{job_id}_report.pdf").write_bytes(b"%PDF-fixture")

    with TestClient(app) as client:
        history = client.get("/api/assessments").json()["assessments"]
        assert [(row["job_id"], row["overall_score"]) for row in history] == [(job_id, 64)]
        assert history[0]["score_provisional"] is True
        assert client.get(f"/api/analyze/{job_id}/status").json()["result_ready"]
        assert client.get(f"/api/analyze/{job_id}/result").json() == {**report, "score_provisional": True}
        assert client.get(f"/api/analyze/{job_id}/download").content == b"%PDF-fixture"
        assert client.get("/api/analyze/job_invalid/status").status_code == 404
        system = client.get("/api/system").json()
        assert {"workers", "batch_size", "embedding_dimension", "providers"} <= system.keys()
        assert all(set(item) == {"id", "configured", "selected", "model", "metrics"} for item in system["providers"])
        regulations = client.get("/api/regulations").json()["regulations"]
        assert {row["id"]: row["available"] for row in regulations} == {"gdpr": True, "hipaa": False, "rbi": False}
        assert len(client.get("/api/regulations/gdpr").json()["articles"]) == regulations[0]["articles"]
