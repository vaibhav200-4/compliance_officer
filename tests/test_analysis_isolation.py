import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def analysis_app(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test")
    monkeypatch.setenv("PINECONE_API_KEY", "offline-test")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "offline-test")

    from app.api.routes import policy
    from app.compliance.judge import ComplianceJudge
    from app.ingestion.pipeline import IngestionPipeline
    from app.main import app
    from app.models.sub_obligation import EvidenceReference, SubObligationVerdict
    from app.vectorstore.pinecone import COMPANY_POLICY_NAMESPACE, PineconeManager

    monkeypatch.delenv("FAST_TEST_MODE", raising=False)
    monkeypatch.setattr(policy, "JOBS", {})
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(policy, "UPLOAD_DIR", uploads)
    output_root = tmp_path / "analysis_results"
    monkeypatch.setattr(policy, "JOB_OUTPUT_ROOT", output_root)

    documents = {
        "policy-alpha": "Evidence from Alpha only.",
        "policy-beta": "Evidence from Beta only.",
    }
    queries = []
    ingested = []

    class FakeIndex:
        def query(self, *, vector, namespace, top_k, include_metadata, filter):
            assert namespace == COMPANY_POLICY_NAMESPACE
            queries.append(filter)
            matches = [
                {
                    "id": f"{document_id}:0",
                    "score": 0.99,
                    "metadata": {"document_id": document_id, "text": text},
                }
                for document_id, text in documents.items()
                if filter is None or filter == {"document_id": {"$eq": document_id}}
            ]
            return {"matches": matches[:top_k]}

        def fetch(self, *, ids, namespace):
            assert namespace == COMPANY_POLICY_NAMESPACE
            return SimpleNamespace(vectors={
                f"{document_id}:0": SimpleNamespace(metadata={"document_id": document_id})
                for document_id in documents
                if f"{document_id}:0" in ids
            })

    def init_pinecone(self):
        self.index = FakeIndex()
        self.embedder = SimpleNamespace(embed_query=lambda query: [1.0])

    def ingest(self, path):
        content = path.read_text(encoding="utf-8")
        ingested.append(content)
        if content == "unreadable":
            raise RuntimeError("Extraction failed")
        return {"document_ids": [content]}

    def evaluate(self, group, group_evidence):
        return [
            SubObligationVerdict(
                obligation_id=obligation.id,
                status="MET",
                reason="Evidence supplied by the offline index.",
                evidence=tuple(
                    EvidenceReference(chunk_id=item.chunk_id, quote=item.text)
                    for item in group_evidence.evidence
                ),
                confidence=1.0,
            )
            for obligation in group.obligations
        ]

    monkeypatch.setattr(PineconeManager, "__init__", init_pinecone)
    monkeypatch.setattr(IngestionPipeline, "__init__", lambda self: None)
    monkeypatch.setattr(IngestionPipeline, "ingest", ingest)
    monkeypatch.setattr(ComplianceJudge, "__init__", lambda self: None)
    monkeypatch.setattr(ComplianceJudge, "evaluate", evaluate)

    with TestClient(app) as client:
        yield client, output_root, queries, ingested


def submit(client, *, upload=None, document_id=None):
    data = {"start_article": "5", "end_article": "5"}
    if document_id is not None:
        data["document_id"] = document_id
    files = {"file": ("policy.txt", upload, "text/plain")} if upload is not None else None
    return client.post("/api/analyze", data=data, files=files)


def completed_report(client, submission, document_id):
    assert submission.status_code == 202
    job_id = submission.json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["document_id"] == document_id
    assert status["status"] == "COMPLETED", status
    result = client.get(f"/api/analyze/{job_id}/result")
    assert result.status_code == 200
    evidence = [
        item
        for group in result.json()["all_groups"]
        for obligation in group["sub_obligations"]
        for item in obligation["evidence"]
    ]
    assert evidence
    assert {item["chunk_id"] for item in evidence} == {f"{document_id}:0"}
    return job_id


def test_uploaded_and_selected_documents_are_isolated(analysis_app):
    client, _, queries, ingested = analysis_app
    completed_report(client, submit(client, upload=b"policy-alpha"), "policy-alpha")
    assert queries and all(item == {"document_id": {"$eq": "policy-alpha"}} for item in queries)

    queries.clear()
    completed_report(client, submit(client, document_id="policy-beta"), "policy-beta")
    assert queries and all(item == {"document_id": {"$eq": "policy-beta"}} for item in queries)
    assert ingested == ["policy-alpha"]


@pytest.mark.parametrize("document_id", [None, "   "])
def test_requires_upload_or_explicit_selection(analysis_app, document_id):
    client, output_root, queries, ingested = analysis_app
    assert submit(client, document_id=document_id).status_code == 422
    assert not output_root.exists()
    assert not queries and not ingested


def test_rejects_upload_with_document_selection(analysis_app):
    client, _, queries, ingested = analysis_app
    assert submit(client, upload=b"policy-alpha", document_id="policy-beta").status_code == 422
    assert not queries and not ingested


def test_ingestion_failure_stops_analysis(analysis_app):
    client, output_root, queries, ingested = analysis_app
    response = submit(client, upload=b"unreadable")
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "FAILED"
    assert status["error"] == "Extraction failed"
    assert status["report_ready"] is False
    assert not queries
    assert ingested == ["unreadable"]
    assert list((output_root / job_id).iterdir()) == []


def test_unknown_document_stops_analysis(analysis_app):
    client, _, queries, ingested = analysis_app
    response = submit(client, document_id="unknown-document")
    assert response.status_code == 202
    status = client.get(f"/api/analyze/{response.json()['job_id']}/status").json()
    assert status["status"] == "FAILED"
    assert "not found" in status["error"]
    assert not queries and not ingested


def test_new_jobs_have_independent_checkpoints_and_reports(analysis_app):
    client, output_root, queries, _ = analysis_app
    output_root.mkdir()
    legacy_checkpoint = output_root / "article_5.json"
    legacy_checkpoint.write_text(
        json.dumps({"article_number": 5, "status": "MET", "confidence": 1, "groups": []}),
        encoding="utf-8",
    )
    legacy_contents = legacy_checkpoint.read_bytes()

    first_id = completed_report(client, submit(client, upload=b"policy-alpha"), "policy-alpha")
    first_dir = output_root / first_id
    first_artifacts = {path.name: path.read_bytes() for path in first_dir.iterdir()}

    queries.clear()
    second_id = completed_report(client, submit(client, upload=b"policy-beta"), "policy-beta")
    assert first_id != second_id
    assert queries
    assert legacy_checkpoint.read_bytes() == legacy_contents
    assert {path.name: path.read_bytes() for path in first_dir.iterdir()} == first_artifacts

    for job_id, document_id in [(first_id, "policy-alpha"), (second_id, "policy-beta")]:
        job_dir = output_root / job_id
        assert {"article_5.json", "final_report.json", "report.json", "report.md", f"{job_id}_report.pdf"} == {
            path.name for path in job_dir.iterdir()
        }
        checkpoint = json.loads((job_dir / "article_5.json").read_text(encoding="utf-8"))
        assert checkpoint["document_id"] == document_id
        download = client.get(f"/api/analyze/{job_id}/download")
        assert download.status_code == 200
        assert download.content == (job_dir / f"{job_id}_report.pdf").read_bytes()
