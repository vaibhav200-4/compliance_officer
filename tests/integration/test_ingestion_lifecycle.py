from io import BytesIO
from threading import Lock
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

from app.api.routes import policy
from app.compliance import group_retriever
from app.compliance.judge import ComplianceJudge
from app.compliance.verdicts import EvidenceReference, SubObligationVerdict
from app.core.config import Settings
from app.integrations.pinecone import PineconeManager
from app.jobs.service import AnalysisJobs
from app.main import app


def document_bytes(kind):
    if kind == "txt":
        return ("# Privacy rules\n\nWe protect personal information. 数据保护。\n\n" * 250).encode("utf-16")
    buffer = BytesIO()
    if kind == "docx":
        from docx import Document

        document = Document()
        document.add_heading("Privacy", level=1)
        document.add_heading("Account safeguards", level=2)
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Control"
        table.cell(0, 1).text = "数据保护"
        document.save(buffer)
    else:
        pdf = Canvas(buffer, encrypt="locked" if kind == "locked" else None)
        pdf.drawString(72, 720, "We protect personal information.")
        pdf.save()
    return buffer.getvalue()


@pytest.fixture
def offline_backend(monkeypatch, tmp_path):
    jobs = AnalysisJobs(runtime_dir=tmp_path)
    monkeypatch.setattr(policy, "jobs", jobs)
    monkeypatch.setattr(group_retriever, "get_settings", lambda: Settings(_env_file=None, RAG_QUERY_CACHE=False))
    batches = []
    stored = []

    class Index:
        def upsert(self, *, vectors, namespace):
            batches.append(len(vectors))
            stored.extend(vectors)
            return SimpleNamespace(upserted_count=len(vectors))

        def query(self, *, filter, top_k, **kwargs):
            return {"matches": [
                {"id": row["id"], "score": 0.9, "metadata": row["metadata"]}
                for row in stored if row["metadata"]["document_id"] == filter["document_id"]["$eq"]
            ][:top_k]}

    def connect(self):
        self._embedder_lock = Lock()
        self.index = Index()
        self.index_dimension = 1
        self._embedder = SimpleNamespace(embed_query=lambda _: [1.0], embed_documents=lambda texts: [[1.0] for _ in texts])

    def judge(self, group, group_evidence):
        match = group_evidence.evidence[0]
        return [SubObligationVerdict(
            obligation.id, "MET", "Offline provider fixture.",
            (EvidenceReference(match.chunk_id, match.text[:80], match.metadata.get("page"), match.metadata.get("section")),),
            0.9,
        ) for obligation in group.obligations]

    monkeypatch.setattr(PineconeManager, "__init__", connect)
    monkeypatch.setattr(ComplianceJudge, "evaluate", judge)
    with TestClient(app) as client:
        yield client, jobs, stored, batches


def upload(client, name, contents, mime="application/octet-stream"):
    return client.post("/api/analyze", data={"start_article": 5, "end_article": 5},
                       files={"file": (name, contents, mime)})


@pytest.mark.parametrize("kind", ["docx", "pdf", "txt"])
def test_real_extraction_to_report_with_offline_provider_boundaries(offline_backend, kind):
    client, jobs, stored, batches = offline_backend
    response = upload(client, f"policy.{kind}", document_bytes(kind))
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "COMPLETED", status
    assert status["completed_at"]
    assert client.get(f"/api/analyze/{job_id}/download").content.startswith(b"%PDF-")
    assert client.get(f"/api/analyze/{job_id}/result").json()["all_groups"]
    if kind == "docx":
        section = next(row["metadata"] for row in stored if row["metadata"]["section"] == "Privacy / Account safeguards")
        assert "Control | 数据保护" in section["text"]
    if kind == "txt":
        assert len(stored) >= 10 and max(batches) <= 32
        assert "数据保护" in stored[0]["metadata"]["text"]
    assert AnalysisJobs(runtime_dir=jobs.runtime_dir).get(job_id)["status"] == "COMPLETED"


def test_corrupt_extraction_is_terminal_and_retry_gets_a_new_job(offline_backend):
    client, jobs, _, _ = offline_backend
    response = upload(client, "broken.pdf", b"%PDF-1.4\nbroken")
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "FAILED"
    assert status["failed_stage"] == "INGESTING" and status["failed_at"]
    assert status["document_name"] == "broken.pdf"
    assert "Could not read" in status["error"]
    assert AnalysisJobs(runtime_dir=jobs.runtime_dir).get(job_id)["failed_at"] == status["failed_at"]
    retry = client.post(f"/api/analyze/{job_id}/retry")
    assert retry.status_code == 202
    assert retry.json()["job_id"] != job_id
    assert jobs.get(retry.json()["job_id"])["status"] == "FAILED"


def test_restart_marks_interrupted_job_terminal(offline_backend):
    _, jobs, _, _ = offline_backend
    job_id = jobs.submit(filename="policy.txt", upload=BytesIO(b"Sample policy"), company_name="Fixture",
                         policy_name="Policy", start_article=5, end_article=5, document_id=None)
    assert jobs._claim(job_id)
    assert jobs._claim(job_id) is None
    recovered = AnalysisJobs(runtime_dir=jobs.runtime_dir).get(job_id)
    assert recovered["status"] == "FAILED" and recovered["failed_stage"] == "INGESTING"
    assert [step["status"] for step in recovered["transitions"]] == ["QUEUED", "RUNNING", "FAILED"]


def test_mismatched_mime_and_locked_pdf(offline_backend):
    client, _, _, _ = offline_backend
    assert upload(client, "wrong.pdf", b"plain text", "text/plain").status_code == 415
    result = upload(client, "locked.pdf", document_bytes("locked"))
    status = client.get(f"/api/analyze/{result.json()['job_id']}/status").json()
    assert status["status"] == "FAILED" and "password-protected" in status["error"]
