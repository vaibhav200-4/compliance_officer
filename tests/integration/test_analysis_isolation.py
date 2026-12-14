import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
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
    from app.compliance import group_retriever
    from app.core.config import Settings
    from app.ingestion.pipeline import IngestionPipeline
    from app.main import app
    from app.jobs.service import AnalysisJobs
    from app.compliance.verdicts import EvidenceReference, SubObligationVerdict
    from app.integrations.pinecone import COMPANY_POLICY_NAMESPACE, PineconeManager

    monkeypatch.delenv("FAST_TEST_MODE", raising=False)
    monkeypatch.setattr(group_retriever, "get_settings", lambda: Settings(_env_file=None, RAG_QUERY_CACHE=False))
    monkeypatch.setattr(policy, "jobs", AnalysisJobs(runtime_dir=tmp_path))
    output_root = tmp_path / "analysis_results"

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
        self._embedder_lock = Lock()
        self._embedder = SimpleNamespace(embed_query=lambda query: [1.0])

    def ingest(self, path, *, on_extracted=None):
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
    def init_judge(self):
        self._budget_lock = Lock()
        self._attempt_log = []

    monkeypatch.setattr(ComplianceJudge, "__init__", init_judge)
    monkeypatch.setattr(ComplianceJudge, "evaluate", evaluate)

    with TestClient(app) as client:
        yield client, output_root, queries, ingested


def submit(client, *, upload=None, document_id=None, end_article=5):
    data = {"start_article": "5", "end_article": str(end_article)}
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
        assert {"article_5.json", "final_report.json", "report.json", "report.md", f"{job_id}_report.pdf"} <= {
            path.name for path in job_dir.iterdir()
        }
        assert len(list(job_dir.glob("article_5_group_*.json"))) == 4
        checkpoint = json.loads((job_dir / "article_5.json").read_text(encoding="utf-8"))
        assert checkpoint["document_id"] == document_id
        download = client.get(f"/api/analyze/{job_id}/download")
        assert download.status_code == 200
        assert download.content == (job_dir / f"{job_id}_report.pdf").read_bytes()


@pytest.mark.parametrize("stage", ["retrieval", "judge"])
def test_technical_failure_is_distinct_from_insufficient_evidence(analysis_app, monkeypatch, stage):
    from app.compliance.judge import ComplianceJudge
    from app.integrations.pinecone import PineconeManager

    client, output_root, _, _ = analysis_app

    def fail(*args, **kwargs):
        raise RuntimeError("Offline service failure")

    if stage == "retrieval":
        monkeypatch.setattr(PineconeManager, "similarity_search", fail)
    else:
        monkeypatch.setattr(ComplianceJudge, "evaluate", fail)

    job_id = submit(client, upload=b"policy-alpha").json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "FAILED"
    assert status["completed_articles"] == 0
    assert status["failed_articles"] == [5]
    assert status["result_ready"] and not status["report_ready"]
    assert status["processed_obligations"] == status["failed_obligations"] == status["total_obligations"]
    assert status["completed_obligations"] == 0
    result = client.get(f"/api/analyze/{job_id}/result")
    assert result.status_code == 200
    report = result.json()
    assert report["overall_score"] is None
    assert report["statistics"]["INSUFFICIENT_EVIDENCE"] == 0
    assert report["all_groups"]
    assert all(group["status"] == "FAILED" and group["failure_stage"] == stage for group in report["all_groups"])
    assert json.loads((output_root / job_id / "article_5.json").read_text(encoding="utf-8"))["completed_groups"] == 0


def test_mixed_article_outcomes_preserve_results_and_pdf(analysis_app, monkeypatch):
    from app.compliance.judge import ComplianceJudge

    client, _, _, _ = analysis_app
    evaluate = ComplianceJudge.evaluate

    def fail_article_five(self, group, group_evidence):
        if group.article_number == 5:
            raise RuntimeError("Offline provider failure")
        return evaluate(self, group, group_evidence)

    monkeypatch.setattr(ComplianceJudge, "evaluate", fail_article_five)
    job_id = submit(client, upload=b"policy-alpha", end_article=6).json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "COMPLETED_WITH_FAILURES"
    assert status["completed_articles"] == 1
    assert status["failed_articles"] == [5]
    report = client.get(f"/api/analyze/{job_id}/result").json()
    assert report["status"] == "COMPLETED_WITH_FAILURES"
    assert report["overall_score"] == 100
    assert report["score_provisional"] is True
    assert client.get(f"/api/analyze/{job_id}/download").status_code == 200


def test_pdf_failure_leaves_structured_report_accessible(analysis_app, monkeypatch):
    from app.reports.generator import ComplianceReportGenerator

    client, output_root, _, _ = analysis_app

    def fail_pdf(*args, **kwargs):
        raise RuntimeError("Offline PDF renderer failure")

    monkeypatch.setattr(ComplianceReportGenerator, "generate_pdf_report", fail_pdf)
    job_id = submit(client, upload=b"policy-alpha").json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "PARTIAL"
    assert status["completed_articles"] == 1
    assert status["result_ready"] and not status["report_ready"]
    result = client.get(f"/api/analyze/{job_id}/result")
    assert result.status_code == 200
    on_disk = json.loads((output_root / job_id / "final_report.json").read_text(encoding="utf-8"))
    assert result.json() == on_disk
    assert client.get(f"/api/analyze/{job_id}/download").status_code == 400


def test_reduced_coverage_is_failed_and_cannot_resume(analysis_app, monkeypatch):
    from app.jobs.orchestrator import ComplianceOrchestrator
    from app.compliance.gdpr_kb import GDPRKnowledgeBase

    client, output_root, _, _ = analysis_app
    monkeypatch.setenv("FAST_TEST_MODE", "1")
    job_id = submit(client, upload=b"policy-alpha").json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "FAILED"
    assert status["completed_articles"] == 0
    assert 0 < status["progress_percent"] < 100
    assert status["completed_obligations"] < status["total_obligations"]
    job_dir = output_root / job_id
    checkpoint = json.loads((job_dir / "article_5.json").read_text(encoding="utf-8"))
    assert 0 < checkpoint["completed_groups"] < checkpoint["group_count"]
    orchestrator = ComplianceOrchestrator(
        knowledge_base=GDPRKnowledgeBase(), output_dir=job_dir, document_id="policy-alpha"
    )
    assert not orchestrator._is_completed(5)


def test_malformed_retrieval_response_is_a_technical_failure(analysis_app, monkeypatch):
    from app.integrations.pinecone import PineconeManager

    client, _, _, _ = analysis_app
    monkeypatch.setattr(PineconeManager, "similarity_search", lambda *args, **kwargs: {})
    job_id = submit(client, upload=b"policy-alpha").json()["job_id"]
    report = client.get(f"/api/analyze/{job_id}/result").json()
    assert report["status"] == "FAILED"
    assert report["statistics"]["FAILED"] > 0
    assert report["statistics"]["INSUFFICIENT_EVIDENCE"] == 0


def test_uncollected_futures_are_accounted_for_on_timeout(analysis_app, monkeypatch):
    from concurrent.futures import TimeoutError, wait
    from app.jobs import orchestrator

    client, _, _, _ = analysis_app

    def deadline_elapsed(futures, timeout):
        wait(futures)
        raise TimeoutError()

    monkeypatch.setattr(orchestrator, "as_completed", deadline_elapsed)
    monkeypatch.setenv("FAST_TEST_MODE", "1")
    job_id = submit(client, upload=b"policy-alpha").json()["job_id"]
    report = client.get(f"/api/analyze/{job_id}/result").json()
    assert report["status"] == "FAILED"
    assert report["all_groups"]
    assert all(group["error"] == "GROUP_TIMEOUT" for group in report["all_groups"])


def test_repeated_orchestration_reports_only_current_run(analysis_app, tmp_path):
    from app.jobs.orchestrator import ComplianceOrchestrator
    from app.compliance.gdpr_kb import GDPRKnowledgeBase

    orchestrator = ComplianceOrchestrator(
        knowledge_base=GDPRKnowledgeBase(), output_dir=tmp_path / "cli", document_id="policy-alpha"
    )
    first = orchestrator.run(start_article=5, end_article=5, resume=False)
    second = orchestrator.run(start_article=6, end_article=6, resume=False)
    assert first["final_report"]["articles_analyzed"] == [5]
    assert second["final_report"]["articles_analyzed"] == [6]

    path = tmp_path / "cli" / "article_6.json"
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    assert orchestrator._is_completed(6)
    del checkpoint["verdict_version"]
    path.write_text(json.dumps(checkpoint), encoding="utf-8")
    assert not orchestrator._is_completed(6)


@pytest.mark.parametrize("configured_workers, expected_peak", [(None, 4), (2, 2)])
def test_worker_limit_and_exactly_once_collection(analysis_app, monkeypatch, configured_workers, expected_peak):
    from app.compliance.judge import ComplianceJudge
    from app.core.config import Settings
    from app.jobs import orchestrator
    from app.jobs.service import get_knowledge_base

    client, output_root, _, _ = analysis_app
    settings = Settings(_env_file=None, ANALYSIS_WORKERS=configured_workers, MAX_CONCURRENT_LLM_REQUESTS=4)
    monkeypatch.setattr(orchestrator, "get_settings", lambda: settings)
    kb = get_knowledge_base()
    expected = {(article, group.group_id) for article in (5, 6) for group in kb.get_groups(article)}
    evaluate = ComplianceJudge.evaluate
    barrier = Barrier(expected_peak, timeout=10)
    lock = Lock()
    calls = []
    active = peak = 0

    def tracked_evaluate(self, group, group_evidence):
        nonlocal active, peak
        with lock:
            calls.append((group.article_number, group.group_id))
            active += 1
            peak = max(peak, active)
            first_batch = len(calls) <= expected_peak
        try:
            if first_batch:
                barrier.wait()
            return evaluate(self, group, group_evidence)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(ComplianceJudge, "evaluate", tracked_evaluate)
    job_id = completed_report(client, submit(client, upload=b"policy-alpha", end_article=6), "policy-alpha")
    assert peak == expected_peak
    assert Counter(calls) == Counter(expected)
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["processed_groups"] == status["completed_groups"] == status["total_groups"] == len(expected)
    assert status["processed_obligations"] == status["completed_obligations"] == status["total_obligations"]
    assert status["failed_obligations"] == 0
    assert status["progress_percent"] == 100
    for article in (5, 6):
        checkpoint = json.loads((output_root / job_id / f"article_{article}.json").read_text(encoding="utf-8"))
        assert [group["group_id"] for group in checkpoint["groups"]] == [
            group.group_id for group in kb.get_groups(article)
        ]
    assert not list((output_root / job_id).glob("*.tmp"))


def test_live_obligation_progress_and_duplicate_job_claim(analysis_app, monkeypatch):
    from io import BytesIO
    from app.api.routes.policy import jobs
    from app.compliance.judge import ComplianceJudge
    from app.core.config import Settings
    from app.jobs import orchestrator

    client, _, _, ingested = analysis_app
    monkeypatch.setattr(orchestrator, "get_settings", lambda: Settings(_env_file=None, ANALYSIS_WORKERS=1))
    evaluate = ComplianceJudge.evaluate
    update = jobs._update
    published = Event()
    release = Event()
    seen = []

    def slow_evaluate(self, group, group_evidence):
        seen.append(group.group_id)
        if len(seen) > 1:
            if not release.wait(10):
                raise TimeoutError("Test job was not released.")
        return evaluate(self, group, group_evidence)

    def notify(job_id, **fields):
        update(job_id, **fields)
        if fields.get("processed_groups") == 1:
            published.set()

    monkeypatch.setattr(ComplianceJudge, "evaluate", slow_evaluate)
    monkeypatch.setattr(jobs, "_update", notify)
    job_id = jobs.submit(
        filename="policy.txt", upload=BytesIO(b"policy-alpha"), company_name="Alpha",
        policy_name="Policy", start_article=5, end_article=5, document_id=None,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(jobs.run, job_id)
        try:
            assert published.wait(10)
            pool.submit(jobs.run, job_id).result(timeout=5)
            status = client.get(f"/api/analyze/{job_id}/status").json()
            assert status["stage"] == "ANALYZING"
            assert status["completed_groups"] == 1
            assert status["completed_articles"] == 0
            assert 0 < status["processed_obligations"] < status["total_obligations"]
            assert 0 < status["progress_percent"] < 100
            snapshot = jobs.get(job_id)
            snapshot["status"] = "FAILED"
            assert jobs.get(job_id)["status"] == "RUNNING"
        finally:
            release.set()
        first.result(timeout=15)
    assert ingested == ["policy-alpha"]
    assert len(seen) == len(set(seen))
    assert jobs.get(job_id)["status"] == "COMPLETED"


@pytest.mark.parametrize("start,end", [(0, 5), (6, 5), (5, 100), (5, 0)])
def test_invalid_range_is_rejected_before_saving_upload(analysis_app, start, end):
    client, root, queries, ingested = analysis_app
    response = client.post(
        "/api/analyze", data={"start_article": start, "end_article": end},
        files={"file": ("policy.txt", b"policy-alpha", "text/plain")},
    )
    assert response.status_code == 422
    assert not root.exists()
    assert not (root.parent / "uploads").exists()
    assert not queries and not ingested


def test_worker_result_without_all_verdicts_is_failed(analysis_app, monkeypatch):
    from app.compliance.judge import ComplianceJudge

    client, _, _, _ = analysis_app
    monkeypatch.setattr(ComplianceJudge, "evaluate", lambda *args, **kwargs: [])
    response = submit(client, upload=b"policy-alpha")
    job_id = response.json()["job_id"]
    status = client.get(f"/api/analyze/{job_id}/status").json()
    assert status["status"] == "FAILED"
    assert status["completed_obligations"] == 0
    assert status["failed_obligations"] == status["total_obligations"] > 0


def test_batched_api_preserves_coverage_and_report_outputs(analysis_app, monkeypatch):
    import re
    from app.compliance.judge import ComplianceJudge
    from app.core.config import Settings
    from app.integrations.llm_endpoint_pool import LLMEndpoint, LLMEndpointPool
    from app.jobs import orchestrator
    from app.jobs.service import get_knowledge_base

    client, _, queries, _ = analysis_app
    monkeypatch.setattr(orchestrator, "get_settings", lambda: Settings(_env_file=None, RAG_BATCH_SIZE=3))
    pool = LLMEndpointPool(
        [LLMEndpoint("groq", "unused", "offline", "test")],
        {"groq": {"input": 40000}},
    )
    calls = []
    kb = get_knowledge_base()

    def initialize(self):
        self._endpoint_pool = pool
        self.max_retries = 3
        self.recheck_high_risk = False
        self.request_limit = None
        self.request_count = 0
        self._budget_lock = threading.Lock()
        self._attempt_log = []

    def verdicts(key, evidence_id):
        _, group_id = key.split(":", 1)
        group = next(g for g in kb.get_groups(5) if g.group_id == group_id)
        return {"key": key, "sub_obligations": [
            {"id": obligation.id, "status": "MET", "confidence": 0.9,
             "evidence": [evidence_id], "reason": "Mock policy assessment.",
             "basis": "affirmative_fulfillment", "counter_evidence": [],
             "applicability_evidence": [evidence_id] if group.applicability_condition
             or obligation.applicability_condition else []}
            for obligation in group.obligations
        ]}

    def respond(self, endpoint, prompt, metrics):
        calls.append(prompt)
        if "Inputs: " in prompt:
            items = json.loads(prompt.split("Inputs: ", 1)[1])
            return json.dumps({"groups": [verdicts(item["key"], item["evidence"][0]["id"]) for item in items]})
        group_id = re.search(r"Group ID: ([^\n]+)", prompt).group(1)
        evidence_id = re.search(r'"id": "(e_[0-9a-f]+)"', prompt).group(1)
        return json.dumps(verdicts(f"5:{group_id}", evidence_id))

    monkeypatch.setattr(ComplianceJudge, "__init__", initialize)
    monkeypatch.setattr(ComplianceJudge, "_call_specific_endpoint", respond)
    # Restore the real public evaluator that the isolation fixture replaces.
    monkeypatch.setattr(ComplianceJudge, "evaluate", ComplianceJudge._evaluate_single)
    job_id = completed_report(client, submit(client, upload=b"policy-alpha"), "policy-alpha")
    assert len(calls) == 2
    assert len(queries) == 4
    assert client.get(f"/api/analyze/{job_id}/download").content.startswith(b"%PDF-")


@pytest.mark.parametrize(("filename", "content", "expected"), [
    ("policy.exe", b"policy-alpha", 415),
    ("policy.pdf", b"not a pdf", 415),
    ("policy.docx", b"not a zip", 415),
    ("policy.txt", b"\x00binary", 415),
    ("policy.txt", b"   \n", 422),
    ("policy.txt", b"", 422),
    ("policy.txt", b"a" * 65, 413),
])
def test_invalid_upload_creates_no_job_or_saved_file(analysis_app, filename, content, expected):
    from app.api.routes.policy import jobs

    client, root, queries, ingested = analysis_app
    jobs.max_upload_bytes = 64
    response = client.post(
        "/api/analyze", data={"start_article": 5, "end_article": 5},
        files={"file": (filename, content, "application/octet-stream")},
    )
    assert response.status_code == expected
    assert not root.exists()
    assert not list((root.parent / "uploads").glob("*"))
    assert not queries and not ingested

def test_retry_reuses_valid_groups_and_reassesses_only_failed_group(analysis_app, monkeypatch):
    from app.compliance.judge import ComplianceJudge
    from app.core.exceptions import EndpointError

    client, _, queries, ingested = analysis_app
    evaluate = ComplianceJudge.evaluate
    first_attempt = True
    assessed_groups = []

    def flaky(self, group, group_evidence):
        assessed_groups.append(group.group_id)
        if first_attempt and group.group_id == "5.2":
            raise EndpointError("Synthetic failure")
        return evaluate(self, group, group_evidence)

    monkeypatch.setattr(ComplianceJudge, "evaluate", flaky)
    original = submit(client, upload=b"policy-alpha").json()["job_id"]
    assert client.get(f"/api/analyze/{original}/status").json()["status"] == "FAILED"
    assert len(assessed_groups) == 4

    first_attempt = False
    assessed_groups.clear()
    queries.clear()
    retry = client.post(f"/api/analyze/{original}/retry")
    completed_report(client, retry, "policy-alpha")
    assert assessed_groups == ["5.2"]
    assert len(queries) == 1
    assert ingested == ["policy-alpha"]
