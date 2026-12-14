import json
from pathlib import Path

import pytest

from app.core.artifacts import atomic_write_text
from app.core.config import PROJECT_ROOT, Settings


def test_atomic_replace_failure_preserves_previous_json(monkeypatch, tmp_path):
    path = tmp_path / "article_5.json"
    atomic_write_text(path, '{"version": 1}')

    def fail_replace(self, destination):
        raise OSError("Offline disk failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="Offline disk failure"):
        atomic_write_text(path, '{"version": 2}')
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_text_ingest_does_not_need_ocr_client(monkeypatch, tmp_path):
    from app.ingestion.extractors.pdf_extractor import PDFExtractor
    from app.ingestion.loader import DocumentLoader

    def fail_if_initialized(*args, **kwargs):
        pytest.fail("Text extraction initialized the PDF extractor.")

    monkeypatch.setattr(PDFExtractor, "__init__", fail_if_initialized)
    path = tmp_path / "policy.txt"
    path.write_text("This policy governs record retention.", encoding="utf-8")
    assert DocumentLoader().load(path)[0].page_content == path.read_text(encoding="utf-8")


def test_relative_runtime_directory_does_not_depend_on_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None, RUNTIME_DIR="analysis-data")
    assert settings.runtime_dir == PROJECT_ROOT / "analysis-data"


def test_document_lookup_does_not_initialize_google_embeddings(monkeypatch):
    from types import SimpleNamespace
    from app.integrations import pinecone

    index = SimpleNamespace(fetch=lambda **kwargs: SimpleNamespace(vectors={
        "doc:0": SimpleNamespace(metadata={"document_id": "doc"}),
    }))
    client = SimpleNamespace(
        describe_index=lambda name: SimpleNamespace(host="offline-host", dimension=1),
        Index=lambda *, host: index,
    )
    settings = Settings(_env_file=None, PINECONE_API_KEY="offline", PINECONE_INDEX_NAME="offline")
    monkeypatch.setattr(pinecone, "get_settings", lambda: settings)
    monkeypatch.setattr(pinecone, "Pinecone", lambda **kwargs: client)
    monkeypatch.setattr(pinecone, "Embedder", lambda: pytest.fail("Google was initialized during lookup"))
    assert pinecone.PineconeManager().has_document("doc")


def test_empty_evidence_does_not_initialize_endpoint_pool(monkeypatch):
    from types import SimpleNamespace
    from app.compliance.judge import ComplianceJudge
    from app.integrations.llm_endpoint_pool import LLMEndpointPool

    monkeypatch.setattr(LLMEndpointPool, "from_env", lambda: pytest.fail("Provider pool initialized"))
    group = SimpleNamespace(obligations=[SimpleNamespace(id="5.1.1")])
    result = ComplianceJudge().evaluate(group, SimpleNamespace(evidence=[]))
    assert result[0].status == "INSUFFICIENT_EVIDENCE"


def test_default_judges_share_configured_llm_call_cap(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock
    from types import SimpleNamespace
    from app.compliance import judge
    from app.integrations.llm_endpoint_pool import LLMEndpoint

    settings = Settings(_env_file=None, MAX_CONCURRENT_LLM_REQUESTS=2)
    monkeypatch.setattr(judge, "get_settings", lambda: settings)
    monkeypatch.setattr(judge.ComplianceJudge, "_shared_llm_semaphore", None)
    pool = SimpleNamespace(record_success=lambda endpoint: None)
    judges = [judge.ComplianceJudge(endpoint_pool=pool) for _ in range(4)]
    endpoint = LLMEndpoint(provider="gemini", base_url="https://offline.invalid", api_key="offline", model="test")
    barrier = Barrier(2, timeout=10)
    lock = Lock()
    active = peak = calls = 0

    def fake_post(*args, **kwargs):
        nonlocal active, peak, calls
        with lock:
            calls += 1
            first_batch = calls <= 2
            active += 1
            peak = max(peak, active)
        try:
            if first_batch:
                barrier.wait()
            return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": "{}"}}]})
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(judge.requests, "post", fake_post)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(
            lambda instance: instance._call_specific_endpoint(endpoint, "offline", judge.EvaluationMetrics()), judges,
        ))
    assert results == ["{}"] * 4
    assert peak == 2
