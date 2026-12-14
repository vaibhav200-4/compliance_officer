import json
from collections import Counter
from types import SimpleNamespace

import pytest

from app.compliance.gdpr_embeddings import RegulatoryQueryCache
from app.compliance.judge import ComplianceJudge
from app.integrations.llm_endpoint_pool import LLMEndpoint, LLMEndpointPool


def pool(**limits):
    return LLMEndpointPool(
        [LLMEndpoint("groq", "unused", "g1", "model"), LLMEndpoint("groq", "unused", "g2", "model"),
         LLMEndpoint("gemini", "unused", "gemini", "model"), LLMEndpoint("nvidia", "unused", "nvidia", "model")],
        limits, wait_seconds=0.01,
    )


def test_equal_provider_weight_handles_multiple_keys_and_cooldown():
    scheduler = pool()
    picks = []
    for _ in range(6):
        with scheduler.reserve(set(), 10, 10) as endpoint:
            picks.append((endpoint.provider, endpoint.api_key))
    assert [name for name, _ in picks] == ["groq", "gemini", "nvidia"] * 2
    assert [key for name, key in picks if name == "groq"] == ["g1", "g2"]
    for endpoint in scheduler.endpoints_by_provider()["groq"]:
        scheduler.mark_cooldown(endpoint, 60)
    with scheduler.reserve(set(), 10, 10) as endpoint:
        assert endpoint.provider == "gemini"
    for endpoint in scheduler.endpoints_by_provider()["groq"]:
        scheduler.mark_cooldown(endpoint, 0)
    for _ in range(2):
        with scheduler.reserve(set(), 10, 10) as endpoint:
            picks.append((endpoint.provider, endpoint.api_key))
    assert picks[-1][0] == "groq"
    assert sum(item["requests"] for item in scheduler.metrics().values()) == 9


def test_provider_reservation_limits_and_records_failed_requests():
    scheduler = pool(groq={"concurrency": 1, "rpm": 1})
    with pytest.raises(RuntimeError):
        with scheduler.reserve(set(), 10, 10) as selected:
            assert selected.provider == "groq"
            with scheduler.reserve({"gemini", "nvidia"}, 10, 10) as no_slot:
                assert no_slot is None
            raise RuntimeError("synthetic transport failure")
    with scheduler.reserve({"gemini", "nvidia"}, 10, 10) as rate_limited:
        assert rate_limited is None
    assert scheduler.metrics()["groq"]["failures"] == 1


def item(number):
    group = SimpleNamespace(
        article_number=5, group_id=str(number), condition_logic="SINGLE", requirement_summary="test",
        applicability_condition=None, assessment_rules=(),
        obligations=[SimpleNamespace(id=f"ob-{number}", legal_text="test", evidence_prompt="test",
                                     applicability_condition=None)],
    )
    evidence = SimpleNamespace(
        article_number=5, group_id=str(number),
        evidence=[SimpleNamespace(chunk_id=f"chunk-{number}", text=f"Valid policy statement {number}.")],
    )
    return group, evidence


def entry(number, *, citation=None, status="MET"):
    _, evidence = item(citation or number)
    evidence_id = next(iter(ComplianceJudge._evidence_spans(evidence)))
    return {"key": f"5:{number}", "sub_obligations": [{
        "id": f"ob-{number}", "status": status, "confidence": 0.8,
        "evidence": [evidence_id], "reason": "Test assessment.",
        "basis": "affirmative_violation" if status == "NOT_MET" else "affirmative_fulfillment",
        "counter_evidence": [], "applicability_evidence": [],
    }]}


def test_only_missing_or_cross_cited_groups_are_retried(monkeypatch):
    judge = ComplianceJudge(endpoint_pool=pool())
    judge.recheck_high_risk = False
    monkeypatch.setattr(judge, "_build_prompt", lambda group, **kwargs: f"single-{group.group_id}")
    calls = []

    def call(endpoint, prompt, metrics):
        calls.append(prompt)
        if prompt.startswith("Evaluate each group"):
            return json.dumps({"groups": [entry(1), entry(2, citation=1)]})
        return json.dumps(entry(int(prompt.splitlines()[0].split("-")[-1])))

    monkeypatch.setattr(judge, "_call_specific_endpoint", call)
    results = judge.evaluate_many([item(1), item(2), item(3)])
    assert calls[1].startswith("single-2") and calls[2] == "single-3"
    assert len(calls) == 3
    assert {key: value[0].evidence[0].chunk_id for key, value in results.items()} == {
        (5, "1"): "chunk-1", (5, "2"): "chunk-2", (5, "3"): "chunk-3",
    }


def test_batch_splits_to_fit_budget(monkeypatch):
    judge = ComplianceJudge(endpoint_pool=pool(**{
        provider: {"input": 650} for provider in ("groq", "gemini", "nvidia")
    }))
    monkeypatch.setattr(judge, "_build_prompt", lambda group, **kwargs: "x" * 930 + group.group_id)
    monkeypatch.setattr(judge, "_batch_prompt", lambda items: "batch" + "x" * (930 * len(items)))
    calls = []

    def call(endpoint, prompt, metrics):
        calls.append(prompt)
        return json.dumps(entry(int(prompt[-1])))

    monkeypatch.setattr(judge, "_call_specific_endpoint", call)
    verdicts = judge.evaluate_many([item(1), item(2)])
    assert len(calls) == 2 and all(call.startswith("x") for call in calls)
    assert all(value[0].status == "MET" for value in verdicts.values())


def test_high_risk_disagreement_keeps_original_and_requires_review(monkeypatch):
    judge = ComplianceJudge(endpoint_pool=pool())
    judge.recheck_high_risk = True
    monkeypatch.setattr(judge, "_build_prompt", lambda **kwargs: "assessment")
    providers = []

    def call(endpoint, prompt, metrics):
        providers.append(endpoint.provider)
        return json.dumps(entry(1, status="NOT_MET" if len(providers) == 1 else "MET"))

    monkeypatch.setattr(judge, "_call_specific_endpoint", call)
    verdicts = judge.evaluate(*item(1))
    assert providers == ["groq", "gemini"]
    assert verdicts[0].status == "NOT_MET"
    assert verdicts.review_required and "disagreed" in verdicts.review_reason


def test_invalid_confidence_is_rejected():
    from app.core.exceptions import InvalidLLMResponseError

    group, evidence = item(1)
    payload = entry(1)
    payload["sub_obligations"][0]["confidence"] = 1.5
    with pytest.raises(InvalidLLMResponseError):
        ComplianceJudge(endpoint_pool=pool())._validate_and_convert(payload, group, evidence)


def test_cache_invalidates_query_knowledge_base_model_and_dimension(tmp_path):
    path = tmp_path / "regulation.json"
    path.write_text("first", encoding="utf-8")
    counts = Counter()

    def embed(query):
        counts[query] += 1
        return [1.0, 2.0]

    def cache(model="a", dimension=2):
        return RegulatoryQueryCache(path, tmp_path / "cache", model, dimension)

    assert cache().get_or_embed("query", embed) == [1.0, 2.0]
    cache().get_or_embed("query", embed)
    cache().get_or_embed("different", embed)
    cache("b").get_or_embed("query", embed)
    path.write_text("second", encoding="utf-8")
    cache().get_or_embed("query", embed)
    with pytest.raises(ValueError):
        cache(dimension=3).get_or_embed("query", embed)
    assert counts == {"query": 4, "different": 1}


def test_text_pdf_is_local_and_blank_page_uses_vision_fallback(tmp_path, monkeypatch):
    from reportlab.pdfgen.canvas import Canvas
    from app.ingestion.extractors.pdf_extractor import PDFExtractor

    path = tmp_path / "policy.pdf"
    pdf = Canvas(str(path))
    pdf.drawString(50, 700, "Policy text extracted locally.")
    pdf.showPage()
    pdf.showPage()
    pdf.save()
    calls = []

    def transcribe(self, image):
        calls.append(image[:8])
        return "Synthetic scanned policy text."

    monkeypatch.setattr(PDFExtractor, "_transcribe", transcribe)
    documents = PDFExtractor().extract(path)
    assert [d.metadata["page"] for d in documents] == [1, 2]
    assert "extracted locally" in documents[0].page_content
    assert calls == [b"\x89PNG\r\n\x1a\n"]
