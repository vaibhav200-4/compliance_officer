from types import SimpleNamespace

import pytest


@pytest.fixture
def assessment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test")
    monkeypatch.setenv("PINECONE_API_KEY", "offline-test")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "offline-test")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    from app.compliance.judge import ComplianceJudge

    endpoint = SimpleNamespace(provider="gemini", model="offline", api_key="offline-test")
    pool = SimpleNamespace(
        next_endpoint_for_provider=lambda name: endpoint,
        size=1,
        providers=lambda: {"gemini"},
    )
    judge = ComplianceJudge(endpoint_pool=pool)
    group = SimpleNamespace(article_number=5, group_id="5.1", obligations=[SimpleNamespace(id="5.1.1")])
    evidence = SimpleNamespace(evidence=[
        SimpleNamespace(chunk_id="alpha:0", text="We retain records for\n 30 days."),
        SimpleNamespace(chunk_id="alpha:1", text="We encrypt stored records."),
    ])
    monkeypatch.setattr(judge, "_build_prompt", lambda **kwargs: "offline prompt")
    return judge, group, evidence


def response(status, citations):
    return {"sub_obligations": [{
        "id": "5.1.1", "status": status, "confidence": 0.9, "evidence": citations,
    }]}


@pytest.mark.parametrize("status", ["MET", "PARTIALLY_MET", "NOT_MET", "CONFLICTING", "NOT_APPLICABLE"])
def test_evidence_dependent_verdict_requires_valid_support(assessment, status):
    from app.core.exceptions import EvidenceValidationError

    judge, group, evidence = assessment
    with pytest.raises(EvidenceValidationError, match="no valid supporting citation"):
        judge._validate_and_convert(response(status, []), group, evidence)


def test_drops_invalid_citations_and_preserves_verbatim_supported_quote(assessment):
    judge, group, evidence = assessment
    citations = [
        {"chunk_id": "unknown", "quote": "We encrypt stored records."},
        {"chunk_id": "alpha:0", "quote": "We encrypt stored records."},
        {"chunk_id": "alpha:0", "quote": "We retain records for... 90 days."},
        {"chunk_id": "alpha:0", "quote": "   "},
        {"chunk_id": "alpha:0", "quote": "We retain records for 30 days."},
    ]
    verdict = judge._validate_and_convert(response("MET", citations), group, evidence)[0]
    assert [(item.chunk_id, item.quote) for item in verdict.evidence] == [
        ("alpha:0", "We retain records for 30 days.")
    ]


def test_real_evidence_shortage_does_not_call_provider(assessment, monkeypatch):
    judge, group, evidence = assessment
    evidence.evidence = []

    def unexpected_call(*args):
        pytest.fail("A provider was called for an empty retrieval result")

    monkeypatch.setattr(judge, "_call_specific_endpoint", unexpected_call)
    verdict = judge.evaluate(group, evidence)[0]
    assert verdict.status == "INSUFFICIENT_EVIDENCE"
    assert verdict.evidence == ()


def test_model_can_report_genuine_insufficient_evidence(assessment, monkeypatch):
    import json

    judge, group, evidence = assessment
    payload = json.dumps(response("INSUFFICIENT_EVIDENCE", []))
    monkeypatch.setattr(judge, "_call_specific_endpoint", lambda *args: payload)
    assert judge.evaluate(group, evidence)[0].status == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("failure", ["endpoint", "parse", "invalid_citation"])
def test_provider_exhaustion_raises_technical_error(assessment, monkeypatch, failure):
    import json
    from app.core.exceptions import EndpointError, EvidenceValidationError, InvalidLLMResponseError

    judge, group, evidence = assessment

    def call_provider(*args):
        if failure == "endpoint":
            raise EndpointError("Offline provider failure")
        if failure == "parse":
            return "malformed JSON"
        return json.dumps(response("MET", [{"chunk_id": "alpha:0", "quote": "Fabricated."}]))

    monkeypatch.setattr(judge, "_call_specific_endpoint", call_provider)
    with pytest.raises(EndpointError, match="No LLM provider returned a valid assessment") as error:
        judge.evaluate(group, evidence)
    expected_cause = {
        "endpoint": EndpointError, "parse": InvalidLLMResponseError, "invalid_citation": EvidenceValidationError,
    }[failure]
    assert isinstance(error.value.__cause__, expected_cause)
