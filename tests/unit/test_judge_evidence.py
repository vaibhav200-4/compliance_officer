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
    from app.compliance.judge import VERDICT_BASES
    return {"sub_obligations": [{
        "id": "5.1.1", "status": status, "confidence": 0.9, "reason": "Test assessment.",
        "evidence": citations, "basis": VERDICT_BASES.get(status), "counter_evidence": [],
        "applicability_evidence": [],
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


def test_evidence_id_reconstructs_exact_span_with_document_provenance(assessment):
    judge, group, _ = assessment
    text = "  We retain  records for 30 days. We encrypt them."
    chunk = SimpleNamespace(
        chunk_id="alpha:0", text=text,
        metadata={"document_id": "alpha", "source": "policy.docx", "section": "Retention", "page": 2},
    )
    evidence = SimpleNamespace(document_id="alpha", evidence=[chunk])
    evidence_id = next(iter(judge._evidence_spans(evidence)))
    verdict = judge._validate_and_convert(response("MET", [evidence_id]), group, evidence, require_ids=True)[0]
    citation = verdict.evidence[0]
    assert citation.quote == text[citation.start_offset:citation.end_offset] == "We retain  records for 30 days."
    assert (citation.document_id, citation.source, citation.section, citation.page) == ("alpha", "policy.docx", "Retention", 2)
    assert citation.evidence_id == evidence_id


@pytest.mark.parametrize("cross_document", [False, True])
def test_rejects_unknown_or_cross_document_evidence_id(assessment, cross_document):
    from app.core.exceptions import EvidenceValidationError

    judge, group, evidence = assessment
    evidence.document_id = "alpha"
    for item in evidence.evidence:
        item.metadata = {"document_id": "beta" if cross_document else "alpha"}
    with pytest.raises(EvidenceValidationError, match="different document" if cross_document else "Unknown"):
        judge._validate_and_convert(response("MET", ["unknown-id"]), group, evidence, require_ids=True)


def test_partial_validation_retries_only_failed_obligation(assessment, monkeypatch):
    import json
    from app.compliance.group_retriever import ComplianceGroup
    from app.integrations.llm_endpoint_pool import LLMEndpoint, LLMEndpointPool

    judge, _, evidence = assessment
    group = ComplianceGroup(5, "5.1", "ALL", "", "", None, (
        SimpleNamespace(id="5.1.1"), SimpleNamespace(id="5.1.2")
    ), (), (), {})
    judge._endpoint_pool = LLMEndpointPool([LLMEndpoint("gemini", "unused", "test", "offline")])
    prompts = []
    monkeypatch.setattr(judge, "_build_prompt", lambda group, **_: ",".join(ob.id for ob in group.obligations))

    def answer(endpoint, prompt, metrics):
        prompts.append(prompt)
        payload = response("INSUFFICIENT_EVIDENCE", [])
        if len(prompts) == 2:
            payload["sub_obligations"][0]["id"] = "5.1.2"
        return json.dumps(payload)

    monkeypatch.setattr(judge, "_call_specific_endpoint", answer)
    result = judge.evaluate(group, evidence)
    assert [v.obligation_id for v in result] == ["5.1.1", "5.1.2"]
    assert [p.splitlines()[0] for p in prompts] == ["5.1.1,5.1.2", "5.1.2"]
    assert judge._endpoint_pool.metrics()["gemini"]["failures"] == 0


def test_job_budget_counts_concurrent_reservations_once(assessment):
    from concurrent.futures import ThreadPoolExecutor
    from app.integrations.llm_endpoint_pool import LLMEndpoint, LLMEndpointPool

    judge, _, _ = assessment
    judge.request_limit = 3
    pool = LLMEndpointPool([LLMEndpoint("gemini", "unused", "test", "offline")])
    reasons = []

    def reserve(_):
        with pool.reserve(set(), 10, 10, on_unavailable=reasons.append, claim=judge._claim_request) as endpoint:
            return endpoint is not None

    with ThreadPoolExecutor(max_workers=6) as executor:
        assert sum(executor.map(reserve, range(8))) == 3
    assert reasons == ["request_budget_exhausted"] * 5
    assert pool.metrics()["gemini"]["requests"] == judge.request_count == 3


@pytest.mark.parametrize("http", [429, None])
def test_provider_transport_categories(assessment, monkeypatch, http):
    import requests
    from app.core.exceptions import EndpointError
    from app.integrations.llm_endpoint_pool import LLMEndpoint, LLMEndpointPool

    judge, group, evidence = assessment
    judge._endpoint_pool = LLMEndpointPool([LLMEndpoint("gemini", "unused", "test", "offline")])

    def post(*args, **kwargs):
        if http is None:
            raise requests.exceptions.Timeout("simulated timeout")
        return SimpleNamespace(status_code=http, headers={"Retry-After": "47"})

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(EndpointError) as failure:
        judge.evaluate(group, evidence)
    assert failure.value.categories[0] == ("rate_limit_or_quota" if http else "provider_timeout")
    assert judge._endpoint_pool.metrics()["gemini"]["requests"] == 1
    with judge._endpoint_pool.reserve(set(), 10, 10) as endpoint:
        assert endpoint is None


def test_nexora_like_omission_cannot_be_reported_as_violation(assessment):
    from app.core.exceptions import EvidenceValidationError

    judge, group, evidence = assessment
    reference = next(iter(judge._evidence_spans(evidence)))
    verdict = response("NOT_MET", [reference])
    verdict["sub_obligations"][0]["basis"] = "unresolved"
    with pytest.raises(EvidenceValidationError, match="Evidence basis"):
        judge._validate_and_convert(verdict, group, evidence, require_ids=True)


def test_conditional_verdict_needs_applicability_citation(assessment):
    from app.core.exceptions import EvidenceValidationError

    judge, group, evidence = assessment
    group.obligations[0].applicability_condition = "Applies only when consent is relied on."
    reference = next(iter(judge._evidence_spans(evidence)))
    payload = response("MET", [reference])
    with pytest.raises(EvidenceValidationError, match="Applicability evidence"):
        judge._validate_and_convert(payload, group, evidence, require_ids=True)
    payload["sub_obligations"][0]["applicability_evidence"] = [reference]
    verdict = judge._validate_and_convert(payload, group, evidence, require_ids=True)[0]
    assert verdict.applicability_evidence_ids == (reference,)
    assert len(verdict.evidence) == 1


@pytest.mark.parametrize("status", ["PARTIALLY_MET", "CONFLICTING"])
def test_mixed_verdict_needs_distinct_evidence_roles(assessment, status):
    from app.core.exceptions import EvidenceValidationError

    judge, group, evidence = assessment
    first, second = tuple(judge._evidence_spans(evidence))[:2]
    payload = response(status, [first])
    for counter in ([], [first]):
        payload["sub_obligations"][0]["counter_evidence"] = counter
        with pytest.raises(EvidenceValidationError, match="Distinct supporting and contrary"):
            judge._validate_and_convert(payload, group, evidence, require_ids=True)
    payload["sub_obligations"][0]["counter_evidence"] = [second]
    verdict = judge._validate_and_convert(payload, group, evidence, require_ids=True)[0]
    assert verdict.counter_evidence_ids == (second,)


def test_budget_preserves_first_request_slots_and_defers_independent_review(assessment, monkeypatch):
    from app.compliance.judge import EvaluationMetrics, VerdictList
    from app.compliance.verdicts import SubObligationVerdict

    judge, group, evidence = assessment
    judge.request_limit = 4
    judge.recheck_high_risk = True
    keys = [(5, f"5.{i}") for i in range(1, 4)]
    judge.plan_groups(keys)
    assert judge._claim_request({keys[0]})
    assert judge._claim_request({keys[0]})
    assert not judge._claim_request({keys[0]})
    verdicts = VerdictList([SubObligationVerdict("5.1.1", "NOT_MET", "Statement.", (), 0.9)],
                           metrics=EvaluationMetrics(provider="gemini"))
    monkeypatch.setattr(judge, "_evaluate_single", lambda *a, **kw: pytest.fail("Unnecessary review call"))
    assert judge._review(group, evidence, verdicts).review_required
    assert judge._claim_request({keys[1]})
    assert judge._claim_request({keys[2]})
    assert judge.request_count == 4


def test_checkpoint_resumes_only_valid_proof_for_pending_group(assessment):
    from dataclasses import asdict
    from app.compliance.group_retriever import ComplianceGroup

    judge, _, evidence = assessment
    first_obligation = SimpleNamespace(id="5.1.1")
    group = ComplianceGroup(5, "5.1", "ALL", "", "", None, (
        first_obligation, SimpleNamespace(id="5.1.2"),
    ), (), (), {})
    single = ComplianceGroup(5, "5.1", "SINGLE", "", "", None, (first_obligation,), (), (), {})
    reference = next(iter(judge._evidence_spans(evidence)))
    verdict = judge._validate_and_convert(response("MET", [reference]), single, evidence, require_ids=True)[0]
    persisted = asdict(verdict)
    persisted["evidence"] = list(persisted["evidence"])
    for name in ("supporting_evidence_ids", "counter_evidence_ids", "applicability_evidence_ids"):
        persisted[name] = list(persisted[name])
    judge.plan_groups([(5, "5.1")], {(5, "5.1"): [persisted]})
    assert judge._resumed_obligations(group, evidence) == {"5.1.1": verdict}
    persisted["evidence"][0]["quote"] = "Unverified changed text"
    assert judge._resumed_obligations(group, evidence) == {}


def test_violation_cannot_describe_its_own_proof_as_missing(assessment):
    from app.core.exceptions import EvidenceValidationError

    judge, group, evidence = assessment
    reference = next(iter(judge._evidence_spans(evidence)))
    payload = response("NOT_MET", [reference])
    payload["sub_obligations"][0]["reason"] = "No evidence describes how consent is recorded."
    with pytest.raises(EvidenceValidationError, match="gap in evidence"):
        judge._validate_and_convert(payload, group, evidence, require_ids=True)
    payload["sub_obligations"][0]["reason"] = "The policy expressly says consent records are discarded."
    assert judge._validate_and_convert(payload, group, evidence, require_ids=True)[0].status == "NOT_MET"
