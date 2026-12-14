from __future__ import annotations

from dataclasses import dataclass
from typing import Any


VALID_STATUSES = {
    "MET",
    "PARTIALLY_MET",
    "NOT_MET",
    "CONFLICTING",
    "INSUFFICIENT_EVIDENCE",
    "NOT_APPLICABLE",
}


@dataclass(frozen=True)
class EvidenceReference:
    chunk_id: str
    quote: str
    page: int | None = None
    section: str | None = None
    document_id: str | None = None
    source: str | None = None
    evidence_id: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None


@dataclass(frozen=True)
class SubObligationVerdict:
    obligation_id: str
    status: str
    reason: str
    evidence: tuple[EvidenceReference, ...]
    confidence: float
    basis: str | None = None
    supporting_evidence_ids: tuple[str, ...] = ()
    applicability_evidence_ids: tuple[str, ...] = ()
    counter_evidence_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status: {self.status}"
            )

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )
