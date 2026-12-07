"""Deduplicate repeated evidence from the same source and diversify ordering."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .evidence import Evidence, EvidenceCollection


@dataclass(frozen=True, slots=True)
class EvidenceOrderingReport:
    """Audit report describing deduplication and source balancing."""

    input_evidence_ids: tuple[str, ...]
    retained_evidence_ids: tuple[str, ...]
    deduplicated_evidence_ids: tuple[str, ...]
    source_count: int

    def __post_init__(self) -> None:
        for name in (
            "input_evidence_ids",
            "retained_evidence_ids",
            "deduplicated_evidence_ids",
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise TypeError(f"{name} must be a tuple")
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"{name} must contain non-empty strings")

        if (
            isinstance(self.source_count, bool)
            or not isinstance(self.source_count, int)
            or self.source_count < 0
        ):
            raise ValueError("source_count must be a non-negative integer")

        input_ids = set(self.input_evidence_ids)
        retained_ids = set(self.retained_evidence_ids)
        deduplicated_ids = set(self.deduplicated_evidence_ids)
        if len(input_ids) != len(self.input_evidence_ids):
            raise ValueError("input_evidence_ids must be unique")
        if len(retained_ids) != len(self.retained_evidence_ids):
            raise ValueError("retained_evidence_ids must be unique")
        if len(deduplicated_ids) != len(self.deduplicated_evidence_ids):
            raise ValueError("deduplicated_evidence_ids must be unique")
        if retained_ids & deduplicated_ids or retained_ids | deduplicated_ids != input_ids:
            raise ValueError("retained and deduplicated IDs must partition input IDs")
        if self.source_count > len(retained_ids):
            raise ValueError("source_count cannot exceed retained evidence count")


@dataclass(frozen=True, slots=True)
class EvidenceOrderingResult:
    """Ordered evidence and the audit report explaining the transformation."""

    evidence: EvidenceCollection
    report: EvidenceOrderingReport

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, EvidenceCollection):
            raise TypeError("evidence must be an EvidenceCollection")
        if not isinstance(self.report, EvidenceOrderingReport):
            raise TypeError("report must be an EvidenceOrderingReport")
        result_ids = tuple(item.evidence_id for item in self.evidence.items)
        if result_ids != self.report.retained_evidence_ids:
            raise ValueError("report retained IDs must match ordered evidence")


class EvidenceOrderer:
    """Deduplicate exact same-source passages and round-robin source groups.

    The source locator is the source identity when present; otherwise ``doc_id``
    is used as a stable fallback. Only exact repeated text from the same source
    is removed. Identical content from different sources remains available as
    independent corroboration, and distinct passages from one source are kept.

    Source groups are visited in order of their first appearance in the ranked
    input. Items within each group retain their original retrieval-rank order.
    """

    @staticmethod
    def _source_key(item: Evidence) -> tuple[str, str]:
        if item.source is not None:
            return ("source", item.source)
        return ("doc_id", item.doc_id)

    def order(self, evidence: EvidenceCollection) -> EvidenceOrderingResult:
        """Return deduplicated, source-balanced evidence without mutating input."""
        if not isinstance(evidence, EvidenceCollection):
            raise TypeError("evidence must be an EvidenceCollection")

        ranked = tuple(sorted(evidence.items, key=lambda item: item.rank))
        seen_content: set[tuple[tuple[str, str], str, str]] = set()
        deduplicated: list[Evidence] = []
        groups: dict[tuple[str, str], deque[Evidence]] = {}

        for item in ranked:
            source_key = self._source_key(item)
            # Include exact text as well as its digest: identity is exact content,
            # not merely a cryptographic-hash match.
            dedup_key = (source_key, item.content_sha256, item.text)
            if dedup_key in seen_content:
                deduplicated.append(item)
                continue
            seen_content.add(dedup_key)
            groups.setdefault(source_key, deque()).append(item)

        # Round-robin in O(n), with stable source priority from first retrieval.
        source_queue = deque(groups)
        ordered: list[Evidence] = []
        while source_queue:
            source_key = source_queue.popleft()
            source_items = groups[source_key]
            ordered.append(source_items.popleft())
            if source_items:
                source_queue.append(source_key)

        ordered_ids = tuple(item.evidence_id for item in ordered)
        report = EvidenceOrderingReport(
            input_evidence_ids=tuple(item.evidence_id for item in ranked),
            retained_evidence_ids=ordered_ids,
            deduplicated_evidence_ids=tuple(
                item.evidence_id for item in deduplicated
            ),
            source_count=len(groups),
        )
        return EvidenceOrderingResult(
            evidence=EvidenceCollection(tuple(ordered)),
            report=report,
        )
