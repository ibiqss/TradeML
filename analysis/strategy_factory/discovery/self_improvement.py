# -*- coding: utf-8 -*-
"""Evidence-driven self-improvement for the discovery lane.

This is a bounded learning loop, not autonomous code mutation.  It converts
research outcomes into durable lessons and one directional review.  The next
agent run can read those records, but it cannot change the evaluator, gates,
holdout policy, or live configuration through this module.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from analysis.strategy_factory.discovery.memory import (
    MemoryCandidate,
    ResearchMemoryStore,
    payload_sha256,
    utc_now,
)


_DIRECTIONAL_DECISIONS = frozenset({"NARROW", "PIVOT", "PAUSE_FOR_DATA", "KILL", "CONTINUE"})


@dataclass(frozen=True)
class CycleReview:
    cycle_id: str
    decision: str
    reason: str
    next_actions: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    report_hash: str
    memory_candidates: tuple[MemoryCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "discovery_cycle_review_v1",
            "cycle_id": self.cycle_id,
            "decision": self.decision,
            "reason": self.reason,
            "next_actions": list(self.next_actions),
            "evidence_refs": list(self.evidence_refs),
            "report_hash": self.report_hash,
            "memory_candidates": [item.with_id().to_dict() for item in self.memory_candidates],
        }


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _report_as_of(report: Mapping[str, Any]) -> str:
    for key in ("as_of", "generated_at", "generated_at_utc"):
        value = report.get(key)
        if not value:
            continue
        raw = str(value)
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return utc_now()


def _status_from_report(report: Mapping[str, Any]) -> tuple[str, str]:
    incubation = _as_mapping(report.get("incubation_state"))
    cycle_status = _as_mapping(report.get("cycle_status"))
    state = str(incubation.get("state") or cycle_status.get("state") or "").upper()
    action = str(incubation.get("action") or cycle_status.get("action") or "").upper()
    reason = str(incubation.get("reason") or cycle_status.get("reason") or "").strip()
    if "KILL" in state or action.startswith("ARCHIVE") or action.startswith("KILL"):
        return "KILL", reason or "The frozen research cycle produced a kill/archive state."
    if "MISSING" in state or "INSUFFICIENT" in state or "PAUSE" in action:
        return "PAUSE_FOR_DATA", reason or "The cycle lacks enough evidence for a directional conclusion."
    if "RESEARCH_MORE" in state or "NEXT_VALIDATION" in state or "ACCUMULATE" in action:
        return "CONTINUE", reason or "The cycle remains research-only and needs the next fixed validation layer."

    summary = _as_mapping(report.get("summary"))
    passed = summary.get("passed")
    killed = summary.get("killed")
    if isinstance(killed, list) and killed and not passed:
        return "KILL", "All evaluated mechanisms were killed by the fixed discovery gates."
    if isinstance(passed, list) and passed:
        return "CONTINUE", "At least one mechanism survived the current fixed discovery gates."
    return "NARROW", "The report does not contain enough positive evidence for a broader discovery direction."


def _result_rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    for key in ("results", "validation_runs", "candidate_results"):
        value = report.get(key)
        if isinstance(value, list):
            return [_as_mapping(item) for item in value]
    return []


def _candidate_from_result(
    row: Mapping[str, Any],
    *,
    evidence_refs: tuple[str, ...],
    as_of: str,
    cycle_id: str,
) -> MemoryCandidate | None:
    name = str(row.get("name") or row.get("blueprint_id") or row.get("symbol") or "unknown_candidate").strip()
    decision = str(row.get("decision") or row.get("status") or "").upper()
    failed = row.get("failed") or row.get("failed_gates") or row.get("errors") or []
    if not isinstance(failed, list):
        failed = [str(failed)] if failed else []
    if not failed and decision not in {"KILL", "KILLED", "REJECTED", "FAIL", "FAILED"}:
        return None
    failure_text = ", ".join(str(item) for item in failed) or "fixed gate rejection"
    return MemoryCandidate(
        kind="negative_evidence",
        subject=f"candidate:{name}",
        statement=f"Cycle {cycle_id} rejected or killed {name}; failed checks: {failure_text}.",
        evidence_refs=evidence_refs,
        as_of=as_of,
        confidence=0.92,
        metadata={"cycle_id": cycle_id, "decision": decision, "failed_checks": failed},
    )


def derive_cycle_review(
    report: Mapping[str, Any],
    *,
    cycle_id: str,
    evidence_refs: Iterable[str] = (),
    as_of: str | None = None,
) -> CycleReview:
    """Derive one bounded directional review and evidence-linked lessons."""

    if not isinstance(report, Mapping):
        raise TypeError("research report must be a mapping")
    report_payload = json.loads(json.dumps(dict(report), ensure_ascii=False, default=str))
    report_hash = hashlib.sha256(
        json.dumps(report_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    refs = tuple(dict.fromkeys([str(item) for item in evidence_refs if str(item).strip()] + [f"report:{report_hash}"]))
    decision, reason = _status_from_report(report)
    if decision not in _DIRECTIONAL_DECISIONS:
        raise ValueError(f"unsupported self-improvement decision: {decision}")
    timestamp = as_of or _report_as_of(report)
    subject = str(report.get("blueprint_id") or report.get("report") or "discovery_cycle")
    rows = _result_rows(report)
    candidates: list[MemoryCandidate] = []
    for row in rows:
        item = _candidate_from_result(row, evidence_refs=refs, as_of=timestamp, cycle_id=cycle_id)
        if item is not None:
            candidates.append(item)
    candidates.append(
        MemoryCandidate(
            kind="outcome",
            subject=f"cycle:{cycle_id}",
            statement=f"Discovery cycle {cycle_id} concluded {decision}: {reason}",
            evidence_refs=refs,
            as_of=timestamp,
            confidence=0.88,
            metadata={"report": subject, "decision": decision},
        )
    )

    next_actions = {
        "KILL": ("Do not resurrect the same mechanism under a renamed proposal.", "Require a materially different mechanism or new evidence."),
        "PAUSE_FOR_DATA": ("Accumulate the missing fixed-snapshot evidence.", "Do not widen the campaign budget or tune thresholds to force a sample."),
        "CONTINUE": ("Run only the next authorized validation layer.", "Keep the surviving mechanism research-only until canonical gates pass."),
        "NARROW": ("Reduce the next proposal batch to one materially distinct mechanism.", "Run an explicit contrarian and negative-evidence review first."),
        "PIVOT": ("Record the new mechanism boundary before proposing again.",),
    }[decision]
    return CycleReview(
        cycle_id=cycle_id,
        decision=decision,
        reason=reason,
        next_actions=tuple(next_actions),
        evidence_refs=refs,
        report_hash=report_hash,
        memory_candidates=tuple(candidates),
    )


def persist_cycle_review(review: CycleReview, store: ResearchMemoryStore) -> dict[str, Any]:
    """Persist the review and its claims without mutating prior records."""

    memory_ids = store.record_many(review.memory_candidates)
    review_id = store.record_cycle_review(
        cycle_id=review.cycle_id,
        decision=review.decision,
        reason=review.reason,
        evidence_refs=review.evidence_refs,
        next_actions=review.next_actions,
        report_hash=review.report_hash,
    )
    return {"review_id": review_id, "memory_ids": memory_ids, "review": review.to_dict()}
