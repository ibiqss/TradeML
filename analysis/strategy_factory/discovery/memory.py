# -*- coding: utf-8 -*-
"""Append-only research memory for the quarantined discovery lane.

Memory is deliberately separate from ``live_trading/core/runtime_store.py``.
It stores evidence-linked research claims and review outcomes, never runtime
state, orders, credentials, or active strategy configuration.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


MEMORY_SCHEMA_VERSION = "discovery_memory_v1"
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_SAFE_OPERATION_TOKENS = re.compile(
    r"(?:place_order|change_leverage|activate_strategy|write_live_config|api[_ -]?key|secret)",
    re.IGNORECASE,
)
_ALLOWED_KINDS = frozenset({"hypothesis", "outcome", "lesson", "negative_evidence", "constraint"})
_ALLOWED_STATUSES = frozenset({"PROPOSED", "ACCEPTED", "REJECTED"})


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _parse_as_of(value: str) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class MemoryCandidate:
    """One evidence-linked claim proposed for durable research memory."""

    kind: str
    subject: str
    statement: str
    evidence_refs: tuple[str, ...]
    as_of: str
    confidence: float
    source_hashes: tuple[str, ...] = ()
    status: str = "PROPOSED"
    supersedes_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    memory_id: str = ""

    def with_id(self) -> "MemoryCandidate":
        if self.memory_id:
            return self
        payload = {
            "kind": self.kind,
            "subject": self.subject,
            "statement": self.statement,
            "evidence_refs": list(self.evidence_refs),
            "as_of": self.as_of,
            "confidence": self.confidence,
            "source_hashes": list(self.source_hashes),
            "supersedes_id": self.supersedes_id,
            "metadata": dict(self.metadata),
        }
        return MemoryCandidate(
            kind=self.kind,
            subject=self.subject,
            statement=self.statement,
            evidence_refs=self.evidence_refs,
            as_of=self.as_of,
            confidence=self.confidence,
            source_hashes=self.source_hashes,
            status=self.status,
            supersedes_id=self.supersedes_id,
            metadata=dict(self.metadata),
            memory_id=f"mem_{payload_sha256(payload)[:24]}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "memory_id": self.memory_id,
            "kind": self.kind,
            "subject": self.subject,
            "statement": self.statement,
            "evidence_refs": list(self.evidence_refs),
            "as_of": self.as_of,
            "confidence": float(self.confidence),
            "source_hashes": list(self.source_hashes),
            "status": self.status,
            "supersedes_id": self.supersedes_id,
            "metadata": dict(self.metadata),
        }


def validate_memory_candidate(candidate: MemoryCandidate, *, now: datetime | None = None) -> tuple[str, ...]:
    """Fail closed on ungrounded, future-dated, or operational memory."""

    errors: list[str] = []
    if candidate.kind not in _ALLOWED_KINDS:
        errors.append("memory_kind_not_allowed")
    if not str(candidate.subject).strip():
        errors.append("memory_subject_missing")
    if not str(candidate.statement).strip():
        errors.append("memory_statement_missing")
    if candidate.kind != "constraint" and not candidate.evidence_refs:
        errors.append("memory_evidence_refs_required")
    if any(not str(item).strip() for item in candidate.evidence_refs):
        errors.append("memory_evidence_ref_empty")
    if any(not _SHA256.fullmatch(str(item)) for item in candidate.source_hashes):
        errors.append("memory_source_hash_invalid")
    if not 0.0 <= float(candidate.confidence) <= 1.0:
        errors.append("memory_confidence_out_of_range")
    parsed = _parse_as_of(candidate.as_of)
    if parsed is None:
        errors.append("memory_as_of_invalid")
    else:
        reference = now or datetime.now(timezone.utc)
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        if parsed > reference.astimezone(timezone.utc):
            errors.append("memory_as_of_in_future")
    if candidate.status not in _ALLOWED_STATUSES:
        errors.append("memory_status_not_allowed")
    if _SAFE_OPERATION_TOKENS.search(candidate.statement):
        errors.append("memory_contains_operational_secret_or_execution_token")
    return tuple(dict.fromkeys(errors))


class ResearchMemoryStore:
    """Small SQLite memory backend with create-only rows and deterministic IDs."""

    def __init__(self, path: str | Path = "analysis/agent_memory.sqlite3") -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._create_schema()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "ResearchMemoryStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _create_schema(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_items (
                memory_id TEXT PRIMARY KEY,
                schema_version TEXT NOT NULL,
                kind TEXT NOT NULL,
                subject TEXT NOT NULL,
                statement TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                source_hashes_json TEXT NOT NULL,
                as_of TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                supersedes_id TEXT,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE
            );
            CREATE INDEX IF NOT EXISTS idx_memory_subject ON memory_items(subject);
            CREATE INDEX IF NOT EXISTS idx_memory_status ON memory_items(status);
            CREATE INDEX IF NOT EXISTS idx_memory_as_of ON memory_items(as_of);

            CREATE TABLE IF NOT EXISTS cycle_reviews (
                review_id TEXT PRIMARY KEY,
                schema_version TEXT NOT NULL,
                cycle_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                next_actions_json TEXT NOT NULL,
                report_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_cycle_reviews_cycle ON cycle_reviews(cycle_id);
            """
        )
        self._connection.commit()

    def record_memory(self, candidate: MemoryCandidate) -> str:
        item = candidate.with_id()
        errors = validate_memory_candidate(item)
        if errors:
            raise ValueError("invalid memory candidate: " + ",".join(errors))
        content_hash = payload_sha256(item.to_dict())
        self._connection.execute(
            """
            INSERT OR IGNORE INTO memory_items (
                memory_id, schema_version, kind, subject, statement,
                evidence_refs_json, source_hashes_json, as_of, confidence,
                status, supersedes_id, metadata_json, created_at, content_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.memory_id,
                MEMORY_SCHEMA_VERSION,
                item.kind,
                item.subject,
                item.statement,
                _canonical_json(list(item.evidence_refs)),
                _canonical_json(list(item.source_hashes)),
                item.as_of,
                float(item.confidence),
                item.status,
                item.supersedes_id,
                _canonical_json(dict(item.metadata)),
                utc_now(),
                content_hash,
            ),
        )
        self._connection.commit()
        return item.memory_id

    def record_many(self, candidates: Iterable[MemoryCandidate]) -> list[str]:
        return [self.record_memory(candidate) for candidate in candidates]

    def record_cycle_review(
        self,
        *,
        cycle_id: str,
        decision: str,
        reason: str,
        evidence_refs: Iterable[str],
        next_actions: Iterable[str],
        report_hash: str,
    ) -> str:
        if not cycle_id.strip() or not reason.strip() or not _SHA256.fullmatch(report_hash):
            raise ValueError("invalid cycle review metadata")
        review_id = f"review_{uuid.uuid4().hex}"
        self._connection.execute(
            """
            INSERT INTO cycle_reviews (
                review_id, schema_version, cycle_id, decision, reason,
                evidence_refs_json, next_actions_json, report_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                MEMORY_SCHEMA_VERSION,
                cycle_id,
                decision,
                reason,
                _canonical_json(list(evidence_refs)),
                _canonical_json(list(next_actions)),
                report_hash,
                utc_now(),
            ),
        )
        self._connection.commit()
        return review_id

    def recall(
        self,
        query: str = "",
        *,
        subject: str | None = None,
        kinds: Iterable[str] = (),
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return recent evidence-linked memory; ranking is deterministic keyword overlap."""

        limit = max(1, min(int(limit), 100))
        rows = self._connection.execute(
            "SELECT * FROM memory_items WHERE status IN ('PROPOSED', 'ACCEPTED') ORDER BY as_of DESC, created_at DESC LIMIT 500"
        ).fetchall()
        wanted_kinds = {str(item) for item in kinds}
        tokens = {token.lower() for token in re.findall(r"[A-Za-z0-9_]+", query) if len(token) >= 3}
        ranked: list[tuple[int, sqlite3.Row]] = []
        for row in rows:
            if subject and subject.lower() not in str(row["subject"]).lower():
                continue
            if wanted_kinds and row["kind"] not in wanted_kinds:
                continue
            haystack = f"{row['subject']} {row['statement']}".lower()
            score = sum(1 for token in tokens if token in haystack)
            ranked.append((score, row))
        ranked.sort(key=lambda item: (str(item[1]["as_of"]), str(item[1]["created_at"])), reverse=True)
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [self._row_to_dict(row) for _score, row in ranked[:limit]]

    def recent_reviews(self, *, limit: int = 10) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM cycle_reviews ORDER BY created_at DESC LIMIT ?", (max(1, min(int(limit), 100)),)
        ).fetchall()
        return [
            {
                "review_id": row["review_id"],
                "schema_version": row["schema_version"],
                "cycle_id": row["cycle_id"],
                "decision": row["decision"],
                "reason": row["reason"],
                "evidence_refs": json.loads(row["evidence_refs_json"]),
                "next_actions": json.loads(row["next_actions_json"]),
                "report_hash": row["report_hash"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "memory_id": row["memory_id"],
            "schema_version": row["schema_version"],
            "kind": row["kind"],
            "subject": row["subject"],
            "statement": row["statement"],
            "evidence_refs": json.loads(row["evidence_refs_json"]),
            "source_hashes": json.loads(row["source_hashes_json"]),
            "as_of": row["as_of"],
            "confidence": float(row["confidence"]),
            "status": row["status"],
            "supersedes_id": row["supersedes_id"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }
