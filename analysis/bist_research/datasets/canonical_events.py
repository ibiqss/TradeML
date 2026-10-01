"""Canonical KAP event construction with source lineage and timing metadata."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from analysis.bist_research import SCHEMA_VERSION
from analysis.bist_research.calendar.xist import map_publication_to_session


EVENT_TYPES = frozenset(
    {
        "financial_results",
        "guidance",
        "contract_tender",
        "investment_capacity",
        "buyback",
        "dividend",
        "capital_action",
        "insider_share_transaction",
        "financing_rating",
        "regulatory_legal",
        "trading_status",
        "spk_bulletin",
        "other_material_event",
    }
)
LANGUAGES = frozenset({"tr", "en", "mixed", "unknown"})
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,12}$")


def _iso_utc(value: str | pd.Timestamp | datetime) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("event timestamps must include a timezone")
    return stamp.tz_convert("UTC").isoformat()


def normalize_bist_symbol(symbol: str) -> str:
    normalized = symbol.strip().upper()
    if normalized.endswith(".E"):
        normalized = normalized[:-2]
    if not SYMBOL_RE.fullmatch(normalized):
        raise ValueError(f"invalid BIST symbol: {symbol!r}")
    return normalized


def build_kap_event(
    *,
    document_id: str,
    event_type: str,
    security_id: str,
    symbol: str,
    published_at: str | pd.Timestamp | datetime,
    content_sha256: str,
    disclosure_type: str,
    subject: str,
    summary: str | None = None,
    received_at: str | pd.Timestamp | datetime | None = None,
    ingested_at: str | pd.Timestamp | datetime | None = None,
    source_url: str | None = None,
    event_id: str | None = None,
    event_version: int = 1,
    is_update: bool = False,
    is_correction: bool = False,
    previous_document_id: str | None = None,
    original_language: str = "tr",
    attachment_count: int = 0,
    extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one canonical record from already-acquired KAP source material."""

    if event_type not in EVENT_TYPES:
        raise ValueError(f"unsupported event_type: {event_type}")
    if original_language not in LANGUAGES:
        raise ValueError(f"unsupported original_language: {original_language}")
    if event_version < 1:
        raise ValueError("event_version must be >= 1")
    if attachment_count < 0:
        raise ValueError("attachment_count must be >= 0")
    if not document_id.strip() or not security_id.strip():
        raise ValueError("document_id and security_id are required")
    if not disclosure_type.strip() or not subject.strip():
        raise ValueError("disclosure_type and subject are required")
    if not SHA256_RE.fullmatch(content_sha256):
        raise ValueError("content_sha256 must be a lowercase SHA-256 digest")

    published_iso = _iso_utc(published_at)
    received_iso = _iso_utc(received_at or published_at)
    ingested_iso = _iso_utc(ingested_at or datetime.now(timezone.utc))
    timing = map_publication_to_session(published_iso)

    payload: dict[str, Any] = {
        "disclosure_type": disclosure_type.strip(),
        "subject": subject.strip(),
        "summary": summary.strip() if isinstance(summary, str) else None,
        "timing_bucket": timing.timing_bucket,
        "is_update": bool(is_update),
        "is_correction": bool(is_correction),
        "previous_document_id": previous_document_id,
        "original_language": original_language,
        "attachment_count": int(attachment_count),
        "timing_mapping_rule": timing.mapping_rule,
        "deferred_to_next_session": timing.deferred_to_next_session,
    }
    if extra_payload:
        reserved = set(payload).intersection(extra_payload)
        if reserved:
            raise ValueError(f"extra_payload cannot overwrite reserved fields: {sorted(reserved)}")
        payload.update(extra_payload)

    record = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id or f"kap:{document_id.strip()}",
        "event_version": event_version,
        "event_type": event_type,
        "security_id": security_id.strip(),
        "symbol_as_of_event": normalize_bist_symbol(symbol),
        "published_at_utc": published_iso,
        "received_at_utc": received_iso,
        "ingested_at_utc": ingested_iso,
        "effective_session_date": timing.effective_session_date,
        "decision_at_utc": timing.decision_at_utc,
        "earliest_fill_at_utc": timing.earliest_fill_at_utc,
        "source": {
            "provider": "KAP",
            "document_id": document_id.strip(),
            "source_url": source_url or f"https://www.kap.org.tr/tr/Bildirim/{document_id.strip()}",
            "content_sha256": content_sha256,
        },
        "payload": payload,
    }
    errors = validate_event_record(record)
    if errors:
        raise ValueError("invalid canonical event: " + "; ".join(errors))
    return record


def validate_event_record(record: dict[str, Any]) -> list[str]:
    """Return compact contract errors without requiring jsonschema at runtime."""

    errors: list[str] = []
    required = {
        "schema_version",
        "event_id",
        "event_version",
        "event_type",
        "security_id",
        "symbol_as_of_event",
        "published_at_utc",
        "received_at_utc",
        "ingested_at_utc",
        "effective_session_date",
        "decision_at_utc",
        "earliest_fill_at_utc",
        "source",
        "payload",
    }
    missing = sorted(required.difference(record))
    if missing:
        return [f"missing fields: {missing}"]
    if record["schema_version"] != SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    if record["event_type"] not in EVENT_TYPES:
        errors.append("unsupported event_type")
    if not isinstance(record["event_version"], int) or record["event_version"] < 1:
        errors.append("event_version must be a positive integer")
    if not SYMBOL_RE.fullmatch(str(record["symbol_as_of_event"])):
        errors.append("invalid symbol_as_of_event")

    source = record.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        if source.get("provider") != "KAP":
            errors.append("source.provider must be KAP")
        if not SHA256_RE.fullmatch(str(source.get("content_sha256", ""))):
            errors.append("invalid source.content_sha256")
        if not str(source.get("source_url", "")).startswith(
            ("https://kap.org.tr/", "https://www.kap.org.tr/")
        ):
            errors.append("source_url must point to kap.org.tr")

    try:
        published = pd.Timestamp(record["published_at_utc"])
        received = pd.Timestamp(record["received_at_utc"])
        ingested = pd.Timestamp(record["ingested_at_utc"])
        decision = pd.Timestamp(record["decision_at_utc"])
        fill = pd.Timestamp(record["earliest_fill_at_utc"])
        stamps = (published, received, ingested, decision, fill)
        if any(stamp.tzinfo is None for stamp in stamps):
            errors.append("all event timestamps must include timezone information")
        elif not (published <= received <= ingested):
            errors.append("timestamp lineage must satisfy published <= received <= ingested")
        if decision <= published:
            errors.append("decision must be strictly after publication")
        if fill < decision:
            errors.append("earliest fill cannot precede decision")
    except (TypeError, ValueError):
        errors.append("invalid event timestamp")

    payload = record.get("payload")
    if not isinstance(payload, dict):
        errors.append("payload must be an object")
    else:
        if payload.get("timing_mapping_rule") != "FIRST_CLOSED_BAR_STRICTLY_AFTER_PUBLICATION_V1":
            errors.append("unsupported timing mapping rule")
        if payload.get("original_language") not in LANGUAGES:
            errors.append("unsupported original_language")
        if not isinstance(payload.get("attachment_count"), int) or payload.get("attachment_count", -1) < 0:
            errors.append("attachment_count must be a non-negative integer")
    return errors

