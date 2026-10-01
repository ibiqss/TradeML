# -*- coding: utf-8 -*-
"""Shared contracts and lineage helpers for strategy research artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


REPORT_SCHEMAS: dict[str, dict[str, Any]] = {
    "mechanism_review_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "reviews",
        )
    },
    "mechanism_diagnostics_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "diagnostics",
        )
    },
    "strategy_workbench_1h_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "evaluations",
        )
    },
    "strategy_blueprint_validation_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "blueprint",
            "execution",
        )
    },
    "edge_incubation_monitor_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "blueprint_id",
            "incubation_state",
        )
    },
    "edge_incubation_cycle_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "blueprint_id",
            "cycle_status",
        )
    },
    "research_refresh_cycle_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "refresh_status",
            "incubation_cycle",
        )
    },
    "backtest_discipline_audit_v1": {
        "required": (
            "schema_version",
            "report",
            "symbol",
            "timeframe",
            "research_only",
            "live_promotion",
            "strategy_candidate_generation",
            "overall_status",
        )
    },
    "negative_evidence_v1": {
        "required": ("schema_version", "negative_evidence")
    },
}


def file_sha256(path: str | Path) -> str:
    item = Path(path)
    digest = hashlib.sha256()
    with item.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_payload_sha256(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def artifact_sha256(path: str | Path | None) -> str | None:
    if path is None:
        return None
    item = Path(path)
    if not item.exists() or not item.is_file():
        return None
    return file_sha256(item)


def mechanism_artifact_hash(mechanism: dict[str, Any]) -> str | None:
    source = mechanism.get("_source_path")
    return artifact_sha256(source)


def load_json_report(path: str | Path) -> dict[str, Any] | None:
    item = Path(path)
    if not item.exists():
        return None
    try:
        payload = json.loads(item.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def validate_report_contract(
    report: dict[str, Any] | None,
    expected_schema: str,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> tuple[bool, str]:
    if not isinstance(report, dict):
        return False, "REPORT_MISSING_OR_INVALID_JSON"
    if report.get("schema_version") != expected_schema:
        return False, "REPORT_SCHEMA_VERSION_MISMATCH"
    schema = REPORT_SCHEMAS.get(expected_schema, {})
    missing = [field for field in schema.get("required", ()) if field not in report]
    if missing:
        return False, f"REPORT_MISSING_REQUIRED_FIELDS:{','.join(missing)}"
    if report.get("research_only") is not True:
        return False, "REPORT_NOT_RESEARCH_ONLY"
    if report.get("live_promotion") is not False:
        return False, "REPORT_LIVE_PROMOTION_NOT_FALSE"
    if report.get("strategy_candidate_generation") is not False:
        return False, "REPORT_STRATEGY_CANDIDATE_GENERATION_NOT_FALSE"
    if symbol and str(report.get("symbol", "")).upper() != symbol.upper():
        return False, "REPORT_SYMBOL_MISMATCH"
    if timeframe and str(report.get("timeframe", "")) != timeframe:
        return False, "REPORT_TIMEFRAME_MISMATCH"
    return True, "REPORT_CONTRACT_OK"


def active_mechanism_hashes(mechanisms: list[dict[str, Any]]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for mechanism in mechanisms:
        mechanism_id = str(mechanism.get("id", "") or "")
        digest = mechanism_artifact_hash(mechanism)
        if mechanism_id and digest:
            hashes[mechanism_id] = digest
    return hashes
