"""Dependency-free guards for equity research blueprints and event records."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


BLUEPRINT_REQUIRED_FIELDS = (
    "schema_version",
    "id",
    "research_stage",
    "hypothesis",
    "market_mechanism",
    "universe",
    "event_definition",
    "setup",
    "trigger",
    "confirmation",
    "invalidation",
    "exit_model",
    "risk_model",
    "execution_model",
    "data_requirements",
    "validation_gates",
    "llm_policy",
    "promotion",
    "forbidden_shortcuts",
)

EVENT_REQUIRED_FIELDS = (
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
    "source",
    "payload",
)

ALLOWED_RESEARCH_STAGES = {
    "IDEA",
    "BLUEPRINT_READY",
    "DATA_READY",
    "EVENT_STUDY_PASS",
    "BACKTEST_PASS",
    "PAPER_REVIEW",
    "LIVE_REVIEW",
}
ALLOWED_LLM_MODES = {"disabled", "shadow_only"}
ALLOWED_EVENT_TYPES = {
    "earnings_release",
    "sec_8k",
    "sec_10q",
    "sec_10k",
    "corporate_action",
}


@dataclass(frozen=True)
class ContractValidation:
    valid: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"valid": self.valid, "errors": list(self.errors)}


def _has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return True


def _utc_datetime(value: Any, field: str, errors: list[str]) -> datetime | None:
    if not isinstance(value, str):
        errors.append(f"{field}: expected ISO-8601 string")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        errors.append(f"{field}: invalid ISO-8601 timestamp")
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        errors.append(f"{field}: timezone is required")
        return None
    if parsed.utcoffset().total_seconds() != 0:
        errors.append(f"{field}: timestamp must be UTC")
        return None
    return parsed


def validate_blueprint(data: dict[str, Any]) -> ContractValidation:
    errors = [f"missing:{field}" for field in BLUEPRINT_REQUIRED_FIELDS if not _has_content(data.get(field))]

    if data.get("schema_version") != "equity_strategy_blueprint_v1":
        errors.append("schema_version: expected equity_strategy_blueprint_v1")
    if data.get("research_stage") not in ALLOWED_RESEARCH_STAGES:
        errors.append("research_stage: unsupported value")

    trigger = data.get("trigger", {})
    if not isinstance(trigger, dict) or trigger.get("same_bar_fill_allowed") is not False:
        errors.append("trigger.same_bar_fill_allowed: must be false")

    llm_policy = data.get("llm_policy", {})
    if not isinstance(llm_policy, dict) or llm_policy.get("mode") not in ALLOWED_LLM_MODES:
        errors.append("llm_policy.mode: must be disabled or shadow_only")
    for field in ("may_place_orders", "may_size_positions", "may_override_risk"):
        if not isinstance(llm_policy, dict) or llm_policy.get(field) is not False:
            errors.append(f"llm_policy.{field}: must be false")

    promotion = data.get("promotion", {})
    if not isinstance(promotion, dict) or promotion.get("auto_promotion_allowed") is not False:
        errors.append("promotion.auto_promotion_allowed: must be false")
    if not isinstance(promotion, dict) or promotion.get("live_execution_allowed") is not False:
        errors.append("promotion.live_execution_allowed: must be false")
    if not isinstance(promotion, dict) or promotion.get("owner_approval_required_for_next_stage") is not True:
        errors.append("promotion.owner_approval_required_for_next_stage: must be true")

    requirements = data.get("data_requirements", {})
    for field in (
        "point_in_time_instrument_master",
        "delisted_symbols_included",
        "corporate_actions_required",
        "event_publication_and_receipt_times_required",
        "exchange_calendar_required",
    ):
        if not isinstance(requirements, dict) or requirements.get(field) is not True:
            errors.append(f"data_requirements.{field}: must be true")

    gates = data.get("validation_gates", {})
    required_gates = (
        "minimum_eligible_events",
        "minimum_closed_trades",
        "holdout_net_pnl_positive",
        "stress_2x_cost_net_pnl_positive",
        "shifted_event_control_beaten",
        "matched_non_event_control_beaten",
        "maximum_drawdown_pct",
        "data_audit_pass",
        "ledger_audit_pass",
    )
    for field in required_gates:
        if not isinstance(gates, dict) or field not in gates:
            errors.append(f"validation_gates.{field}: required")

    return ContractValidation(valid=not errors, errors=tuple(errors))


def validate_event_record(data: dict[str, Any]) -> ContractValidation:
    errors = [f"missing:{field}" for field in EVENT_REQUIRED_FIELDS if not _has_content(data.get(field))]

    if data.get("schema_version") != "equity_event_record_v1":
        errors.append("schema_version: expected equity_event_record_v1")
    if data.get("event_type") not in ALLOWED_EVENT_TYPES:
        errors.append("event_type: unsupported value")
    if not isinstance(data.get("event_version"), int) or int(data.get("event_version", 0)) < 1:
        errors.append("event_version: positive integer required")

    published = _utc_datetime(data.get("published_at_utc"), "published_at_utc", errors)
    received = _utc_datetime(data.get("received_at_utc"), "received_at_utc", errors)
    ingested = _utc_datetime(data.get("ingested_at_utc"), "ingested_at_utc", errors)
    if published and received and received < published:
        errors.append("received_at_utc: cannot precede published_at_utc")
    if received and ingested and ingested < received:
        errors.append("ingested_at_utc: cannot precede received_at_utc")

    try:
        datetime.strptime(str(data.get("effective_session_date")), "%Y-%m-%d")
    except ValueError:
        errors.append("effective_session_date: expected YYYY-MM-DD")

    source = data.get("source", {})
    for field in ("provider", "document_id", "source_url", "content_sha256"):
        if not isinstance(source, dict) or not _has_content(source.get(field)):
            errors.append(f"source.{field}: required")
    digest = source.get("content_sha256") if isinstance(source, dict) else None
    if isinstance(digest, str) and (len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest)):
        errors.append("source.content_sha256: expected 64 lowercase hex characters")

    payload = data.get("payload", {})
    for field in ("timing_bucket", "is_amendment"):
        if not isinstance(payload, dict) or field not in payload:
            errors.append(f"payload.{field}: required")

    return ContractValidation(valid=not errors, errors=tuple(errors))


def _load(path: str | Path) -> dict[str, Any]:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"expected JSON object: {path}")
    return loaded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path)
    parser.add_argument("--event", type=Path)
    args = parser.parse_args()
    if not args.blueprint and not args.event:
        parser.error("at least one of --blueprint or --event is required")

    report: dict[str, Any] = {}
    if args.blueprint:
        report["blueprint"] = validate_blueprint(_load(args.blueprint)).to_dict()
    if args.event:
        report["event"] = validate_event_record(_load(args.event)).to_dict()
    report["valid"] = all(item["valid"] for key, item in report.items() if key != "valid")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
