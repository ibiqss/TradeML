"""Shared-wallet diagnostic replay across registered strategy candidates.

This joins already sized, identity-bound fills from multiple registered
members on one portfolio clock. It is diagnostic only: even a complete replay
cannot satisfy the portfolio gate until capacity, impact, exchange liquidation,
and independent cash-event evidence are registered and recomputed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any

from analysis.pipeline_contracts import StrategyIdentity
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_portfolio_execution import (
    _execution_ledger_fill_binding,
    decode_registered_portfolio_snapshot_source,
)
from analysis.strategy_factory.registered_portfolio_replay import replay_registered_portfolio


_MEMBER_FIELDS = {
    "plan", "execution", "ledger", "execution_artifact_ref", "ledger_artifact_ref",
}
_SNAPSHOT_SCHEMAS = {
    "marks": ("registered_shared_wallet_marks_v1", "mark_price"),
    "funding": ("registered_shared_wallet_funding_v1", "funding_rate"),
    "expected_funding_schedule": (
        "registered_shared_wallet_funding_schedule_v1", "funding_rate",
    ),
}
_SNAPSHOT_SOURCE_CONTRACTS = {
    "marks": ("mark_price", "registered_mark_price_rows_v1", {"data"}),
    "funding": (
        "actual_funding", "registered_actual_funding_events_v1", {"data", "context"},
    ),
    "expected_funding_schedule": (
        "expected_funding_schedule", "registered_expected_funding_schedule_rows_v1",
        {"data", "context"},
    ),
}


def _ref(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "sha256"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and isinstance(value.get("sha256"), str)
        and len(value["sha256"]) == 64
        and all(char in "0123456789abcdef" for char in value["sha256"])
    )


def _artifact_content_hash(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    return hashlib.sha256(raw).hexdigest()


def _snapshot_rows(
    label: str,
    snapshot: Any,
    *,
    members: Sequence[Mapping[str, Any]],
    group_id: str,
    expected_schedule_ref: Mapping[str, Any],
    registered_source_bytes: Mapping[tuple[str, str], bytes] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    schema, value_key = _SNAPSHOT_SCHEMAS[label]
    expected_fields = {
        "schema_version", "portfolio_group_id", "source_artifacts", "rows", "snapshot_sha256",
    }
    if not isinstance(snapshot, Mapping) or set(snapshot) != expected_fields:
        raise ValueError(f"{label}_snapshot_malformed")
    if snapshot.get("schema_version") != schema or snapshot.get("portfolio_group_id") != group_id:
        raise ValueError(f"{label}_snapshot_group_or_schema_mismatch")
    if snapshot.get("snapshot_sha256") != gov.digest(
        {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
    ):
        raise ValueError(f"{label}_snapshot_hash_mismatch")
    sources = snapshot.get("source_artifacts")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"{label}_snapshot_sources_missing")
    if any(not _ref(source) for source in sources):
        raise ValueError(f"{label}_snapshot_source_malformed")
    source_keys = [(source["path"], source["sha256"]) for source in sources]
    if len(set(source_keys)) != len(source_keys):
        raise ValueError(f"{label}_snapshot_sources_duplicated")

    source_kind, source_schema, allowed_roles = _SNAPSHOT_SOURCE_CONTRACTS[label]
    if not isinstance(registered_source_bytes, Mapping):
        registered_source_bytes = {}
    derived_rows: list[dict[str, Any]] = []
    source_provenance: list[dict[str, Any]] = []
    for source in sources:
        if not _ref(source):
            raise ValueError(f"{label}_snapshot_source_malformed")
        key = (source["path"], source["sha256"])
        for member in members:
            inputs = member["plan"].get("inputs")
            matching_inputs = [
                item for item in inputs
                if isinstance(item, Mapping)
                and item.get("path") == key[0]
                and item.get("sha256") == key[1]
                and item.get("role") in allowed_roles
            ] if isinstance(inputs, list) else []
            if len(matching_inputs) != 1:
                raise ValueError(f"{label}_snapshot_source_not_pinned_by_every_member")
            source_input = matching_inputs[0]
            if (
                source_input.get("portfolio_source_kind") != source_kind
                or source_input.get("portfolio_source_schema") != source_schema
                or source_input.get("portfolio_source_availability") != "available"
            ):
                raise ValueError(f"{label}_snapshot_source_contract_mismatch")
        if not isinstance(registered_source_bytes.get(key), bytes):
            raise ValueError(f"{label}_snapshot_registered_source_bytes_missing")
        decoded = decode_registered_portfolio_snapshot_source(
            registered_source_bytes[key],
            source_artifact_ref=source,
            registered_source_artifacts=list(members[0]["plan"]["inputs"]),
            source_kind=source_kind,
            source_schema=source_schema,
            availability="available",
            symbols=list((members[0]["plan"].get("scope") or {}).get("symbols", [])),
        )
        provenance = decoded.get("provenance")
        if not isinstance(provenance, Mapping) or provenance.get("status") != "DERIVED":
            reason = provenance.get("reason") if isinstance(provenance, Mapping) else None
            raise ValueError(f"{label}_snapshot_source_bytes_not_derived:{reason or 'unknown'}")
        derived_rows.extend(decoded.get("rows", []))
        source_provenance.append(dict(provenance))
    if label == "expected_funding_schedule" and not any(
        source["path"] == expected_schedule_ref.get("path")
        and source["sha256"] == expected_schedule_ref.get("sha256")
        for source in sources
    ):
        raise ValueError("shared_wallet_schedule_source_mismatch")

    rows = snapshot.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"{label}_snapshot_rows_missing")
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or set(row) != {"symbol", "time", value_key}:
            raise ValueError(f"{label}_snapshot_row_{index}_malformed")
        stamp = gov._evidence_time(row.get("time"), f"{label} row[{index}].time")
        symbol = row.get("symbol")
        value = row.get(value_key)
        if not isinstance(symbol, str) or not symbol:
            raise ValueError(f"{label}_snapshot_row_{index}_symbol_invalid")
        if not gov._finite_number(value) or (value_key == "mark_price" and float(value) <= 0.0):
            raise ValueError(f"{label}_snapshot_row_{index}_value_invalid")
        normalized.append({"symbol": symbol, "time": stamp.isoformat(), value_key: float(value)})
    if normalized != sorted(normalized, key=lambda row: (row["time"], row["symbol"])):
        raise ValueError(f"{label}_snapshot_rows_not_canonical")
    if len({(row["symbol"], row["time"]) for row in normalized}) != len(normalized):
        raise ValueError(f"{label}_snapshot_duplicate_symbol_time")
    derived_rows.sort(key=lambda row: (row["time"], row["symbol"]))
    if derived_rows != normalized:
        raise ValueError(f"{label}_snapshot_rows_do_not_match_registered_source_bytes")
    return normalized, source_provenance


def _validate_member(member: Any) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(member, Mapping) or set(member) != _MEMBER_FIELDS:
        raise ValueError("portfolio_member_fields_invalid")
    plan, execution, ledger = (member.get(key) for key in ("plan", "execution", "ledger"))
    if not all(isinstance(item, Mapping) for item in (plan, execution, ledger)):
        raise ValueError("portfolio_member_artifact_missing")
    candidate_id = plan.get("candidate_id")
    candidate_version = plan.get("candidate_version")
    identity_payload = plan.get("strategy_identity")
    if not isinstance(identity_payload, Mapping):
        raise ValueError("portfolio_member_strategy_identity_missing")
    identity = StrategyIdentity.from_dict(identity_payload)
    if identity.candidate_id != candidate_id or identity.candidate_version != candidate_version:
        raise ValueError("portfolio_member_strategy_identity_mismatch")
    common = {
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "strategy_identity_hash": identity.identity_hash,
        "experiment_id": plan.get("experiment_id"),
    }
    for label, payload in (("execution", execution), ("ledger", ledger)):
        if any(payload.get(key) != value for key, value in common.items()):
            raise ValueError(f"portfolio_member_{label}_identity_mismatch")
    for key, payload in (("execution", execution), ("ledger", ledger)):
        hash_key = "execution_hash" if key == "execution" else "ledger_hash"
        if payload.get(hash_key) != gov.digest(
            {field: value for field, value in payload.items() if field != hash_key}
        ):
            raise ValueError(f"portfolio_member_{key}_hash_mismatch")
    execution_ref = member.get("execution_artifact_ref")
    ledger_ref = member.get("ledger_artifact_ref")
    if not _ref(execution_ref) or not _ref(ledger_ref):
        raise ValueError("portfolio_member_artifact_reference_invalid")
    try:
        execution_content_hash = _artifact_content_hash(execution)
        ledger_content_hash = _artifact_content_hash(ledger)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("portfolio_member_artifact_content_not_canonical_json") from exc
    if execution_ref["sha256"] != execution_content_hash:
        raise ValueError("portfolio_member_execution_reference_content_mismatch")
    if ledger_ref["sha256"] != ledger_content_hash:
        raise ValueError("portfolio_member_ledger_reference_content_mismatch")
    if execution.get("ledger_artifact") != dict(ledger_ref):
        raise ValueError("portfolio_member_execution_ledger_reference_mismatch")
    if not all(_ref(execution.get(key)) for key in ("ledger_artifact", "decision_trace_artifact")):
        raise ValueError("portfolio_member_execution_evidence_reference_missing")
    fill_binding = _execution_ledger_fill_binding(execution, ledger)
    if fill_binding["status"] != "PASS":
        raise ValueError(
            "portfolio_member_execution_ledger_fill_binding_not_validated:"
            + ",".join(fill_binding["reasons"])
        )
    common["execution_ledger_fill_binding"] = fill_binding
    if not isinstance(ledger.get("rows"), list):
        raise ValueError("portfolio_member_ledger_rows_invalid")
    for row in ledger["rows"]:
        if not isinstance(row, Mapping) or row.get("candidate_id") != candidate_id:
            raise ValueError("portfolio_member_trade_candidate_mismatch")
    return dict(member), list(ledger["rows"]), dict(common)


def replay_registered_sleeve_portfolio(
    members: Sequence[Mapping[str, Any]],
    snapshots: Mapping[str, Any],
    *,
    registered_source_bytes: Mapping[tuple[str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Replay concurrent registered candidates against one wallet and clock.

    A complete sized-fill replay may return ``REPLAYED_DIAGNOSTIC``. The outer
    evidence and inner gate status deliberately remain ``NOT_VALIDATED``.
    Missing shared portfolio identity/policy is reported as unresolved rather
    than inferred from independent candidate plans.
    """
    bindings: list[dict[str, Any]] = []
    replay: dict[str, Any]
    snapshot_row_provenance: dict[str, Any] = {
        "status": "NOT_VALIDATED",
        "verified_from_registered_source_bytes": False,
        "reason": "snapshot_rows_not_derived_from_verified_registered_source_bytes",
    }
    group_id = wallet_id = policy_hash = None
    try:
        if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
            raise ValueError("portfolio_members_must_be_a_sequence")
        if len(members) < 2:
            raise ValueError("shared_wallet_requires_at_least_two_candidates")
        validated = [_validate_member(item) for item in members]
        normalized_members = [item[0] for item in validated]
        all_rows = [row for item in validated for row in item[1]]
        bindings = [item[2] for item in validated]
        candidate_ids = [item["candidate_id"] for item in bindings]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("portfolio_member_candidate_ids_not_unique")
        if not isinstance(snapshots, Mapping) or set(snapshots) != set(_SNAPSHOT_SCHEMAS):
            raise ValueError("shared_wallet_snapshots_incomplete")

        plans = [item["plan"] for item in normalized_members]
        reference_plan = plans[0]
        reference_scope = reference_plan.get("scope")
        reference_execution = reference_plan.get("execution")
        if not isinstance(reference_scope, Mapping) or not isinstance(reference_execution, Mapping):
            raise ValueError("shared_wallet_plan_scope_or_execution_missing")
        group_id = reference_execution.get("portfolio_group_id")
        wallet_id = reference_execution.get("shared_wallet_id")
        initial_equity = reference_execution.get("portfolio_initial_equity_usd")
        limits = reference_execution.get("portfolio_risk_limits")
        policy_hash = reference_execution.get("portfolio_policy_hash")
        expected_policy_hash = gov.digest({
            "portfolio_initial_equity_usd": initial_equity,
            "portfolio_risk_limits": limits,
        })
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("shared_wallet_portfolio_group_id_missing")
        if not isinstance(wallet_id, str) or not wallet_id.strip():
            raise ValueError("shared_wallet_id_missing")
        if policy_hash != expected_policy_hash:
            raise ValueError("shared_wallet_policy_hash_mismatch")
        for plan in plans[1:]:
            execution = plan.get("execution")
            if not isinstance(execution, Mapping) or plan.get("scope") != reference_scope:
                raise ValueError("shared_wallet_scope_mismatch")
            if (
                execution.get("portfolio_group_id") != group_id
                or execution.get("shared_wallet_id") != wallet_id
                or execution.get("portfolio_initial_equity_usd") != initial_equity
                or execution.get("portfolio_risk_limits") != limits
                or execution.get("portfolio_policy_hash") != policy_hash
            ):
                raise ValueError("shared_wallet_policy_or_identity_mismatch")

        schedule_ref = limits.get("expected_funding_schedule_artifact") if isinstance(limits, Mapping) else None
        if not _ref(schedule_ref):
            raise ValueError("shared_wallet_expected_schedule_reference_missing")
        mark_rows, marks_provenance = _snapshot_rows(
            "marks", snapshots["marks"], members=normalized_members, group_id=group_id,
            expected_schedule_ref=schedule_ref,
            registered_source_bytes=registered_source_bytes,
        )
        funding_rows, funding_provenance = _snapshot_rows(
            "funding", snapshots["funding"], members=normalized_members, group_id=group_id,
            expected_schedule_ref=schedule_ref,
            registered_source_bytes=registered_source_bytes,
        )
        expected_funding_rows, schedule_provenance = _snapshot_rows(
            "expected_funding_schedule", snapshots["expected_funding_schedule"],
            members=normalized_members, group_id=group_id, expected_schedule_ref=schedule_ref,
            registered_source_bytes=registered_source_bytes,
        )
        snapshot_row_provenance = {
            "status": "VERIFIED",
            "verified_from_registered_source_bytes": True,
            "reason": None,
            "snapshots": {
                "marks": marks_provenance,
                "funding": funding_provenance,
                "expected_funding_schedule": schedule_provenance,
            },
        }
        for rows in all_rows:
            if rows.get("candidate_id") not in candidate_ids:
                raise ValueError("shared_wallet_trade_candidate_outside_member_roster")
        trade_ids = [row.get("trade_id") for row in all_rows]
        if any(not isinstance(value, str) or not value for value in trade_ids) or len(set(trade_ids)) != len(trade_ids):
            raise ValueError("shared_wallet_trade_ids_invalid_or_duplicated")

        combined_ledger = {"rows": all_rows}
        replay = replay_registered_portfolio(
            reference_plan,
            combined_ledger,
            mark_rows,
            funding_rows,
            expected_funding_rows,
            snapshots_comparable=True,
            allowed_candidate_ids=candidate_ids,
            registered_artifacts_verified=True,
        )
        replay["unresolved_dimensions"] = sorted(
            set(replay.get("unresolved_dimensions", []))
            | {
                "registered_sizing_policy",
                "independent_cash_timed_funding_events_artifact",
            }
        )
    except (TypeError, ValueError, OverflowError) as exc:
        replay = {
            "status": "NOT_VALIDATED",
            "replay_status": "NOT_VALIDATED",
            "reasons": [str(exc) or "shared_wallet_input_invalid"],
            "unresolved_dimensions": [
                "exchange_liquidation_model", "depth_capacity_source", "market_impact_model",
                "registered_cross_candidate_wallet_policy", "registered_sizing_policy",
                "independent_cash_timed_funding_events_artifact",
            ],
        }

    result = {
        "artifact_kind": "registered_shared_wallet_portfolio_replay",
        "schema_version": "registered_shared_wallet_portfolio_replay_v1",
        "status": "NOT_VALIDATED",
        "portfolio_group_id": group_id,
        "shared_wallet_id": wallet_id,
        "portfolio_policy_hash": policy_hash,
        "members": bindings,
        "snapshot_hashes": {
            label: value.get("snapshot_sha256") if isinstance(value, Mapping) else None
            for label, value in (snapshots.items() if isinstance(snapshots, Mapping) else [])
        },
        "snapshot_bindings": {
            label: {
                "schema_version": value.get("schema_version"),
                "snapshot_sha256": value.get("snapshot_sha256"),
                "source_artifacts": value.get("source_artifacts"),
                "row_count": len(value.get("rows", []))
                if isinstance(value.get("rows"), list) else None,
            }
            for label, value in (snapshots.items() if isinstance(snapshots, Mapping) else [])
        },
        "snapshot_row_provenance": snapshot_row_provenance,
        "replay_status": replay.get("replay_status", "NOT_VALIDATED"),
        "replay": replay,
        "unresolved_dimensions": sorted(set(replay.get("unresolved_dimensions", [])) | {
            "depth_capacity_source", "market_impact_model", "exchange_liquidation_model",
            "snapshot_row_source_provenance", "registered_sizing_policy",
            "independent_cash_timed_funding_events_artifact",
        }),
        "shadow_observation_allowed": False,
    }
    result["evidence_hash"] = gov.digest(result)
    return result


__all__ = ["replay_registered_sleeve_portfolio"]
