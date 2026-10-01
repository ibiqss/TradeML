from __future__ import annotations

import hashlib
import json

import pytest

from analysis.pipeline_contracts import StrategyIdentity
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_sleeve_portfolio_replay import (
    replay_registered_sleeve_portfolio,
)


def _artifact_payload_sha256(payload):
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    return hashlib.sha256(raw).hexdigest()


def _member(candidate_id: str, side: str, trade_id: str, *, entry: str, exit: str):
    version = f"{candidate_id.lower()}_v1"
    identity = StrategyIdentity(
        candidate_id=candidate_id,
        candidate_version=version,
        blueprint_hash="1" * 64,
        execution_profile_hash="2" * 64,
        parameter_hash="3" * 64,
        executable_sources={
            "signal": "4" * 64,
            "entry": "5" * 64,
            "suppression": "6" * 64,
            "exit": "7" * 64,
            "sizing": "8" * 64,
            "risk": "9" * 64,
        },
    ).to_dict()
    mark_ref = {"path": "data/shared/mark.parquet", "sha256": "a" * 64}
    funding_ref = {"path": "data/shared/funding.parquet", "sha256": "b" * 64}
    schedule_ref = {"path": "data/shared/schedule.csv", "sha256": "c" * 64}
    limits = {
        "model": "explicit_cross_margin_maintenance_rates_v1",
        "maintenance_rates": {"BTC": 0.01},
        "max_drawdown_pct": 50.0,
        "max_margin_pct": 50.0,
        "max_maintenance_utilization_pct": 90.0,
        "max_gross_exposure_pct": 300.0,
        "global_risk_pct": 50.0,
        "symbol_risk_pct": 50.0,
        "direction_risk_pct": 50.0,
        "max_funding_debit_pct": 20.0,
        "expected_funding_schedule_artifact": schedule_ref,
    }
    execution_plan = {
        "portfolio_group_id": "three_reference_migration_v1",
        "shared_wallet_id": "paper_wallet_01",
        "portfolio_initial_equity_usd": 1000.0,
        "portfolio_risk_limits": limits,
    }
    execution_plan["portfolio_policy_hash"] = gov.digest({
        "portfolio_initial_equity_usd": 1000.0,
        "portfolio_risk_limits": limits,
    })
    plan = {
        "experiment_id": f"exp_{candidate_id.lower()}",
        "candidate_id": candidate_id,
        "candidate_version": version,
        "strategy_identity": identity,
        "scope": {
            "start": "2026-01-01T00:00:00+00:00",
            "end": "2026-01-01T02:00:00+00:00",
            "timeframe": "1h",
            "symbols": ["BTC"],
        },
        "inputs": [
            {**mark_ref, "role": "data"},
            {**funding_ref, "role": "context"},
            {**schedule_ref, "role": "context"},
        ],
        "execution": execution_plan,
    }
    ledger_path = f"analysis/research_protocol/{candidate_id}/ledger.json"
    execution_path = f"analysis/research_protocol/{candidate_id}/execution.json"
    common = {
        "experiment_id": plan["experiment_id"],
        "candidate_id": candidate_id,
        "candidate_version": version,
        "strategy_identity_hash": identity["identity_hash"],
    }
    ledger = {
        "artifact_kind": "registered_trade_ledger",
        "schema_version": "registered_trade_ledger_v1",
        **common,
        "rows": [{
            "trade_id": trade_id,
            "candidate_id": candidate_id,
            "symbol": "BTC",
            "side": side,
            "entry_time": entry,
            "exit_time": exit,
            "entry_price": 100.0,
            "exit_price": 100.0,
            "quantity": 1.0,
            "leverage": 1.0,
            "stop_price": 90.0 if side == "LONG" else 110.0,
            "entry_fee_usd": 1.0,
            "exit_fee_usd": 1.0,
            "close_cost_reserve_usd": 0.0,
        }],
    }
    ledger["ledger_hash"] = gov.digest(ledger)
    ledger_ref = {
        "path": ledger_path,
        "sha256": _artifact_payload_sha256(ledger),
    }
    execution = {
        "artifact_kind": "registered_execution",
        **common,
        "ledger_artifact": ledger_ref,
        "trade_count": 1,
        "engine_trades": [{
            key: ledger["rows"][0][key]
            for key in ("symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price")
        }],
        "decision_trace_artifact": {"path": "trace.json", "sha256": "d" * 64},
    }
    execution["execution_hash"] = gov.digest(execution)
    execution_ref = {
        "path": execution_path,
        "sha256": _artifact_payload_sha256(execution),
    }
    return {
        "plan": plan,
        "execution": execution,
        "ledger": ledger,
        "execution_artifact_ref": execution_ref,
        "ledger_artifact_ref": ledger_ref,
    }


def _snapshot(schema: str, source_ref: dict, rows: list[dict]):
    payload = {
        "schema_version": schema,
        "portfolio_group_id": "three_reference_migration_v1",
        "source_artifacts": [{"path": source_ref["path"], "sha256": source_ref["sha256"]}],
        "rows": rows,
    }
    payload["snapshot_sha256"] = gov.digest(payload)
    return payload


def _rehash_snapshot(snapshot):
    snapshot["snapshot_sha256"] = gov.digest(
        {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
    )


def _fixture():
    long_member = _member(
        "LONG_ALPHA", "LONG", "long-trade",
        entry="2026-01-01T00:00:00+00:00", exit="2026-01-01T02:00:00+00:00",
    )
    short_member = _member(
        "SHORT_BETA", "SHORT", "short-trade",
        entry="2026-01-01T01:00:00+00:00", exit="2026-01-01T02:00:00+00:00",
    )
    times = [
        "2026-01-01T00:00:00+00:00",
        "2026-01-01T01:00:00+00:00",
        "2026-01-01T02:00:00+00:00",
    ]
    source_specs = {
        "marks": (
            "data/shared/mark.json", "data", "mark_price",
            "registered_mark_price_rows_v1",
            [{"symbol": "BTC", "time": stamp, "mark_price": 100.0} for stamp in times],
        ),
        "funding": (
            "data/shared/funding.json", "context", "actual_funding",
            "registered_actual_funding_events_v1",
            [{"symbol": "BTC", "time": times[1], "funding_rate": 0.01}],
        ),
        "expected_funding_schedule": (
            "data/shared/schedule.json", "context", "expected_funding_schedule",
            "registered_expected_funding_schedule_rows_v1",
            [{"symbol": "BTC", "time": times[1], "funding_rate": 0.01}],
        ),
    }
    refs = {}
    source_bytes = {}
    snapshots = {}
    source_snapshot_schemas = {
        "marks": "registered_shared_wallet_marks_v1",
        "funding": "registered_shared_wallet_funding_v1",
        "expected_funding_schedule": "registered_shared_wallet_funding_schedule_v1",
    }
    for label, (path, role, source_kind, source_schema, rows) in source_specs.items():
        raw = json.dumps(
            {"schema_version": source_schema, "rows": rows},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        ref = {"path": path, "sha256": hashlib.sha256(raw).hexdigest()}
        refs[label] = ref
        source_bytes[(ref["path"], ref["sha256"])] = raw
        for member in (long_member, short_member):
            member["plan"]["inputs"].append({
                **ref,
                "role": role,
                "portfolio_source_kind": source_kind,
                "portfolio_source_schema": source_schema,
                "portfolio_source_availability": "available",
            })
        snapshots[label] = _snapshot(source_snapshot_schemas[label], ref, rows)

    for member in (long_member, short_member):
        execution_plan = member["plan"]["execution"]
        limits = execution_plan["portfolio_risk_limits"]
        limits["expected_funding_schedule_artifact"] = refs["expected_funding_schedule"]
        execution_plan["portfolio_policy_hash"] = gov.digest({
            "portfolio_initial_equity_usd": execution_plan["portfolio_initial_equity_usd"],
            "portfolio_risk_limits": limits,
        })
    return [long_member, short_member], snapshots, source_bytes


def test_unverified_snapshot_rows_do_not_emit_shared_wallet_economics():
    members, snapshots, _source_bytes = _fixture()

    result = replay_registered_sleeve_portfolio(members, snapshots)

    assert result["status"] == "NOT_VALIDATED"
    assert result["shadow_observation_allowed"] is False
    assert result["replay_status"] == "NOT_VALIDATED"
    assert "marks_snapshot_registered_source_bytes_missing" in result["replay"]["reasons"]
    assert "final_equity_usd" not in result["replay"]
    assert result["snapshot_row_provenance"] == {
        "status": "NOT_VALIDATED",
        "verified_from_registered_source_bytes": False,
        "reason": "snapshot_rows_not_derived_from_verified_registered_source_bytes",
    }
    assert result["snapshot_bindings"]["marks"]["row_count"] == 3
    assert result["snapshot_bindings"]["marks"]["source_artifacts"] == snapshots["marks"]["source_artifacts"]
    assert "snapshot_row_source_provenance" in result["unresolved_dimensions"]


def test_verified_member_fills_still_require_registered_combined_execution_policy():
    members, snapshots, source_bytes = _fixture()

    result = replay_registered_sleeve_portfolio(
        members, snapshots, registered_source_bytes=source_bytes,
    )

    assert result["status"] == "NOT_VALIDATED"
    assert result["replay"]["status"] == "NOT_VALIDATED"
    assert result["replay_status"] == "NOT_VALIDATED"
    assert result["replay"]["reasons"] == ["registered_execution_artifact:required"]
    assert result["shadow_observation_allowed"] is False
    assert result["snapshot_row_provenance"]["status"] == "VERIFIED"
    assert result["snapshot_row_provenance"]["verified_from_registered_source_bytes"] is True
    assert all(
        member["execution_ledger_fill_binding"]["status"] == "PASS"
        for member in result["members"]
    )
    assert "final_equity_usd" not in result["replay"]
    unresolved = set(result["unresolved_dimensions"])
    assert {
        "depth_capacity_source", "market_impact_model", "exchange_liquidation_model",
        "registered_sizing_policy", "independent_cash_timed_funding_events_artifact",
    }.issubset(unresolved)
    assert {
        "depth_capacity_source", "market_impact_model", "exchange_liquidation_model",
        "registered_sizing_policy", "independent_cash_timed_funding_events_artifact",
    }.issubset(set(result["replay"]["unresolved_dimensions"]))
    assert result["status"] != "PASS"
    assert result["replay"]["status"] != "PASS"


def test_wrong_registered_source_cannot_be_used_for_a_snapshot():
    members, snapshots, source_bytes = _fixture()
    snapshots["marks"]["source_artifacts"] = snapshots["funding"]["source_artifacts"]
    _rehash_snapshot(snapshots["marks"])

    result = replay_registered_sleeve_portfolio(
        members, snapshots, registered_source_bytes=source_bytes,
    )

    assert result["status"] == "NOT_VALIDATED"
    assert result["replay"]["status"] == "NOT_VALIDATED"
    assert result["replay_status"] == "NOT_VALIDATED"
    assert "marks_snapshot_source_not_pinned_by_every_member" in result["replay"]["reasons"]
    assert result["shadow_observation_allowed"] is False


def test_tampered_registered_source_bytes_are_rejected():
    members, snapshots, source_bytes = _fixture()
    mark_ref = snapshots["marks"]["source_artifacts"][0]
    source_bytes[(mark_ref["path"], mark_ref["sha256"])] += b" "

    result = replay_registered_sleeve_portfolio(
        members, snapshots, registered_source_bytes=source_bytes,
    )

    assert result["status"] == "NOT_VALIDATED"
    assert result["replay"]["status"] == "NOT_VALIDATED"
    assert result["replay_status"] == "NOT_VALIDATED"
    assert "registered portfolio source bytes do not match the registered digest" in result["replay"]["reasons"]
    assert result["shadow_observation_allowed"] is False


def test_rehashed_snapshot_cannot_change_reported_portfolio_economics():
    members, snapshots, source_bytes = _fixture()
    source_refs = snapshots["marks"]["source_artifacts"]
    snapshots["marks"]["rows"][0]["mark_price"] = 900.0
    _rehash_snapshot(snapshots["marks"])

    result = replay_registered_sleeve_portfolio(
        members, snapshots, registered_source_bytes=source_bytes,
    )

    assert result["replay_status"] == "NOT_VALIDATED"
    assert "final_equity_usd" not in result["replay"]
    assert result["snapshot_bindings"]["marks"]["source_artifacts"] == source_refs
    assert result["snapshot_row_provenance"]["status"] == "NOT_VALIDATED"
    assert "marks_snapshot_rows_do_not_match_registered_source_bytes" in result["replay"]["reasons"]


def test_explicit_empty_funding_snapshots_do_not_invent_settlements():
    members, snapshots, source_bytes = _fixture()
    snapshots["funding"]["rows"] = []
    snapshots["expected_funding_schedule"]["rows"] = []
    _rehash_snapshot(snapshots["funding"])
    _rehash_snapshot(snapshots["expected_funding_schedule"])

    result = replay_registered_sleeve_portfolio(
        members, snapshots, registered_source_bytes=source_bytes,
    )

    assert result["replay_status"] == "NOT_VALIDATED"
    assert "funding_cash_delta_usd" not in result["replay"]
    assert result["snapshot_bindings"]["funding"]["row_count"] == 0
    assert "funding_snapshot_rows_do_not_match_registered_source_bytes" in result["replay"]["reasons"]


def test_member_payload_must_match_its_registered_artifact_content_hash():
    members, snapshots, _source_bytes = _fixture()
    members[0]["ledger"]["rows"][0]["exit_price"] = 101.0
    members[0]["ledger"].pop("ledger_hash")
    members[0]["ledger"]["ledger_hash"] = gov.digest(members[0]["ledger"])

    result = replay_registered_sleeve_portfolio(members, snapshots)

    assert result["replay_status"] == "NOT_VALIDATED"
    assert "portfolio_member_ledger_reference_content_mismatch" in result["replay"]["reasons"]


def test_mixed_shared_wallet_policy_fails_closed():
    members, snapshots, _source_bytes = _fixture()
    members[1]["plan"]["execution"]["shared_wallet_id"] = "other_wallet"

    result = replay_registered_sleeve_portfolio(members, snapshots)

    assert result["status"] == "NOT_VALIDATED"
    assert result["replay_status"] == "NOT_VALIDATED"
    assert "shared_wallet_policy_or_identity_mismatch" in result["replay"]["reasons"]


@pytest.mark.parametrize("corruption", ["ledger_hash", "candidate_id", "snapshot_hash"])
def test_invalid_member_or_snapshot_binding_fails_closed(corruption: str):
    members, snapshots, _source_bytes = _fixture()
    if corruption == "ledger_hash":
        members[0]["ledger"]["ledger_hash"] = "f" * 64
    elif corruption == "candidate_id":
        members[1]["ledger"]["rows"][0]["candidate_id"] = "LONG_ALPHA"
    else:
        snapshots["marks"]["snapshot_sha256"] = "e" * 64

    result = replay_registered_sleeve_portfolio(members, snapshots)

    assert result["status"] == "NOT_VALIDATED"
    assert result["replay_status"] == "NOT_VALIDATED"
    assert result["shadow_observation_allowed"] is False


def test_single_member_cannot_claim_a_shared_wallet_replay():
    members, snapshots, _source_bytes = _fixture()

    result = replay_registered_sleeve_portfolio(members[:1], snapshots)

    assert result["replay_status"] == "NOT_VALIDATED"
    assert "shared_wallet_requires_at_least_two_candidates" in result["replay"]["reasons"]
