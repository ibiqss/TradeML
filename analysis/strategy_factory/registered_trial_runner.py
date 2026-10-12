"""Fail-closed dispatch boundary for registered v2 historical trials.

This runner verifies canonical registrations, durably claims rostered trials,
and dispatches only exact candidate/version pairs with a statically registered
raw-data adapter. Migrated adapters publish hash-bound decision and execution
evidence before terminalizing the claim. Unsupported candidates fail closed;
neither execution nor contract validity implies scientific, shadow, or live
acceptance.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
from pathlib import Path
import sys
import types
from typing import Any, Mapping
from datetime import datetime, timedelta, timezone

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_long_execution import (
    LONG_REGISTERED_EXECUTION_VERSION,
    LongExecutionCapabilityRequired,
    execute_registered_long_trial_isolated,
)
from analysis.strategy_factory.registered_portfolio_execution import (
    build_registered_portfolio_execution_evidence,
)
from analysis.strategy_factory.registered_short_execution import (
    SHORT_REGISTERED_EXECUTION_VERSION,
    SHORT_REGISTERED_REGIMES,
    execute_registered_short_trial_isolated,
)
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.trial_receipts import (
    ArtifactIntegrityError,
    claim_trial,
    get_trial_execution_state,
    publish_root_relative_artifact,
    recover_root_relative_artifact_publication,
    read_root_relative_artifact,
    record_trial_outcome,
    trial_dispatch_lock,
    _registration_context,
)
from research.strategies.identities import IDS
LONG_ECONOMIC_VERSION = "long_69k_risk_overlay_v3"


def _is_rule_plan(plan):
    return plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1"


def _economic_adapter(*args, **kwargs):
    # Legacy captured workers must not acquire an unused new dependency.
    from analysis.strategy_factory.registered_long_economic_execution import execute_economic_trial_isolated
    return execute_economic_trial_isolated(*args, **kwargs)


# Only these exact candidate/version pairs have migrated through registered
# raw inputs, source-bound execution, a full decision trace, and a diagnostic
# ledger. None of these adapters returns scientific or shadow acceptance.
_STATIC_ADAPTERS: Mapping[tuple[str, str], object] = {
    (IDS[0], LONG_REGISTERED_EXECUTION_VERSION): execute_registered_long_trial_isolated,
    (IDS[0], LONG_ECONOMIC_VERSION): _economic_adapter,
    **{
        (candidate_id, SHORT_REGISTERED_EXECUTION_VERSION): execute_registered_short_trial_isolated
        for candidate_id in SHORT_REGISTERED_REGIMES
    },
}


class _MalformedTrialArtifact(ValueError):
    """Verified result bytes are readable but do not form a JSON object."""


def _canonical_registration(root: Path, reference: Mapping[str, Any]) -> dict[str, Any]:
    path, raw = gov._read_verified_bytes(root, reference, "registered trial registration")
    value = gov._parse_json_bytes(raw, "registered trial registration")
    if not isinstance(value, dict):
        raise ValueError("registered trial registration must be an object")
    if value.get("schema_version") != "research_registration_v2":
        raise ValueError("CAPABILITY_REQUIRED: registered trial runner requires research_registration_v2")
    plan = value.get("plan")
    if not isinstance(plan, dict) or plan.get("schema_version") != "research_plan_v2":
        raise ValueError("registered v2 registration requires a research_plan_v2 object")
    experiment_id = plan.get("experiment_id")
    expected_path = (Path(gov.STORE) / str(experiment_id) / "registration.json").as_posix()
    if path.relative_to(root).as_posix() != expected_path:
        raise ValueError("registered trial registration must come from the canonical store")
    if value.get("plan_hash") != gov.digest(plan) or value.get("registration_hash") != gov.digest(
        {key: item for key, item in value.items() if key != "registration_hash"}
    ):
        raise ValueError("registered trial registration or plan hash mismatch")
    # This validates the small control-plane envelope/roster metadata only.
    # Full plan validation reads data/context inputs and is deliberately done
    # after the durable claim in run_registered_trial.
    _registration_context(value)
    if plan.get("experiment_mode"):
        raise ValueError("CAPABILITY_REQUIRED: prospective fixed-candidate observations use their dedicated finalizer")
    return value


def _result_relative_path(registration: dict[str, Any], receipt: dict[str, Any], *, recovery: bool = False) -> str:
    experiment_id = registration["plan"]["experiment_id"]
    name = "recovery.json" if recovery else "result.json"
    return (
        Path("analysis/research_protocol/trial_results_v2")
        / experiment_id
        / receipt["receipt_hash"]
        / name
    ).as_posix()


def _train_observations_relative_path(registration: Mapping[str, Any], receipt: Mapping[str, Any]) -> str:
    return (
        Path("analysis/research_protocol/train_observations_v2")
        / registration["plan"]["experiment_id"]
        / receipt["receipt_hash"]
        / "train_observations.json"
    ).as_posix()


def _train_observations_from_ledger(
    registration: Mapping[str, Any],
    receipt: Mapping[str, Any],
    ledger: Mapping[str, Any],
) -> tuple[dict[str, Any], float]:
    """Project only closed ledger events available inside the registered train window."""
    plan = registration["plan"]
    scope = plan.get("scope")
    split = plan.get("split")
    if not isinstance(scope, Mapping) or not isinstance(split, Mapping):
        raise ValueError("registered train observations require scope and split boundaries")
    train_start = gov._evidence_time(scope.get("start"), "registered training start")
    train_end = gov._evidence_time(split.get("train_end"), "registered training end")
    if train_start >= train_end:
        raise ValueError("registered training window must be chronological")
    trade_rows = ledger.get("rows")
    if not isinstance(trade_rows, list):
        raise ValueError("registered execution ledger rows are malformed")

    if plan.get("candidate_version") == LONG_ECONOMIC_VERSION or _is_rule_plan(plan):
        return _funded_train_observations(registration, receipt, ledger)
    observations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(trade_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"registered execution ledger row[{index}] is malformed")
        event_id = row.get("trade_id")
        if not isinstance(event_id, str) or not event_id or event_id in seen:
            raise ValueError("registered execution ledger requires unique trade_id values")
        seen.add(event_id)
        signal_time = gov._evidence_time(row.get("signal_time"), f"ledger row[{index}] signal_time")
        signal_available = signal_time + timedelta(hours=1)
        outcome_available = gov._evidence_time(
            row.get("outcome_available_at"), f"ledger row[{index}] outcome_available_at"
        )
        if outcome_available < signal_available:
            raise ValueError("registered execution ledger outcome precedes closed-candle signal availability")

        gross = row.get("gross_return_bps")
        total_cost = row.get("cost_bps")
        net = row.get("net_return_bps")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
            for value in (gross, total_cost, net)
        ):
            raise ValueError(f"registered execution ledger row[{index}] has non-finite return or cost")
        if float(total_cost) < 0 or not math.isclose(
            float(net), float(gross) - float(total_cost), rel_tol=0.0, abs_tol=1e-8
        ):
            raise ValueError(f"registered execution ledger row[{index}] return/cost arithmetic mismatch")
        if row.get("funding_status") != "NOT_MODELED":
            raise ValueError(f"registered execution ledger row[{index}] funding basis is unsupported")

        if not (train_start <= signal_available <= outcome_available <= train_end):
            continue
        observations.append({
            "trade_id": event_id,
            "event_id": event_id,
            "signal_time": signal_time.isoformat().replace("+00:00", "Z"),
            "signal_available_at": signal_available.isoformat().replace("+00:00", "Z"),
            "outcome_available_at": outcome_available.isoformat().replace("+00:00", "Z"),
            "gross_return_bps": float(gross),
            "total_cost_bps": float(total_cost),
            "funding_pnl_bps": 0.0,
            "funding_status": "NOT_MODELED",
            "net_return_bps": float(net),
        })

    try:
        train_score = math.fsum(row["net_return_bps"] for row in observations)
    except OverflowError as exc:
        raise ValueError("registered train score overflowed") from exc
    if not math.isfinite(train_score):
        raise ValueError("registered train score is non-finite")
    payload = {
        "artifact_kind": "train_observations",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "score_formula": "sum_net_bps",
        "window_start": scope["start"],
        "window_end": split["train_end"],
        "rows": observations,
    }
    return payload, train_score


def _funded_train_observations(registration, receipt, ledger):
    plan = registration["plan"]
    start = gov._evidence_time(plan["scope"]["start"], "economic train start")
    end = gov._evidence_time(plan["split"]["train_end"], "economic train end")
    observations = []
    seen = set()
    for row in ledger["rows"]:
        identity = row["trade_id"]
        if identity in seen or row.get("funding_status") != "ACTUAL_CASH_TIMED":
            raise ValueError("economic training rows require unique funded trades")
        seen.add(identity)
        signal = gov._evidence_time(row["signal_available_at"], "economic training signal")
        outcome = gov._evidence_time(row["outcome_available_at"], "economic training outcome")
        if not start <= signal <= outcome <= end:
            continue
        observations.append(dict(event_id=identity, signal_available_at=row["signal_available_at"],
            outcome_available_at=row["outcome_available_at"],
            **{key: row[key] for key in ("gross_return_bps", "fee_bps", "slippage_bps", "funding_pnl_bps")},
            net_bps=row["net_return_bps"]))
    payload = dict(artifact_kind="train_observations", trial_id=receipt["trial_id"], receipt_hash=receipt["receipt_hash"],
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"], score_formula="sum_net_bps",
        window_start=plan["scope"]["start"], window_end=plan["split"]["train_end"], rows=observations)
    return payload, math.fsum(row["net_bps"] for row in observations)


def _publish_train_observations(
    root: Path,
    registration: Mapping[str, Any],
    receipt: Mapping[str, Any],
    ledger: Mapping[str, Any],
) -> tuple[dict[str, str], float]:
    payload, score = _train_observations_from_ledger(registration, receipt, ledger)
    reference = _publish_json_artifact(
        root,
        _train_observations_relative_path(registration, receipt),
        payload,
    )
    return reference, score


def _result_payload(
    registration: dict[str, Any],
    receipt: dict[str, Any],
    *,
    status: str,
    reason: str,
    execution_artifacts: Mapping[str, Mapping[str, str]] | None = None,
    finished_at: str | None = None,
    train_score: float | None = None,
    train_observations_artifact: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    payload = {
        "artifact_kind": "trial_result",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "status": status,
        "started_at": receipt["claimed_at"],
        "finished_at": finished_at,
        "train_score": train_score,
        "reason": reason,
        "score_window": "train_only",
    }
    if execution_artifacts is not None:
        payload["execution_artifacts"] = dict(execution_artifacts)
    if train_observations_artifact is not None:
        payload["train_observations_artifact"] = dict(train_observations_artifact)
    return payload


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Pandas scalars to strict JSON values; reject NaN/Inf."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite value in registered trial artifact")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("registered trial artifact keys must be text")
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    import numpy as np
    import pandas as pd
    if isinstance(value, (np.datetime64, np.timedelta64)) or value is pd.NaT:
        # ``datetime64[ns].item()`` is an int, and NaT.isoformat() is "NaT": neither is a timestamp.
        if pd.isna(value):
            raise ValueError("missing timestamp in registered trial artifact")
        return pd.Timestamp(value).isoformat() if isinstance(value, np.datetime64) else pd.Timedelta(value).isoformat()
    item_method = getattr(value, "item", None)
    if callable(item_method):
        return _json_safe(item_method())
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    raise TypeError(f"unsupported registered trial artifact value: {type(value).__name__}")


def _publish_json_artifact(root: Path, relative: str, payload: Mapping[str, Any]) -> dict[str, str]:
    value = _json_safe(payload)
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    recover_root_relative_artifact_publication(root, relative)
    existing = _read_existing_result(root, relative)
    if existing is not None:
        if existing[0] != value:
            raise ValueError("immutable registered execution artifact path has different content")
        return existing[1]
    try:
        reference = publish_root_relative_artifact(root, relative, raw)
    except FileExistsError:
        existing = _read_existing_result(root, relative)
        if existing is None or existing[0] != value:
            raise ValueError("registered execution artifact publication raced with different content") from None
        return existing[1]
    if reference.get("path") != relative:
        raise ValueError("registered execution artifact is not bound to its deterministic path")
    return reference


def _publish_engine_frames_snapshot(
    root: Path,
    relative: str,
    execution: Mapping[str, Any],
    plan: Mapping[str, Any],
    *,
    expected_engine_input_hash: str,
) -> dict[str, str] | None:
    """Verify and immutably publish the selected execution's prepared frames.

    The base64 field is an isolated-worker transport only; it is removed before
    the execution JSON is published. Plans without the preregistered raw-control
    contract retain their legacy artifact shape.
    """
    contract = plan.get("raw_control_replay")
    encoded = execution.get("engine_frames_snapshot_base64")
    if contract is None:
        if encoded is not None:
            raise ValueError("unregistered engine-frame snapshot transport is not allowed")
        return None
    if not isinstance(contract, Mapping):
        raise ValueError("registered raw-control frame contract is malformed")
    serializer_ref = contract.get("frames_serializer_artifact")
    code_refs = [
        item for item in plan.get("inputs", [])
        if isinstance(item, Mapping)
        and item.get("role") == "code"
        and isinstance(serializer_ref, Mapping)
        and item.get("path") == serializer_ref.get("path")
        and item.get("sha256") == serializer_ref.get("sha256")
    ]
    if len(code_refs) != 1:
        raise ValueError("raw-control frame serializer is not uniquely pinned in the plan")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("registered raw-control execution omitted its prepared frame snapshot")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("registered raw-control frame snapshot transport is malformed") from exc
    if not raw or len(raw) > 64 * 1024 * 1024:
        raise ValueError("registered raw-control frame snapshot is empty or exceeds its size limit")

    # Verify the codec source against the immutable registered input before
    # deserializing in the parent. The isolated worker performed this same
    # round trip before it returned the transport payload.
    serializer_entry = verify_registered_inputs(root, code_refs).require(code_refs[0])
    if hashlib.sha256(serializer_entry.verified_bytes).hexdigest() != serializer_ref["sha256"]:
        raise ValueError("registered raw-control frame serializer bytes do not match the plan hash")
    from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames
    from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs

    frames = deserialize_engine_frames(raw)
    if hash_engine_inputs(frames) != expected_engine_input_hash:
        raise ValueError("registered raw-control frame snapshot differs from the executed engine inputs")

    try:
        reference, existing = read_root_relative_artifact(root, relative)
    except FileNotFoundError:
        reference = None
        existing = None
    if reference is not None:
        if reference.get("path") != relative or existing != raw:
            raise ValueError("immutable raw-control frame snapshot path contains different bytes")
        return reference
    try:
        published = publish_root_relative_artifact(root, relative, raw)
    except FileExistsError:
        published, existing = read_root_relative_artifact(root, relative)
        if published.get("path") != relative or existing != raw:
            raise ValueError("raw-control frame snapshot publication raced with different bytes") from None
    if published.get("path") != relative:
        raise ValueError("raw-control frame snapshot is not bound to its deterministic path")
    return published


def _publish_long_execution_artifacts(
    root: Path,
    registration: dict[str, Any],
    receipt: dict[str, Any],
    trial_spec: dict[str, Any],
    execution: Any,
    *,
    execution_started_at: str,
) -> dict[str, dict[str, str]]:
    if registration["plan"]["candidate_version"] == LONG_ECONOMIC_VERSION or _is_rule_plan(registration["plan"]):
        return _publish_economic_execution_artifacts(root, registration, receipt, trial_spec, execution,
                                                     execution_started_at=execution_started_at)
    parent = Path(_result_relative_path(registration, receipt)).parent
    identity = registration["plan"]["strategy_identity"]
    common = {
        "experiment_id": registration["plan"]["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": identity["candidate_id"],
        "candidate_version": identity["candidate_version"],
        "strategy_identity_hash": identity["identity_hash"],
    }
    trace_payload = execution["decision_trace"]
    snapshot_ref = _publish_engine_frames_snapshot(
        root,
        (parent / "engine_frames.zip").as_posix(),
        execution,
        registration["plan"],
        expected_engine_input_hash=trace_payload["engine_input_hash"],
    )
    trace_ref = _publish_json_artifact(
        root,
        (parent / "decision_trace.json").as_posix(),
        trace_payload,
    )
    ledger_payload = {
        "artifact_kind": "registered_long_trade_ledger",
        "schema_version": "registered_long_trade_ledger_v1",
        **common,
        "rows": list(execution["ledger_rows"]),
    }
    ledger_payload["ledger_hash"] = gov.digest(_json_safe(ledger_payload))
    ledger_ref = _publish_json_artifact(
        root,
        (parent / "ledger.json").as_posix(),
        ledger_payload,
    )
    engine = execution["engine_result"]
    execution_payload = {
        "artifact_kind": "registered_long_execution",
        "schema_version": LONG_REGISTERED_EXECUTION_VERSION,
        **common,
        "execution_version": LONG_REGISTERED_EXECUTION_VERSION,
        "execution_contract": trial_spec["parameters"]["execution_contract"],
        "input_artifacts": sorted(
            ({"path": ref["path"], "sha256": ref["sha256"]} for ref in registration["plan"]["inputs"]),
            key=lambda item: (item["path"], item["sha256"]),
        ),
        "execution_started_at": execution_started_at,
        "execution_finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "engine_input_hash": trace_payload["engine_input_hash"],
        "decision_count": len(trace_payload["rows"]),
        "trade_count": len(execution["ledger_rows"]),
        "point_in_time_status": execution["point_in_time_status"],
        "context_point_in_time": execution["context_point_in_time"],
        "availability_basis": trace_payload["rows"][0]["availability_basis"],
        "decision_trace_hash": trace_payload["trace_hash"],
        "decision_trace_artifact": trace_ref,
        "ledger_artifact": ledger_ref,
        "cost_model": execution["cost_model"],
        "engine_decisions": engine["decisions"],
        "engine_trades": engine["trades"],
        "engine_events": engine["events"],
        "engine_orders": engine["orders"],
        "engine_unfinished": engine["unfinished"],
    }
    if snapshot_ref is not None:
        execution_payload["engine_frames_snapshot_artifact"] = snapshot_ref
    execution_payload = _json_safe(execution_payload)
    execution_payload["execution_hash"] = gov.digest(execution_payload)
    execution_ref = _publish_json_artifact(
        root,
        (parent / "execution.json").as_posix(),
        execution_payload,
    )
    portfolio_ref = _publish_portfolio_diagnostic(
        root, registration, receipt, execution_ref, ledger_ref
    )
    artifacts = {
        "execution": execution_ref,
        "decision_trace": trace_ref,
        "ledger": ledger_ref,
        "portfolio_diagnostic": portfolio_ref,
    }
    if snapshot_ref is not None:
        artifacts["engine_frames_snapshot"] = snapshot_ref
    return artifacts


def _publish_economic_execution_artifacts(root, registration, receipt, spec, executed, *, execution_started_at):
    from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames, hash_engine_inputs
    base = Path(_result_relative_path(registration, receipt)).parent
    plan = registration["plan"]
    rule = _is_rule_plan(plan)
    if rule:
        from research.execution.rule_execution import diagnostic
        diagnostic_value = diagnostic(executed["engine_result"], spec["parameters"]["economic_profile"])
    else:
        from analysis.strategy_factory.registered_long_economic_execution import economic_diagnostic
        diagnostic_value = economic_diagnostic(executed["engine_result"], spec["parameters"]["economic_profile"], plan=plan)
    version = plan["execution"]["adapter_version"] if rule else LONG_ECONOMIC_VERSION
    prefix = "registered_rule_economic" if rule else "registered_long_economic"
    common = dict(experiment_id=plan["experiment_id"], trial_id=receipt["trial_id"], receipt_hash=receipt["receipt_hash"],
                  parameter_hash=receipt["parameter_hash"], candidate_id=plan["candidate_id"],
                  candidate_version=plan["candidate_version"], strategy_identity_hash=plan["strategy_identity"]["identity_hash"])
    raw = base64.b64decode(executed["engine_frames_snapshot_base64"], validate=True)
    if hash_engine_inputs(deserialize_engine_frames(raw)) != executed["engine_result"]["engine_input_hash"]:
        raise ValueError("economic execution frames differ from the engine inputs")
    relative = (base / "engine_frames.zip").as_posix()
    expected_ref = dict(path=relative, sha256=hashlib.sha256(raw).hexdigest())
    recover_root_relative_artifact_publication(root, relative)
    if (root / relative).exists():
        gov.reference(root, expected_ref)
        frame_ref = expected_ref
    else:
        frame_ref = publish_root_relative_artifact(root, relative, raw)
    trace_ref = _publish_json_artifact(root, (base / "decision_trace.json").as_posix(), executed["decision_trace"])
    ledger = dict(artifact_kind=prefix + "_trade_ledger", schema_version=prefix + "_trade_ledger_v1",
                  **common, rows=executed["ledger_rows"])
    ledger["ledger_hash"] = gov.digest(_json_safe(ledger))
    ledger_ref = _publish_json_artifact(root, (base / "ledger.json").as_posix(), ledger)
    engine = executed["engine_result"]
    diagnostic_ref = _publish_json_artifact(root, (base / "portfolio_diagnostic.json").as_posix(),
        diagnostic_value)
    execution = dict(artifact_kind=prefix + "_execution", schema_version=version,
        execution_version=version, **common, execution_contract=spec["parameters"]["execution_contract"],
        execution_started_at=execution_started_at, execution_finished_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        input_artifacts=sorted(({"path": ref["path"], "sha256": ref["sha256"]} for ref in plan["inputs"]), key=lambda row: row["path"]),
        ledger_artifact=ledger_ref, decision_trace_artifact=trace_ref, engine_frames_snapshot_artifact=frame_ref,
        engine_input_hash=engine["engine_input_hash"], economic_engine_result=engine,
        engine_trades=executed["ledger_rows"], engine_decisions=engine["decisions"], engine_unfinished=engine["unfinished"],
        decision_count=len(engine["decisions"]), trade_count=len(engine["trades"]),
        point_in_time_status=executed["point_in_time_status"], context_point_in_time=executed["context_point_in_time"],
        decision_trace_hash=executed["decision_trace"]["trace_hash"], availability_basis=executed["decision_trace"]["rows"][0]["availability_basis"],
        cost_model=executed["cost_model"])
    execution = _json_safe(execution)
    execution["execution_hash"] = gov.digest(execution)
    execution_ref = _publish_json_artifact(root, (base / "execution.json").as_posix(), execution)
    return dict(execution=execution_ref, ledger=ledger_ref, decision_trace=trace_ref,
                engine_frames_snapshot=frame_ref, portfolio_diagnostic=diagnostic_ref)


def _publish_short_execution_artifacts(
    root: Path,
    registration: dict[str, Any],
    receipt: dict[str, Any],
    execution: Mapping[str, Any],
    *,
    execution_started_at: str,
) -> dict[str, dict[str, str]]:
    """Persist SHORT trace, trade ledger, and raw-execution provenance."""
    parent = Path(_result_relative_path(registration, receipt)).parent
    identity = registration["plan"]["strategy_identity"]
    common = {
        "experiment_id": registration["plan"]["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": identity["candidate_id"],
        "candidate_version": identity["candidate_version"],
        "strategy_identity_hash": identity["identity_hash"],
    }
    trace_payload = execution["decision_trace"]
    snapshot_ref = _publish_engine_frames_snapshot(
        root,
        (parent / "engine_frames.zip").as_posix(),
        execution,
        registration["plan"],
        expected_engine_input_hash=trace_payload["engine_input_hash"],
    )
    trace_ref = _publish_json_artifact(
        root,
        (parent / "decision_trace.json").as_posix(),
        trace_payload,
    )
    ledger_payload = {
        "artifact_kind": "registered_short_trade_ledger",
        "schema_version": "registered_short_trade_ledger_v1",
        **common,
        "rows": list(execution["ledger_rows"]),
    }
    ledger_payload["ledger_hash"] = gov.digest(_json_safe(ledger_payload))
    ledger_ref = _publish_json_artifact(
        root,
        (parent / "ledger.json").as_posix(),
        ledger_payload,
    )
    engine = execution["engine_result"]
    execution_payload = {
        "artifact_kind": "registered_short_execution",
        "schema_version": SHORT_REGISTERED_EXECUTION_VERSION,
        **common,
        "execution_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "execution_contract": execution["execution_contract"],
        "input_artifacts": sorted(
            ({"path": ref["path"], "sha256": ref["sha256"]} for ref in registration["plan"]["inputs"]),
            key=lambda item: (item["path"], item["sha256"]),
        ),
        "execution_started_at": execution_started_at,
        "execution_finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "engine_input_hash": trace_payload["engine_input_hash"],
        "decision_count": len(trace_payload["rows"]),
        "trade_count": len(execution["ledger_rows"]),
        "point_in_time_status": execution["point_in_time_status"],
        "context_point_in_time": execution["context_point_in_time"],
        "availability_basis": trace_payload["rows"][0]["availability_basis"],
        "decision_trace_hash": trace_payload["trace_hash"],
        "decision_trace_artifact": trace_ref,
        "ledger_artifact": ledger_ref,
        "cost_model": execution["cost_model"],
        "sizing_diagnostics": execution["sizing_diagnostics"],
        "risk_diagnostics": execution["risk_diagnostics"],
        "registration_evidence": execution["registration_evidence"],
        "rolling_evidence": execution["rolling_evidence"],
        "rolling_evidence_hash": gov.digest(execution["rolling_evidence"]),
        "engine_decisions": engine["decisions"],
        "engine_trades": engine["trades"],
        "engine_events": engine["events"],
        "engine_orders": engine["orders"],
        "engine_unfinished": engine["unfinished"],
    }
    if snapshot_ref is not None:
        execution_payload["engine_frames_snapshot_artifact"] = snapshot_ref
    execution_payload = _json_safe(execution_payload)
    execution_payload["execution_hash"] = gov.digest(execution_payload)
    execution_ref = _publish_json_artifact(
        root,
        (parent / "execution.json").as_posix(),
        execution_payload,
    )
    portfolio_ref = _publish_portfolio_diagnostic(
        root, registration, receipt, execution_ref, ledger_ref
    )
    artifacts = {
        "execution": execution_ref,
        "decision_trace": trace_ref,
        "ledger": ledger_ref,
        "portfolio_diagnostic": portfolio_ref,
    }
    if snapshot_ref is not None:
        artifacts["engine_frames_snapshot"] = snapshot_ref
    return artifacts


def _publish_portfolio_diagnostic(
    root: Path,
    registration: Mapping[str, Any],
    receipt: Mapping[str, Any],
    execution_ref: Mapping[str, str],
    ledger_ref: Mapping[str, str],
) -> dict[str, str]:
    if _is_rule_plan(registration["plan"]):
        from research.execution.rule_execution import diagnostic
        execution = gov._read_verified_json(root, execution_ref)
        spec = gov._trial_specs_by_id(registration["plan"])[receipt["trial_id"]]
        return _publish_json_artifact(root, _portfolio_diagnostic_relative_path(registration, receipt),
            diagnostic(execution["economic_engine_result"], spec["parameters"]["economic_profile"]))
    if registration["plan"].get("candidate_version") == LONG_ECONOMIC_VERSION:
        from analysis.strategy_factory.registered_long_economic_execution import economic_diagnostic
        execution = gov._read_verified_json(root, execution_ref)
        spec = gov._trial_specs_by_id(registration["plan"])[receipt["trial_id"]]
        value = economic_diagnostic(execution["economic_engine_result"], spec["parameters"]["economic_profile"], plan=registration["plan"])
        return _publish_json_artifact(root, _portfolio_diagnostic_relative_path(registration, receipt), value)
    """Publish the fail-closed portfolio diagnostic bound to raw execution."""
    execution = gov._read_verified_json(root, execution_ref)
    ledger = gov._read_verified_json(root, ledger_ref)
    snapshot_inputs = gov._registered_portfolio_snapshot_inputs(
        root, registration["plan"], execution
    )
    diagnostic = build_registered_portfolio_execution_evidence(
        registration["plan"],
        receipt,
        execution,
        ledger,
        execution_artifact_ref=execution_ref,
        ledger_artifact_ref=ledger_ref,
        **snapshot_inputs,
    )
    relative = _portfolio_diagnostic_relative_path(registration, receipt)
    return _publish_json_artifact(root, relative, diagnostic)


def _portfolio_diagnostic_relative_path(
    registration: Mapping[str, Any], receipt: Mapping[str, Any]
) -> str:
    return (
        Path(_result_relative_path(dict(registration), dict(receipt))).parent
        / "portfolio_diagnostic.json"
    ).as_posix()


def _read_existing_json_object(
    root: Path,
    relative: str,
    *,
    label: str,
) -> tuple[dict[str, Any], dict[str, str]] | None:
    """Read one deterministic JSON object without following path swaps."""
    try:
        reference, raw = read_root_relative_artifact(root, relative)
    except FileNotFoundError:
        return None
    expected = Path(relative).as_posix()
    if reference.get("path") != expected:
        raise ValueError(f"{label} path changed or is a symlink")
    try:
        payload = gov._parse_json_bytes(raw, label)
    except ValueError as exc:
        # Path, handle, and hash verification already succeeded. Only content
        # parsing errors are recoverable as an invalid immutable result.
        raise _MalformedTrialArtifact(f"{label} is malformed") from exc
    if not isinstance(payload, dict):
        raise _MalformedTrialArtifact(f"{label} must be an object")
    return payload, reference


def _read_existing_result(root: Path, relative: str) -> tuple[dict[str, Any], dict[str, str]] | None:
    return _read_existing_json_object(root, relative, label="registered trial result artifact")


def _publish_result(
    root: Path,
    registration: dict[str, Any],
    receipt: dict[str, Any],
    payload: dict[str, Any],
    *,
    recovery: bool = False,
) -> dict[str, str]:
    relative = _result_relative_path(registration, receipt, recovery=recovery)
    existing = _read_existing_result(root, relative)
    if existing is not None:
        existing_payload, reference = existing
        if existing_payload != payload:
            raise ValueError("immutable trial result path already contains different content")
        if reference.get("path") != relative:
            raise ValueError("trial result reference is not bound to its deterministic path")
        return reference

    try:
        artifact_bytes = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ).encode("utf-8") + b"\n"
        reference = publish_root_relative_artifact(root, relative, artifact_bytes)
        if reference.get("path") != relative:
            raise ValueError("trial result reference is not bound to its deterministic path")
        return reference
    except FileExistsError:
        # A racing writer may have published the exact same deterministic
        # result after our existence check. Re-read and compare its full bytes.
        existing = _read_existing_result(root, relative)
        if existing is None or existing[0] != payload:
            raise ValueError("immutable trial result publication raced with different content") from None
        if existing[1].get("path") != relative:
            raise ValueError("trial result reference is not bound to its deterministic path")
        return existing[1]


def _recover_published_execution(
    root: Path,
    registration: dict[str, Any],
    receipt: dict[str, Any],
) -> dict[str, Any] | None:
    """Reconstruct a result only from complete, receipt-bound execution artifacts."""
    plan = registration["plan"]
    adapter_key = (plan["candidate_id"], plan["candidate_version"])
    if adapter_key not in _STATIC_ADAPTERS and not _is_rule_plan(plan):
        return None

    parent = Path(_result_relative_path(registration, receipt)).parent
    paths = {
        "execution": (parent / "execution.json").as_posix(),
        "decision_trace": (parent / "decision_trace.json").as_posix(),
        "ledger": (parent / "ledger.json").as_posix(),
    }
    recovery_paths = [
        *paths.values(),
        _portfolio_diagnostic_relative_path(registration, receipt),
        _train_observations_relative_path(registration, receipt),
    ]
    for relative in recovery_paths:
        recover_root_relative_artifact_publication(root, relative)
    try:
        execution = _read_existing_json_object(
            root, paths["execution"], label="registered execution marker"
        )
        trace = _read_existing_json_object(
            root, paths["decision_trace"], label="registered execution decision trace"
        )
        ledger = _read_existing_json_object(
            root, paths["ledger"], label="registered execution ledger"
        )
    except _MalformedTrialArtifact:
        return None
    if execution is None or trace is None or ledger is None:
        return None

    execution_payload, execution_ref = execution
    trace_ref = trace[1]
    ledger_ref = ledger[1]
    if (
        execution_payload.get("decision_trace_artifact") != trace_ref
        or execution_payload.get("ledger_artifact") != ledger_ref
    ):
        return None

    try:
        portfolio_ref = _publish_portfolio_diagnostic(
            root, registration, receipt, execution_ref, ledger_ref
        )
    except ArtifactIntegrityError:
        raise
    except Exception:
        return None

    finished_at = execution_payload.get("execution_finished_at")
    try:
        finish_time = gov._evidence_time(finished_at, "registered execution finished_at")
        start_time = gov._evidence_time(receipt.get("claimed_at"), "registered trial claim")
        if finish_time < start_time:
            return None
        observations_ref, train_score = _publish_train_observations(
            root, registration, receipt, ledger[0]
        )
    except ArtifactIntegrityError:
        raise
    except Exception:
        # Recovery cannot invent a completed selection score from incomplete
        # or malformed ledger evidence.
        return None

    artifacts = {
        "execution": execution_ref,
        "decision_trace": trace_ref,
        "ledger": ledger_ref,
        "portfolio_diagnostic": portfolio_ref,
    }
    if "raw_control_replay" in plan or plan.get("candidate_version") == LONG_ECONOMIC_VERSION or _is_rule_plan(plan):
        snapshot_relative = (parent / "engine_frames.zip").as_posix()
        snapshot_reference = execution_payload.get("engine_frames_snapshot_artifact")
        if (
            not isinstance(snapshot_reference, Mapping)
            or set(snapshot_reference) != {"path", "sha256"}
            or snapshot_reference.get("path") != snapshot_relative
        ):
            return None
        try:
            published_reference, snapshot_bytes = read_root_relative_artifact(root, snapshot_relative)
            if published_reference != dict(snapshot_reference):
                return None
            if plan.get("candidate_version") == LONG_ECONOMIC_VERSION or _is_rule_plan(plan):
                serializer_pin = next({key: ref[key] for key in ("path", "sha256")} for ref in plan["inputs"]
                    if ref.get("role") == "code" and ref["path"] == "analysis/strategy_factory/registered_control_frames.py")
            else:
                serializer_pin = plan["raw_control_replay"]["frames_serializer_artifact"]
            serializer = _pinned_code_module(
                root,
                plan,
                serializer_pin,
                "analysis.strategy_factory.registered_control_frames",
                label="registered frame serializer",
            )
            frames = serializer.deserialize_engine_frames(snapshot_bytes)
            if serializer.hash_engine_inputs(frames) != execution_payload.get("engine_input_hash"):
                return None
        except ArtifactIntegrityError:
            raise
        except Exception:
            return None
        artifacts["engine_frames_snapshot"] = dict(snapshot_reference)
    payload = _result_payload(
        registration,
        receipt,
        status="RESEARCH_MORE",
        reason="registered execution artifacts recovered after interrupted result publication",
        execution_artifacts=artifacts,
        finished_at=finished_at,
        train_score=train_score,
        train_observations_artifact=observations_ref,
    )
    try:
        # This verifies the execution hash, receipt/plan identity, trace and
        # ledger references, and the adapter-specific evidence invariants.
        gov.validate_registered_trial_result(root, payload, receipt, plan)
    except ArtifactIntegrityError:
        raise
    except Exception:
        # An incomplete or semantically invalid artifact set is not a basis
        # for recovering a successful execution result.
        return None
    return payload


def _pinned_code_module(
    root: Path,
    plan: Mapping[str, Any],
    reference: Mapping[str, Any],
    module_name: str,
    *,
    label: str,
):
    """Execute the exact pinned source bytes in a dedicated module namespace.

    Importing by canonical name can return a cached module whose on-disk source
    has since changed. Compile the verified bytes directly under a hash-keyed
    name so Backtrader can resolve its classes through ``sys.modules`` without
    consulting the stale canonical import.
    """
    if not isinstance(reference, Mapping) or set(reference) != {"path", "sha256"}:
        raise ValueError(f"{label} pin is malformed")
    matches = [
        item for item in plan.get("inputs", [])
        if isinstance(item, Mapping)
        and item.get("role") == "code"
        and item.get("path") == reference.get("path")
        and item.get("sha256") == reference.get("sha256")
    ]
    if len(matches) != 1:
        raise ValueError(f"{label} must match exactly one registered code input")
    verified = verify_registered_inputs(root, matches).require(matches[0]).verified_bytes
    if hashlib.sha256(verified).hexdigest() != reference["sha256"]:
        raise ValueError(f"{label} source bytes differ from their registered pin")
    try:
        source_path = (root / str(reference["path"])).resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"{label} module source is unavailable") from exc
    unique_name = (
        f"_tradebotu_verified_{module_name.rsplit('.', 1)[-1]}_"
        f"{reference['sha256']}"
    )
    existing = sys.modules.get(unique_name)
    if (
        existing is not None
        and getattr(existing, "__tradebotu_verified_sha256__", None) == reference["sha256"]
        and getattr(existing, "__file__", None) == str(source_path)
    ):
        return existing
    module = types.ModuleType(unique_name)
    module.__file__ = str(source_path)
    module.__package__ = module_name.rpartition(".")[0]
    module.__loader__ = None
    module.__spec__ = None
    module.__tradebotu_verified_sha256__ = reference["sha256"]
    sys.modules[unique_name] = module
    try:
        code = compile(verified, str(source_path), "exec", dont_inherit=True)
        exec(code, module.__dict__)
    except Exception:
        sys.modules.pop(unique_name, None)
        raise
    return module


def _registered_engine_config(
    root: Path,
    plan: Mapping[str, Any],
    trial_spec: Mapping[str, Any],
):
    """Return the exact execution contract/config from the static adapter."""
    adapter_key = (plan.get("candidate_id"), plan.get("candidate_version"))
    if adapter_key not in _STATIC_ADAPTERS:
        raise ValueError("selected raw-control trial has no registered execution adapter")
    if adapter_key[1] == LONG_REGISTERED_EXECUTION_VERSION:
        module_name = "analysis.strategy_factory.registered_long_execution"
    elif adapter_key[1] == SHORT_REGISTERED_EXECUTION_VERSION:
        module_name = "analysis.strategy_factory.registered_short_execution"
    else:
        raise ValueError("selected raw-control trial adapter is unsupported")
    adapter_path = (
        "analysis/strategy_factory/registered_long_execution.py"
        if adapter_key[1] == LONG_REGISTERED_EXECUTION_VERSION
        else "analysis/strategy_factory/registered_short_execution.py"
    )
    adapter_refs = [
        item for item in plan.get("inputs", [])
        if isinstance(item, Mapping)
        and item.get("role") == "code"
        and item.get("path") == adapter_path
    ]
    if len(adapter_refs) != 1:
        raise ValueError("registered candidate adapter must have one pinned code input")
    adapter_module = _pinned_code_module(
        root,
        plan,
        {key: adapter_refs[0][key] for key in ("path", "sha256")},
        module_name,
        label="registered candidate adapter",
    )
    contract, engine_config = adapter_module._execution_contract(plan, trial_spec)
    return contract, dict(engine_config)


def run_selected_trial_control_replay(
    project_root: str | Path,
    registration_reference: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, str]:
    """Replay preregistered raw controls for the validator-selected trial.

    This publishes diagnostic evidence only. The v2 report validator is run
    before any selected frame is deserialized or control engine is invoked.
    """
    root = Path(project_root).resolve(strict=True)
    if not isinstance(report, Mapping):
        raise ValueError("selected raw-control replay requires a report object")
    validated = gov._validate_report_v2(dict(report), root)
    if not isinstance(validated, Mapping) or validated.get("report_hash") != gov.digest(dict(report)):
        raise ValueError("v2 validator did not attest this report")

    registration = _canonical_registration(root, registration_reference)
    report_registration = report.get("registration")
    if report_registration != dict(registration_reference):
        raise ValueError("selected raw-control report uses a different registration reference")
    plan = registration["plan"]
    replay_contract = plan.get("raw_control_replay")
    if not isinstance(replay_contract, Mapping):
        raise ValueError("registered raw_control_replay contract is required")

    selected_trial_id = report.get("selected_trial_id")
    validated_winner = validated.get("selected_trial_id")
    if not isinstance(validated_winner, str) or not validated_winner or selected_trial_id != validated_winner:
        raise ValueError("report selected_trial_id does not match the validated train-only winner")

    trials = report.get("trials")
    if not isinstance(trials, list):
        raise ValueError("validated v2 report trials are malformed")
    selected_trial = next(
        (item for item in trials if isinstance(item, Mapping) and item.get("trial_id") == selected_trial_id),
        None,
    )
    if selected_trial is None:
        raise ValueError("validated winner is absent from the report trials")

    state = get_trial_execution_state(root, registration)
    if state.get("seal_status") != "SEALED":
        raise ValueError("selected raw-control replay requires a sealed terminal receipt set")
    receipt = next(
        (item for item in state["claims"] if item.get("trial_id") == selected_trial_id),
        None,
    )
    outcome = next(
        (item for item in state["outcomes"] if item.get("trial_id") == selected_trial_id),
        None,
    )
    if receipt is None or outcome is None:
        raise ValueError("validated winner has no matching durable receipt and outcome")
    if (
        selected_trial.get("receipt") != receipt
        or selected_trial.get("status") != outcome.get("status")
        or selected_trial.get("started_at") != outcome.get("started_at")
        or selected_trial.get("finished_at") != outcome.get("finished_at")
        or selected_trial.get("artifact") != outcome.get("result_artifact")
        or outcome.get("receipt_hash") != receipt.get("receipt_hash")
    ):
        raise ValueError("selected report trial does not match its durable receipt and outcome")

    result_reference = selected_trial.get("artifact")
    result = gov._read_verified_json(root, result_reference)
    if (
        result.get("trial_id") != selected_trial_id
        or result.get("receipt_hash") != receipt.get("receipt_hash")
        or result.get("parameter_hash") != receipt.get("parameter_hash")
        or result.get("status") != outcome.get("status")
        or result.get("started_at") != selected_trial.get("started_at")
        or result.get("finished_at") != selected_trial.get("finished_at")
        or result.get("train_score") != selected_trial.get("train_score")
        or result.get("reason") != selected_trial.get("reason")
        or result.get("score_window") != "train_only"
        or result.get("train_observations_artifact")
        != selected_trial.get("train_observations_artifact")
    ):
        raise ValueError("selected result artifact does not match its report, receipt, and outcome")
    trial_specs = gov._trial_specs_by_id(plan)
    trial_spec = trial_specs.get(selected_trial_id) if trial_specs is not None else None
    if trial_spec is None or trial_spec.get("trial_config_hash") != receipt.get("parameter_hash"):
        raise ValueError("selected trial does not match its registered candidate adapter configuration")
    registered_contract, engine_config = _registered_engine_config(root, plan, trial_spec)

    artifacts = result.get("execution_artifacts")
    required_artifacts = {
        "execution",
        "decision_trace",
        "ledger",
        "engine_frames_snapshot",
        "portfolio_diagnostic",
    }
    if not isinstance(artifacts, Mapping) or set(artifacts) != required_artifacts:
        raise ValueError("selected result is missing its engine_frames_snapshot artifact")
    gov._validate_registered_portfolio_diagnostic(root, result, receipt, plan)
    execution_reference = artifacts.get("execution")
    execution = gov._read_verified_json(root, execution_reference)
    plan_identity = plan["strategy_identity"]
    execution_fields = {
        "experiment_id": plan["experiment_id"],
        "trial_id": selected_trial_id,
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "strategy_identity_hash": plan_identity["identity_hash"],
    }
    if any(execution.get(key) != value for key, value in execution_fields.items()):
        raise ValueError("selected execution identity differs from its registered receipt")
    if execution.get("execution_hash") != gov.digest(
        {key: value for key, value in execution.items() if key != "execution_hash"}
    ):
        raise ValueError("selected execution artifact hash mismatch")
    if execution.get("execution_contract") != registered_contract:
        raise ValueError("selected execution contract differs from its registered candidate adapter")
    if type(execution.get("decision_count")) is not int or execution["decision_count"] < 1:
        raise ValueError("selected execution decision_count is malformed")
    engine_input_hash = execution.get("engine_input_hash")
    if not isinstance(engine_input_hash, str) or len(engine_input_hash) != 64:
        raise ValueError("selected execution engine_input_hash is malformed")

    expected_parent = Path(_result_relative_path(registration, receipt)).parent
    expected_execution_path = (expected_parent / "execution.json").as_posix()
    expected_snapshot_path = (expected_parent / "engine_frames.zip").as_posix()
    snapshot_reference = artifacts["engine_frames_snapshot"]
    if (
        not isinstance(execution_reference, Mapping)
        or execution_reference.get("path") != expected_execution_path
        or not isinstance(snapshot_reference, Mapping)
        or set(snapshot_reference) != {"path", "sha256"}
        or snapshot_reference.get("path") != expected_snapshot_path
        or execution.get("engine_frames_snapshot_artifact") != snapshot_reference
    ):
        raise ValueError("selected execution does not bind its receipt-specific frame snapshot")
    _, snapshot_bytes = gov._read_verified_bytes(
        root, dict(snapshot_reference), "selected engine frame snapshot"
    )

    serializer_pin = replay_contract.get("frames_serializer_artifact")
    serializer = _pinned_code_module(
        root,
        plan,
        serializer_pin,
        "analysis.strategy_factory.registered_control_frames",
        label="registered frame serializer",
    )
    helper_pin = replay_contract.get("implementation_artifact")
    helper = _pinned_code_module(
        root,
        plan,
        helper_pin,
        "analysis.strategy_factory.registered_control_replay",
        label="registered raw-control helper",
    )
    reference_path = "analysis/strategy_factory/backtrader_reference_strategy.py"
    reference_matches = [
        item for item in plan.get("inputs", [])
        if isinstance(item, Mapping)
        and item.get("role") == "code"
        and item.get("path") == reference_path
    ]
    if len(reference_matches) != 1:
        raise ValueError("raw-control replay requires one registered Backtrader engine source")
    engine_module = _pinned_code_module(
        root,
        plan,
        {key: reference_matches[0][key] for key in ("path", "sha256")},
        "analysis.strategy_factory.backtrader_reference_strategy",
        label="registered Backtrader engine",
    )
    # Both pinned helpers import these functions by canonical module name.
    # Replace those references with functions compiled above from the exact
    # registered engine bytes, never with an already-cached implementation.
    helper.run_engine = engine_module.run_engine
    serializer.hash_engine_inputs = engine_module.hash_engine_inputs
    frames = serializer.deserialize_engine_frames(snapshot_bytes)
    if serializer.hash_engine_inputs(frames) != engine_input_hash:
        raise ValueError("selected engine frame snapshot differs from the execution inputs")

    setup_counts = helper.available_setup_counts_by_symbol(frames)
    _eligible_indices, trusted_eligible_counts = helper._eligible_clock(frames, engine_config)
    plan_seed = replay_contract.get("seed")
    trial_seed = trial_spec.get("seed")
    if type(plan_seed) is not int or type(trial_seed) is not int:
        raise ValueError("registered raw-control plan and trial seeds must be exact integers")
    plan_contract_hash = gov.digest(dict(replay_contract))
    raw_control_payload = dict(helper.replay_registered_controls(
        frames,
        engine_config,
        plan_seed,
        replay_contract["extra_latency_bars"],
        replay_contract["random_runs"],
    ))
    raw_control_payload.update({
        "implementation_artifact": dict(helper_pin),
        "frames_serializer_artifact": dict(serializer_pin),
        "trial_seed": trial_seed,
        "plan_contract_hash": plan_contract_hash,
        "source_window_id": replay_contract["source_window_id"],
    })
    helper.validate_control_replay_payload(
        raw_control_payload,
        replay_contract,
        expected_engine_config=engine_config,
        actual_engine_input_hash=engine_input_hash,
        decision_count=execution["decision_count"],
        setup_counts_by_symbol=setup_counts,
        trusted_eligible_bar_counts_by_symbol=trusted_eligible_counts,
        trial_seed=trial_seed,
        plan_contract_hash=plan_contract_hash,
    )

    wrapper = {
        "artifact_kind": "registered_selected_trial_raw_control_replay",
        "schema_version": "selected_trial_raw_control_replay_v1",
        "experiment_id": plan["experiment_id"],
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "strategy_identity_hash": plan_identity["identity_hash"],
        "registration_hash": registration["registration_hash"],
        "plan_contract_hash": plan_contract_hash,
        "selected_trial_id": selected_trial_id,
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_reference["sha256"],
        "selected_execution_sha256": execution_reference["sha256"],
        "engine_input_hash": engine_input_hash,
        "decision_count": execution["decision_count"],
        "trial_seed": trial_seed,
        "source_window_id": replay_contract["source_window_id"],
        "implementation_artifact": dict(helper_pin),
        "frames_serializer_artifact": dict(serializer_pin),
        "raw_control_payload": raw_control_payload,
    }
    relative = (
        Path("analysis/research_protocol/raw_control_replays_v2")
        / plan["experiment_id"]
        / receipt["receipt_hash"]
        / "control_replay.json"
    ).as_posix()
    return _publish_json_artifact(root, relative, wrapper)


def run_selected_trial_walk_forward_replay(
    project_root: str | Path,
    registration_reference: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay and immutably publish the validator-selected registered folds.

    The governance report, sealed receipt/outcome, and selected result are
    authenticated before registered input bytes are captured or fold execution
    starts. The returned artifact remains execution evidence; it never changes
    any research report check status.
    """
    root = Path(project_root).resolve(strict=True)
    if not isinstance(report, Mapping):
        raise ValueError("selected walk-forward replay requires a report object")
    validated = gov._validate_report_v2(dict(report), root)
    if not isinstance(validated, Mapping) or validated.get("report_hash") != gov.digest(dict(report)):
        raise ValueError("v2 validator did not attest this report")

    registration = _canonical_registration(root, registration_reference)
    if report.get("registration") != dict(registration_reference):
        raise ValueError("selected walk-forward report uses a different registration reference")
    plan = registration["plan"]
    selected_trial_id = report.get("selected_trial_id")
    validated_winner = validated.get("selected_trial_id")
    if not isinstance(validated_winner, str) or not validated_winner or selected_trial_id != validated_winner:
        raise ValueError("report selected_trial_id does not match the validated train-only winner")

    trials = report.get("trials")
    if not isinstance(trials, list):
        raise ValueError("validated v2 report trials are malformed")
    selected_trial = next(
        (item for item in trials if isinstance(item, Mapping) and item.get("trial_id") == selected_trial_id),
        None,
    )
    if selected_trial is None:
        raise ValueError("validated winner is absent from the report trials")

    state = get_trial_execution_state(root, registration)
    if state.get("seal_status") != "SEALED" or report.get("trial_execution_seal_hash") != state.get("seal_hash"):
        raise ValueError("selected walk-forward replay requires the matching sealed terminal receipt set")
    receipt = next(
        (item for item in state["claims"] if item.get("trial_id") == selected_trial_id),
        None,
    )
    outcome = next(
        (item for item in state["outcomes"] if item.get("trial_id") == selected_trial_id),
        None,
    )
    if receipt is None or outcome is None:
        raise ValueError("validated winner has no matching durable receipt and outcome")
    if (
        selected_trial.get("receipt") != receipt
        or selected_trial.get("status") != outcome.get("status")
        or selected_trial.get("started_at") != outcome.get("started_at")
        or selected_trial.get("finished_at") != outcome.get("finished_at")
        or selected_trial.get("artifact") != outcome.get("result_artifact")
        or outcome.get("receipt_hash") != receipt.get("receipt_hash")
    ):
        raise ValueError("selected report trial does not match its durable receipt and outcome")

    result_reference = selected_trial.get("artifact")
    result = gov._read_verified_json(root, result_reference)
    if (
        result.get("trial_id") != selected_trial_id
        or result.get("receipt_hash") != receipt.get("receipt_hash")
        or result.get("parameter_hash") != receipt.get("parameter_hash")
        or result.get("status") != outcome.get("status")
        or result.get("started_at") != selected_trial.get("started_at")
        or result.get("finished_at") != selected_trial.get("finished_at")
        or result.get("train_score") != selected_trial.get("train_score")
        or result.get("reason") != selected_trial.get("reason")
        or result.get("score_window") != "train_only"
        or result.get("train_observations_artifact")
        != selected_trial.get("train_observations_artifact")
    ):
        raise ValueError("selected result artifact does not match its report, receipt, and outcome")

    trial_specs = gov._trial_specs_by_id(plan)
    trial_spec = trial_specs.get(selected_trial_id) if trial_specs is not None else None
    if trial_spec is None or trial_spec.get("trial_config_hash") != receipt.get("parameter_hash"):
        raise ValueError("selected trial does not match its registered candidate adapter configuration")
    input_refs = plan.get("inputs")
    if not isinstance(input_refs, list) or not input_refs:
        raise ValueError("selected walk-forward replay requires captured registered inputs")
    inputs = verify_registered_inputs(root, input_refs)

    from analysis.strategy_factory import registered_walk_forward_execution as walk_forward

    replay_function = walk_forward.replay_registered_walk_forward_folds
    replay_kwargs = {}
    if plan.get("execution", {}).get("walk_forward_lifecycle") == "continuous_shared_engine_v1":
        replay_function = walk_forward.replay_registered_forward_isolated
        replay_kwargs = {"project_root": root}
    replay = replay_function(
        registration,
        trial_spec,
        receipt,
        result_reference,
        inputs,
        **replay_kwargs,
    )
    if not isinstance(replay, Mapping):
        raise ValueError("registered walk-forward replay returned a malformed result")
    replay = dict(replay)
    validation_status = replay.get("validation_status")
    status = replay.get("status")
    if validation_status != "NOT_VALIDATED" or status not in {"EXECUTED", "CAPABILITY_REQUIRED"}:
        raise ValueError("registered walk-forward replay must remain EXECUTED or CAPABILITY_REQUIRED/NOT_VALIDATED")

    schedule = plan.get("walk_forward_schedule")
    expected_schedule_hash = schedule.get("schedule_sha256", "") if isinstance(schedule, Mapping) else ""
    expected_bindings = {
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "registration_hash": registration["registration_hash"],
        "selected_trial_id": selected_trial_id,
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_reference["sha256"],
        "fold_schedule_sha256": expected_schedule_hash,
    }
    if any(replay.get(key) != value for key, value in expected_bindings.items()):
        raise ValueError("registered walk-forward replay differs from its selected report identity")
    if status == "CAPABILITY_REQUIRED":
        if replay.get("folds") not in (None, []):
            raise ValueError("unsupported registered walk-forward replay cannot contain executed folds")
    else:
        walk_forward.validate_registered_walk_forward_replay(replay, plan)

    report_sha256 = gov.digest(dict(report))
    base = (
        Path("analysis/research_protocol/walk_forward_replays_v2")
        / plan["experiment_id"]
        / receipt["receipt_hash"]
        / report_sha256
    )
    source_replay_reference = _publish_json_artifact(
        root,
        (base / "source_replay.json").as_posix(),
        replay,
    )
    fold_references: list[dict[str, Any]] = []
    if status == "EXECUTED":
        from analysis.strategy_factory.temporal_validation import WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS

        for index, fold in enumerate(replay["folds"], start=1):
            artifacts = fold["artifacts"]
            artifact_refs: dict[str, dict[str, str]] = {}
            artifact_hashes: dict[str, str] = {}
            for name in WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS:
                payload = artifacts[name]
                relative = (base / "folds" / f"fold-{index:04d}" / f"{name}.json").as_posix()
                artifact_refs[name] = _publish_json_artifact(root, relative, payload)
                artifact_hashes[name] = payload["artifact_sha256"]
            fold_references.append({
                "fold_id": fold["fold_id"],
                "symbol": fold["symbol"],
                "status": fold["status"],
                "binding": {
                    key: fold[key]
                    for key in (
                        "candidate_id", "candidate_version", "strategy_identity_hash",
                        "registration_hash", "selected_trial_id", "selected_receipt_hash",
                        "selected_result_sha256", "fold_schedule_sha256", "raw_input_hashes",
                        "fold_id", "symbol", "train_start", "train_end_exclusive",
                        "test_start", "test_end_exclusive",
                    )
                },
                "refit_evidence_sha256": fold["refit_evidence_sha256"],
                "artifacts": artifact_refs,
                "artifact_payload_sha256": artifact_hashes,
            })

    manifest = {
        "artifact_kind": "registered_selected_trial_walk_forward_replay",
        "schema_version": "selected_trial_walk_forward_replay_v1",
        "status": status,
        "validation_status": "NOT_VALIDATED",
        "reason": replay.get("reason"),
        "experiment_id": plan["experiment_id"],
        **expected_bindings,
        "registration_artifact": dict(registration_reference),
        "report_sha256": report_sha256,
        "source_replay_artifact": source_replay_reference,
        "source_replay_sha256": gov.digest(replay),
        "folds": fold_references,
    }
    manifest_reference = _publish_json_artifact(
        root,
        (base / "walk_forward_replay.json").as_posix(),
        manifest,
    )
    return {
        "artifact": manifest_reference,
        "status": status,
        "validation_status": "NOT_VALIDATED",
    }


def _existing_claim_result(
    root: Path,
    registration: dict[str, Any],
    receipt: dict[str, Any],
) -> dict[str, Any]:
    """Recover publication only; never execute a previously claimed trial twice."""
    primary = _result_relative_path(registration, receipt)
    recovery = _result_relative_path(registration, receipt, recovery=True)
    # POSIX immutable publication is link-then-unlink. If the process died in
    # that tiny window, normalize only a verified target/staging inode pair
    # before the strict reader rejects its temporary link count.
    recover_root_relative_artifact_publication(root, primary)
    recover_root_relative_artifact_publication(root, recovery)
    malformed_primary = False
    try:
        existing = _read_existing_result(root, primary)
    except _MalformedTrialArtifact:
        existing = None
        malformed_primary = True
    if existing is not None:
        try:
            outcome = record_trial_outcome(root, registration, receipt, existing[1])
            return {
                "status": outcome["status"],
                "receipt": receipt,
                "result_artifact": existing[1],
                "outcome": outcome,
                "recovered_publication": True,
            }
        except ArtifactIntegrityError:
            # Never downgrade a path/hash/reparse failure into ordinary
            # strategy ERROR evidence; the result's integrity is unresolved.
            raise
        except (ValueError, KeyError, TypeError):
            malformed_primary = True

    recovered_payload = _recover_published_execution(root, registration, receipt)
    if recovered_payload is not None:
        reference = _publish_result(
            root,
            registration,
            receipt,
            recovered_payload,
            recovery=malformed_primary,
        )
        outcome = record_trial_outcome(root, registration, receipt, reference)
        return {
            "status": outcome["status"],
            "receipt": receipt,
            "result_artifact": reference,
            "outcome": outcome,
            "recovered_publication": True,
        }

    if malformed_primary:
        # Keep the invalid immutable primary artifact for audit. A deterministic
        # recovery artifact lets a retry after a crash reuse the same bytes.
        reason = "pending claim had an invalid result artifact; re-execution is forbidden"
        payload = _result_payload(registration, receipt, status="ERROR", reason=reason)
        reference = _publish_result(root, registration, receipt, payload, recovery=True)
        outcome = record_trial_outcome(root, registration, receipt, reference)
        return {
            "status": "ERROR",
            "receipt": receipt,
            "result_artifact": reference,
            "outcome": outcome,
            "recovered_publication": True,
        }

    reason = "prior claim has no terminal result; re-execution is forbidden"
    payload = _result_payload(registration, receipt, status="ERROR", reason=reason)
    reference = _publish_result(root, registration, receipt, payload)
    outcome = record_trial_outcome(root, registration, receipt, reference)
    return {
        "status": "ERROR",
        "receipt": receipt,
        "result_artifact": reference,
        "outcome": outcome,
        "recovered_publication": True,
    }


def run_registered_trial(
    project_root: str | Path,
    registration_reference: Mapping[str, Any],
    trial_id: str,
) -> dict[str, Any]:
    """Claim a registered v2 trial, then run only a static raw-data adapter.

    Canonical plan/registration authentication may read the control-plane
    registration and blueprint metadata. The durable claim is committed before
    the runner resolves any full registered input bytes or invokes strategy,
    model-fit, or execution code. Migrated LONG and SHORT adapters capture
    their raw decision traces and ledgers; other candidate versions remain
    ``CAPABILITY_REQUIRED`` and no adapter result is a scientific PASS.
    """
    root = Path(project_root).resolve(strict=True)
    registration = _canonical_registration(root, registration_reference)
    plan = registration["plan"]
    trial_specs = gov._trial_specs_by_id(plan)
    from analysis.pipeline_contracts import validate_strategy_definition_binding
    validate_strategy_definition_binding(plan)
    if trial_specs is None:
        raise ValueError("CAPABILITY_REQUIRED: v2 execution requires a preregistered trial_specs roster")
    if not isinstance(trial_id, str) or trial_id not in trial_specs:
        raise ValueError("trial_id is not registered in trial_specs")

    # Serialize the complete check→claim/recover→publish→outcome sequence.
    # The receipt-store lock is distinct, so calls below may safely acquire it.
    with trial_dispatch_lock(root, registration, trial_id):
        # State must be re-read only after ownership; otherwise concurrent
        # invocations can mistake an active claim for a crashed one.
        state = get_trial_execution_state(root, registration)
        prior = next((item for item in state["claims"] if item["trial_id"] == trial_id), None)
        if prior is not None:
            prior_outcome = next((item for item in state["outcomes"] if item["trial_id"] == trial_id), None)
            if prior_outcome is not None:
                return {
                    "status": prior_outcome["status"],
                    "receipt": prior,
                    "result_artifact": prior_outcome["result_artifact"],
                    "outcome": prior_outcome,
                    "recovered_publication": False,
                    "already_terminal": True,
                }
            return _existing_claim_result(root, registration, prior)

        spec = trial_specs[trial_id]
        identity = plan["strategy_identity"]
        receipt = claim_trial(
            root,
            registration,
            trial_id,
            strategy_identity_hash=identity["identity_hash"],
            parameter_hash=spec["trial_config_hash"],
            candidate_family=plan["candidate_family"],
            evaluated_periods=plan["evaluated_periods"],
        )

        adapter_key = (plan["candidate_id"], plan["candidate_version"])
        adapter = _STATIC_ADAPTERS.get(adapter_key)
        if _is_rule_plan(plan):
            from research.execution.rule_execution import execute_rule_trial_isolated
            adapter = execute_rule_trial_isolated
        finished_at = None
        train_score = None
        train_observations_artifact = None
        if adapter is not None:
            execution_artifacts = None
            execution_started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            try:
                # Only code snapshots are loaded in the parent. Historical and
                # context bytes are validated/read by the isolated worker after
                # the durable claim has been committed.
                code_refs = [ref for ref in plan["inputs"] if ref.get("role") == "code"]
                code_inputs = verify_registered_inputs(root, code_refs)
                executed = adapter(plan, spec, receipt, code_inputs, project_root=root)
                if adapter_key[1] == SHORT_REGISTERED_EXECUTION_VERSION and not _is_rule_plan(plan):
                    execution_artifacts = _publish_short_execution_artifacts(
                        root,
                        registration,
                        receipt,
                        executed,
                        execution_started_at=execution_started_at,
                    )
                else:
                    execution_artifacts = _publish_long_execution_artifacts(
                        root,
                        registration,
                        receipt,
                        spec,
                        executed,
                        execution_started_at=execution_started_at,
                    )
                status = executed["status"]
                reason = executed["reason"]
                if status == "RESEARCH_MORE":
                    execution_payload = gov._read_verified_json(
                        root, execution_artifacts["execution"]
                    )
                    finish_value = execution_payload.get("execution_finished_at")
                    finish_time = gov._evidence_time(
                        finish_value, "registered execution finished_at"
                    )
                    if finish_time < gov._evidence_time(
                        execution_started_at, "registered execution started_at"
                    ):
                        raise ValueError("registered execution finish precedes its start")
                    ledger_payload = gov._read_verified_json(
                        root, execution_artifacts["ledger"]
                    )
                    train_observations_artifact, train_score = _publish_train_observations(
                        root, registration, receipt, ledger_payload
                    )
                    finished_at = finish_value
            except LongExecutionCapabilityRequired as exc:
                execution_artifacts = None
                status = "CAPABILITY_REQUIRED"
                reason = str(exc)
            except ArtifactIntegrityError:
                raise
            except Exception as exc:
                execution_artifacts = None
                finished_at = None
                train_score = None
                train_observations_artifact = None
                status = "CAPABILITY_REQUIRED" if isinstance(exc, ValueError) and "CAPABILITY_REQUIRED" in str(exc) else "ERROR"
                lane = "RULE" if _is_rule_plan(plan) else "SHORT" if adapter_key[1] == SHORT_REGISTERED_EXECUTION_VERSION else "LONG"
                reason = f"registered raw {lane} execution failed ({type(exc).__name__}): {exc}"
        else:
            execution_artifacts = None
            status = "CAPABILITY_REQUIRED"
            reason = (
                "no statically registered v2 raw-data adapter for "
                f"{plan['candidate_id']}@{plan['candidate_version']}"
            )

        payload = _result_payload(
            registration,
            receipt,
            status=status,
            reason=reason,
            execution_artifacts=execution_artifacts,
            finished_at=finished_at,
            train_score=train_score,
            train_observations_artifact=train_observations_artifact,
        )
        result_reference = _publish_result(root, registration, receipt, payload)
        outcome = record_trial_outcome(root, registration, receipt, result_reference)
        return {
            "status": status,
            "receipt": receipt,
            "result_artifact": result_reference,
            "outcome": outcome,
            "recovered_publication": False,
            "already_terminal": False,
        }


__all__ = [
    "run_registered_trial",
    "run_selected_trial_control_replay",
    "run_selected_trial_walk_forward_replay",
]
