"""Source-pinned continuous SHORT refit and fixed-rule LONG forward evidence.

New plans share one lifecycle over every fold and a price-only runoff. Legacy
flat-fold replays remain readable diagnostics, never new scientific acceptance.
Execution evidence is NOT_VALIDATED until governance recomputes its content.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping

import pandas as pd

from analysis.pipeline_contracts import StrategyIdentity
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from analysis.strategy_factory.decision_trace import (
    BoundDecisionTrace,
    _observed_availability_for_trace,
    bind_decision_trace,
    deserialize_decision_trace,
)
from analysis.strategy_factory.registered_trial_inputs import RegisteredTrialInputs
from analysis.strategy_factory.temporal_validation import (
    CONTINUOUS_FORWARD_POLICY,
    FIXED_RULE_FORWARD_METHOD,
    WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS,
    normalize_walk_forward_schedule,
    validate_registered_fold_coverage,
    walk_forward_schedule_hash,
)
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS


_HASH_RE = re.compile(r"[0-9a-f]{64}")
_ARTIFACT_NAMES = tuple(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS)


# Fixed-rule LONG must not import an unpinned SHORT/model source closure.
def _short_adapter():
    from analysis.strategy_factory import registered_short_execution
    return registered_short_execution


def _candidate_identity(*args):
    return _short_adapter()._candidate_identity(*args)


def _execution_contract(*args):
    return _short_adapter()._execution_contract(*args)


def _validate_prepared_inputs(*args, **kwargs):
    return _short_adapter()._validate_prepared_inputs(*args, **kwargs)


def _verify_executable_source_bindings(*args):
    return _short_adapter()._verify_executable_source_bindings(*args)


def _verify_trial_claim(*args):
    return _short_adapter()._verify_trial_claim(*args)


def prepare_registered_short_inputs(*args):
    from analysis.strategy_factory.registered_short_input_adapter import prepare_registered_short_inputs as prepare
    return prepare(*args)


def _digest(value: Any) -> str:
    return gov.digest(value)


def _timestamp(value: Any, label: str) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be an aware UTC timestamp") from exc
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError(f"{label} must be an aware UTC timestamp")
    return stamp.tz_convert("UTC")


def _artifact(kind: str, binding: Mapping[str, Any], content: Mapping[str, Any]) -> dict[str, Any]:
    payload = {
        "artifact_kind": kind,
        "schema_version": "registered_walk_forward_fold_artifact_v1",
        **dict(binding),
        **dict(content),
    }
    payload["artifact_sha256"] = _digest(payload)
    return payload


def _match_refit(schedule_fold: Mapping[str, Any], evidence_rows: list[Mapping[str, Any]]) -> Mapping[str, Any]:
    symbol = schedule_fold["symbol"]
    expected = {
        "train_start": _timestamp(schedule_fold["train_start"], "scheduled train_start"),
        "train_end_exclusive": _timestamp(schedule_fold["train_end_exclusive"], "scheduled train_end"),
        "test_start": _timestamp(schedule_fold["test_start"], "scheduled test_start"),
        "test_end_exclusive": _timestamp(schedule_fold["test_end_exclusive"], "scheduled test_end"),
    }
    matches = []
    for evidence in evidence_rows:
        if evidence.get("symbol") != symbol:
            continue
        training = evidence.get("training_interval", {})
        calibration = evidence.get("calibration_interval", {})
        inference = evidence.get("inference_interval", {})
        actual = {
            "train_start": training.get("start"),
            "train_end_exclusive": training.get("end_exclusive"),
            "test_start": inference.get("start"),
            "test_end_exclusive": inference.get("end_exclusive"),
        }
        try:
            exact = all(_timestamp(actual[key], key) == value for key, value in expected.items())
            calibration_start = _timestamp(calibration.get("start"), "calibration start")
            calibration_end = _timestamp(calibration.get("end_exclusive"), "calibration end")
        except ValueError:
            exact = False
            calibration_start = calibration_end = None
        if exact and calibration_start == expected["train_end_exclusive"] and calibration_end == expected["test_start"]:
            matches.append(evidence)
    if len(matches) != 1:
        raise ValueError(
            f"CAPABILITY_REQUIRED: scheduled SHORT fold {schedule_fold['fold_id']} does not match exactly "
            "one registered purged-fit/calibration/inference window"
        )
    evidence = matches[0]
    fixed = evidence.get("fixed_parameters", {})
    if (
        evidence.get("calibration_label_uses") != "none"
        or _timestamp(evidence["training_max_label_available_at_plus_embargo"], "training label availability")
        >= expected["train_end_exclusive"]
        or fixed.get("horizon_bars") != 96
        or fixed.get("label_available_after_bars") != 97
        or fixed.get("model") != "HistGradientBoostingRegressor"
    ):
        raise ValueError("registered SHORT refit evidence does not satisfy its H96 causal-fit contract")
    return evidence


def _unsupported(plan: Mapping[str, Any], registration_hash: str, receipt: Mapping[str, Any], result_sha256: str,
                 schedule_hash: str, reason: str) -> dict[str, Any]:
    return {
        "artifact_kind": "registered_walk_forward_replay",
        "schema_version": "registered_walk_forward_replay_v1",
        "status": "CAPABILITY_REQUIRED",
        "validation_status": "NOT_VALIDATED",
        "reason": reason,
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": plan.get("strategy_identity", {}).get("identity_hash"),
        "registration_hash": registration_hash,
        "selected_trial_id": receipt.get("trial_id"),
        "selected_receipt_hash": receipt.get("receipt_hash"),
        "selected_result_sha256": result_sha256,
        "fold_schedule_sha256": schedule_hash,
    }


def replay_registered_walk_forward_folds(
    registration: Mapping[str, Any],
    trial_spec: Mapping[str, Any],
    receipt: Mapping[str, Any],
    selected_result_reference: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
) -> dict[str, Any]:
    """Refit and execute supported immutable folds from captured registered inputs.

    The registration and result reference must already have been authenticated
    by the registered runner. The function independently verifies input bytes,
    receipt identity, schedule hash, adapter source pins, and every fold edge.
    """
    if not isinstance(registration, Mapping) or not isinstance(registration.get("plan"), Mapping):
        raise ValueError("walk-forward replay requires a canonical registration")
    plan = registration["plan"]
    registration_hash = registration.get("registration_hash")
    if not isinstance(registration_hash, str) or not _HASH_RE.fullmatch(registration_hash):
        raise ValueError("walk-forward replay registration hash is malformed")
    if (
        not isinstance(selected_result_reference, Mapping)
        or set(selected_result_reference) != {"path", "sha256"}
        or not isinstance(selected_result_reference.get("path"), str)
        or not isinstance(selected_result_reference.get("sha256"), str)
        or not _HASH_RE.fullmatch(selected_result_reference["sha256"])
    ):
        raise ValueError("walk-forward replay selected result reference is malformed")
    result_sha256 = selected_result_reference["sha256"]
    if not isinstance(receipt, Mapping) or not isinstance(trial_spec, Mapping):
        raise ValueError("walk-forward replay requires its selected receipt and trial spec")
    if (
        receipt.get("trial_id") != trial_spec.get("trial_id")
        or receipt.get("parameter_hash") != trial_spec.get("trial_config_hash")
    ):
        raise ValueError("walk-forward replay selected trial and receipt identity differ")
    identity_payload = plan.get("strategy_identity")
    if not isinstance(identity_payload, Mapping):
        raise ValueError("walk-forward replay strategy identity is missing")
    identity = StrategyIdentity.from_dict(identity_payload)
    if (
        identity.candidate_id != plan.get("candidate_id")
        or identity.candidate_version != plan.get("candidate_version")
        or receipt.get("strategy_identity_hash") != identity.identity_hash
    ):
        raise ValueError("walk-forward replay candidate/version/identity binding mismatch")
    schedule = plan.get("walk_forward_schedule")
    if not isinstance(schedule, Mapping):
        return _unsupported(
            plan, registration_hash, receipt, result_sha256, "",
            "CAPABILITY_REQUIRED: an immutable registered walk_forward_schedule is required",
        )
    schedule_hash = schedule.get("schedule_sha256")
    if not isinstance(schedule_hash, str) or walk_forward_schedule_hash(schedule) != schedule_hash:
        raise ValueError("walk-forward replay schedule hash mismatch")
    normalized = normalize_walk_forward_schedule(schedule)

    if plan.get("execution", {}).get("walk_forward_lifecycle") == CONTINUOUS_FORWARD_POLICY:
        return _continuous_replay(
            plan, normalized, identity, registration_hash, trial_spec, receipt,
            result_sha256, inputs,
        )

    if plan.get("candidate_id") == IDS[0]:
        return _unsupported(
            plan, registration_hash, receipt, result_sha256, schedule_hash,
            "LONG is a fixed-rule registered adapter with no training labels, fit policy, or fold refit API. "
            "A LONG replay requires a preregistered model/refit contract, label-availability semantics, "
            "training raw-input pins, and a fold-fit adapter before this gate can run.",
        )
    SHORT_REGISTERED_EXECUTION_VERSION = _short_adapter().SHORT_REGISTERED_EXECUTION_VERSION
    SHORT_EXECUTION_CONTRACT = _short_adapter().SHORT_EXECUTION_CONTRACT
    if plan.get("candidate_version") != SHORT_REGISTERED_EXECUTION_VERSION:
        return _unsupported(
            plan, registration_hash, receipt, result_sha256, schedule_hash,
            "CAPABILITY_REQUIRED: no registered raw fold-refit adapter exists for this candidate/version",
        )
    if not isinstance(inputs, RegisteredTrialInputs):
        raise TypeError("registered SHORT walk-forward replay requires captured RegisteredTrialInputs")

    candidate_id, regime_id = _candidate_identity(plan)
    if plan.get("candidate_id") != candidate_id:
        raise ValueError("registered SHORT candidate identity mismatch")
    if normalized["timeframe"] != "1h" or normalized["label_horizon_bars"] != 96:
        return _unsupported(
            plan, registration_hash, receipt, result_sha256, schedule_hash,
            "registered SHORT refit supports only its 1h H96 label contract",
        )

    _verify_trial_claim(plan, trial_spec, receipt)
    _verify_executable_source_bindings(plan, inputs)
    for reference in plan["inputs"]:
        entry = inputs.require(reference)
        if hashlib.sha256(entry.verified_bytes).hexdigest() != entry.sha256:
            raise ValueError("registered walk-forward captured input hash mismatch")
    prepared = prepare_registered_short_inputs(plan, inputs)
    frames = _validate_prepared_inputs(
        plan, prepared, inputs, candidate_id=candidate_id, regime_id=regime_id
    )
    if normalized["embargo_bars"] != prepared.embargo_bars:
        raise ValueError("registered walk-forward embargo differs from the SHORT refit adapter")
    raw_input_hashes, registered_inputs = _raw_input_manifest(plan, prepared, inputs)
    contract, engine_config = _execution_contract(plan, trial_spec)
    if contract != SHORT_EXECUTION_CONTRACT:
        raise ValueError("registered SHORT walk-forward execution contract changed")
    scope_observed_availability = _observed_availability_for_trace(
        frames,
        prepared.observed_available_at,
        unknown_ohlcv_availability=plan.get("input_time_policy", {}).get(
            "unknown_ohlcv_availability", "require_observed"
        ),
    )

    common = {
        "candidate_id": candidate_id,
        "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "strategy_identity_hash": identity.identity_hash,
        "registration_hash": registration_hash,
        "selected_trial_id": receipt["trial_id"],
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_sha256,
        "fold_schedule_sha256": schedule_hash,
        "raw_input_hashes": raw_input_hashes,
    }
    fold_results: list[dict[str, Any]] = []
    for scheduled in normalized["folds"]:
        refit = _match_refit(scheduled, list(prepared.rolling_evidence))
        start = _timestamp(scheduled["test_start"], "test_start")
        end = _timestamp(scheduled["test_end_exclusive"], "test_end_exclusive")
        expected_index = pd.date_range(start, end, freq="1h", inclusive="left")
        test_frame = frames[scheduled["symbol"]].loc[(frames[scheduled["symbol"]].index >= start)
                                                      & (frames[scheduled["symbol"]].index < end)].copy()
        if expected_index.empty or not test_frame.index.equals(expected_index):
            raise ValueError(f"registered SHORT fold {scheduled['fold_id']} is outside exact raw-input coverage")
        test_frame.attrs = {}
        fold_frames = {scheduled["symbol"]: test_frame}
        engine = run_engine(fold_frames, **engine_config)
        observed_map = None
        if scope_observed_availability is not None:
            observed_map = {
                scheduled["symbol"]: scope_observed_availability[
                    scheduled["symbol"]
                ].reindex(expected_index)
            }
        trace = bind_decision_trace(
            engine,
            fold_frames,
            identity,
            observed_available_at=observed_map,
        )
        ledger_rows = []
        for raw_trade in engine["trades"]:
            row = dict(raw_trade)
            row["aggregate_round_trip_cost_bps"] = float(contract["round_trip_cost_bps"])
            row["funding_status"] = "NOT_MODELED"
            row["trade_id"] = _digest({
                "candidate_id": identity.candidate_id,
                "strategy_identity_hash": identity.identity_hash,
                "symbol": row.get("symbol"),
                "side": row.get("side"),
                "signal_time": row.get("signal_time"),
                "entry_time": row.get("entry_time"),
                "exit_time": row.get("exit_time"),
            })
            ledger_rows.append(row)

        binding = {
            **common,
            "fold_id": scheduled["fold_id"],
            "symbol": scheduled["symbol"],
            "train_start": scheduled["train_start"],
            "train_end_exclusive": scheduled["train_end_exclusive"],
            "test_start": scheduled["test_start"],
            "test_end_exclusive": scheduled["test_end_exclusive"],
        }
        manifest = _artifact("registered_walk_forward_raw_input_manifest", binding, {
            "registered_raw_inputs": registered_inputs,
            "adapter_input_hashes": dict(prepared.input_hashes),
            "refit_evidence": dict(refit),
        })
        signal_rows = _artifact("registered_walk_forward_signal_rows", binding, {
            "rows": [
                {"symbol": scheduled["symbol"], "bar_open": stamp.isoformat(), "setup": bool(value)}
                for stamp, value in test_frame["setup"].items()
            ],
        })
        trace_payload = _artifact("registered_walk_forward_decision_trace", binding, trace.to_dict())
        execution_payload = _artifact("registered_walk_forward_shared_engine_execution", binding, {
            "engine_input_hash": trace.engine_input_hash,
            "decision_trace_hash": trace.trace_hash,
            "decision_count": len(trace.rows),
            "trade_count": len(ledger_rows),
            "execution_contract": contract,
            "engine_result": engine,
        })
        ledger_payload = _artifact("registered_walk_forward_trade_ledger", binding, {
            "ledger_hash": _digest(ledger_rows),
            "rows": ledger_rows,
        })
        fold_results.append({
            **binding,
            "status": "EXECUTED",
            "refit_evidence_sha256": _digest(dict(refit)),
            "artifacts": {
                "raw_input_manifest": manifest,
                "signal_rows": signal_rows,
                "decision_trace": trace_payload,
                "shared_engine_execution": execution_payload,
                "trade_ledger": ledger_payload,
            },
        })

    validate_registered_fold_coverage(normalized, fold_results)
    replay = {
        "artifact_kind": "registered_walk_forward_replay",
        "schema_version": "registered_walk_forward_replay_v1",
        "status": "EXECUTED",
        "validation_status": "NOT_VALIDATED",
        "reason": (
            "Registered SHORT folds were refit from pinned raw inputs and replayed through the shared engine. "
            "Economic acceptance and governance recomputation remain separate gates."
        ),
        **common,
        "folds": fold_results,
    }
    replay["replay_sha256"] = _digest(replay)
    validate_registered_walk_forward_replay(replay, plan, raw_input_hashes=raw_input_hashes)
    return replay


def _raw_input_manifest(plan: Mapping[str, Any], prepared: Any, inputs: RegisteredTrialInputs):
    references = plan.get("inputs")
    if not isinstance(references, list) or not references:
        raise ValueError("registered walk-forward replay requires the pinned input roster")
    registered: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    captured_hashes = set()
    for ref in references:
        entry = inputs.require(ref)
        actual = hashlib.sha256(entry.verified_bytes).hexdigest()
        if actual != entry.sha256 or actual != ref.get("sha256"):
            raise ValueError("registered walk-forward captured input hash mismatch")
        if ref.get("role") == "code":
            continue
        path = str(ref["path"]).replace("\\", "/")
        digest = str(ref["sha256"])
        if path in hashes:
            raise ValueError("registered walk-forward raw input path is duplicated")
        hashes[path] = digest
        captured_hashes.add(digest)
        registered.append({
            "path": path,
            "sha256": digest,
            "input_kind": ref.get("input_kind"),
            "symbol": ref.get("symbol"),
            "role": ref.get("role"),
        })
    if not hashes:
        raise ValueError("registered walk-forward replay has no pinned raw inputs")
    if not isinstance(prepared.input_hashes, Mapping) or not prepared.input_hashes:
        raise ValueError("registered SHORT prepared inputs omit source hashes")
    for label, digest in prepared.input_hashes.items():
        if not isinstance(label, str) or digest not in captured_hashes:
            raise ValueError("prepared SHORT input hash is not bound to captured registered raw bytes")
    return hashes, registered


def _verify_forward_source_pins(plan, inputs):
    """The forward algorithm and schedule parser are executable inputs, too."""
    root = Path(__file__).resolve().parents[2]
    for relative in (
        "analysis/strategy_factory/registered_walk_forward_execution.py",
        "analysis/strategy_factory/temporal_validation.py",
    ):
        matches = [ref for ref in plan["inputs"] if ref.get("role") == "code"
                   and str(ref.get("path", "")).replace("\\", "/") == relative]
        if len(matches) != 1:
            raise ValueError(f"continuous forward execution requires one source pin: {relative}")
        captured = inputs.require(matches[0])
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != captured.sha256 or hashlib.sha256(captured.verified_bytes).hexdigest() != actual:
            raise ValueError(f"continuous forward execution source drift: {relative}")


def replay_registered_forward_isolated(registration, trial_spec, receipt, result_ref, inputs, *, project_root):
    """Replay captured code in a fresh interpreter, never cached parent imports.

    This is transport for the same raw adapter/shared engine, not another
    backtest implementation. Only code is staged; registered market bytes are
    reverified against their original immutable references in the worker.
    """
    _verify_forward_source_pins(registration["plan"], inputs)
    root = Path(project_root).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="tradebotu-forward-") as directory:
        source_root = Path(directory).resolve(strict=True)
        for ref in registration["plan"]["inputs"]:
            if ref.get("role") != "code":
                continue
            relative = str(ref["path"]).replace("\\", "/")
            parts = relative.split("/")
            if relative.startswith("/") or ":" in relative or any(part in {"", ".", ".."} for part in parts):
                raise ValueError("continuous forward worker code path is unsafe")
            entry = inputs.require(ref)
            if hashlib.sha256(entry.verified_bytes).hexdigest() != ref["sha256"]:
                raise ValueError("continuous forward worker code hash mismatch")
            target = source_root.joinpath(*parts)
            if not target.resolve().is_relative_to(source_root):
                raise ValueError("continuous forward worker code escaped its source tree")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(entry.verified_bytes)
        request = {"registration": registration, "trial_spec": trial_spec, "receipt": receipt, "result_ref": result_ref}
        (source_root / "request.json").write_text(json.dumps(request, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        child = r'''import importlib.machinery, json, sys, types
from pathlib import Path
source = Path(sys.argv[1]).resolve(strict=True)
root = Path(sys.argv[2]).resolve(strict=True)
sys.path[:] = [str(source), *[p for p in sys.path if p and Path(p).resolve() != root and Path(p).resolve() != source]]
for name, relative in (("analysis", "analysis"), ("analysis.strategy_factory", "analysis/strategy_factory"), ("data", "data")):
    module = types.ModuleType(name)
    module.__path__ = [str(source / relative)]
    module.__package__ = name
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    module.__spec__.submodule_search_locations = module.__path__
    sys.modules[name] = module
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.registered_walk_forward_execution import replay_registered_walk_forward_folds
from analysis.strategy_factory import research_governance as gov
request = json.loads((source / "request.json").read_text(encoding="utf-8"))
plan = request["registration"]["plan"]
gov.validate_plan(plan, root)
inputs = verify_registered_inputs(root, plan["inputs"])
result = replay_registered_walk_forward_folds(request["registration"], request["trial_spec"], request["receipt"], request["result_ref"], inputs)
def default(value):
    for method in ("item", "tolist", "isoformat"):
        function = getattr(value, method, None)
        if callable(function): return function()
    raise TypeError("unsupported forward output value")
(source / "output.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, default=default), encoding="utf-8")
'''
        environment = dict(os.environ, PYTHONPATH=str(source_root), PYTHONDONTWRITEBYTECODE="1")
        completed = subprocess.run([sys.executable, "-c", child, str(source_root), str(root)],
            cwd=source_root, env=environment, capture_output=True, text=True, check=False)
        output = source_root / "output.json"
        if completed.returncode or not output.is_file():
            raise RuntimeError(f"continuous forward worker failed: {(completed.stderr or 'no output')[-2000:]}")
        result = json.loads(output.read_text(encoding="utf-8"))
        validate_registered_walk_forward_replay(result, registration["plan"])
        return result


def _forward_clock(plan, schedule, config):
    start = min(_timestamp(f["test_start"], "test_start") for f in schedule["folds"])
    last = max(_timestamp(f["test_end_exclusive"], "test_end") for f in schedule["folds"])
    horizons = [config["horizon"]] + [rule["horizon"] for rule in (config.get("extensions") or {}).values()
                                     if rule is not None]
    # No new entry after the last test bar. Include delayed entry, the longest
    # registered protective/time exit, and broker notification bars.
    required = last + pd.Timedelta(hours=config["delay"] + max(horizons) + 2)
    limit = min(_timestamp(plan["scope"]["end"], "scope.end"),
                _timestamp(plan["split"]["holdout_start"], "holdout_start"))
    if start < _timestamp(plan["split"]["evaluation_start"], "evaluation_start") or last > limit:
        raise ValueError("continuous forward schedule is outside the evaluation clock")
    return start, min(required, limit), required


def _fold_owners(schedule):
    owners = {}
    for fold in schedule["folds"]:
        for stamp in pd.date_range(fold["test_start"], fold["test_end_exclusive"], freq="1h", inclusive="left"):
            key = (fold["symbol"], stamp)
            if key in owners:
                raise ValueError("continuous forward test clocks overlap")
            owners[key] = fold["fold_id"]
    return owners


def _continuous_fold_views(common, schedule, parent, refits):
    """Views, not new executions: a trade belongs to its signal-bar fold."""
    trace = deserialize_decision_trace(parent["decision_trace"])
    owners = _fold_owners(schedule)
    ledger_by_fold = {fold["fold_id"]: [] for fold in schedule["folds"]}
    for row in parent["ledger_rows"]:
        owner = owners.get((row["symbol"], _timestamp(row["signal_time"], "trade signal_time")))
        if owner is None:
            raise ValueError("continuous forward trade has no registered signal owner")
        ledger_by_fold[owner].append(row)
    output = []
    for scheduled in schedule["folds"]:
        fold_id = scheduled["fold_id"]
        rows = tuple(row for row in trace.rows if owners.get(
            (row.record.symbol, _timestamp(row.record.bar_open, "trace bar_open"))) == fold_id)
        view = BoundDecisionTrace(trace.strategy_identity, rows, trace.engine_input_hash)
        binding = {**common, **scheduled}
        ledger = ledger_by_fold[fold_id]
        refit = refits[fold_id]
        artifacts = {
            "raw_input_manifest": _artifact("registered_walk_forward_raw_input_manifest", binding, {
                "registered_raw_inputs": parent["registered_raw_inputs"],
                "adapter_input_hashes": parent["adapter_input_hashes"],
                "refit_evidence": refit,
            }),
            "signal_rows": _artifact("registered_walk_forward_signal_rows", binding, {
                "rows": [{"symbol": row.record.symbol, "bar_open": row.record.bar_open, "setup": row.setup}
                         for row in rows],
            }),
            "decision_trace": _artifact("registered_walk_forward_decision_trace", binding, {
                **view.to_dict(), "parent_trace_hash": trace.trace_hash,
            }),
            "shared_engine_execution": _artifact("registered_walk_forward_shared_engine_execution", binding, {
                "parent_execution_sha256": parent["execution_sha256"],
                "engine_input_hash": trace.engine_input_hash,
                "decision_trace_hash": view.trace_hash,
                "decision_count": len(rows), "trade_count": len(ledger),
                "execution_contract": parent["execution_contract"],
            }),
            "trade_ledger": _artifact("registered_walk_forward_trade_ledger", binding, {
                "ledger_hash": _digest(ledger), "rows": ledger,
            }),
        }
        output.append({**binding, "status": "EXECUTED", "refit_evidence_sha256": _digest(refit),
                       "artifacts": artifacts})
    return output


def _continuous_replay(plan, schedule, identity, registration_hash, trial_spec, receipt, result_hash, inputs):
    """One shared lifecycle over all folds, gaps and a price-only runoff tail."""
    if not isinstance(inputs, RegisteredTrialInputs):
        raise TypeError("continuous forward replay requires captured RegisteredTrialInputs")
    _verify_forward_source_pins(plan, inputs)
    is_fixed = schedule["method"] == FIXED_RULE_FORWARD_METHOD
    if is_fixed:
        from analysis.strategy_factory import registered_long_execution as long
        from analysis.strategy_factory.registered_long_input_adapter import prepare_registered_long_inputs
        if not gov._is_registered_long_execution_plan(dict(plan)):
            raise ValueError("fixed-rule forward method requires the registered LONG adapter")
        long._verify_trial_claim(plan, trial_spec, receipt)
        long._verify_executable_source_bindings(plan, inputs)
        contract, config = long._execution_contract(plan, trial_spec)
        prepared = prepare_registered_long_inputs(plan, inputs)
        frames = prepared.engine_frames
        refits = {f["fold_id"]: {"method": FIXED_RULE_FORWARD_METHOD,
                  "strategy_identity_hash": identity.identity_hash, "fit_performed": False,
                  "selection_window": "train_only"} for f in schedule["folds"]}
    else:
        candidate_id, regime_id = _candidate_identity(plan)
        if schedule["label_horizon_bars"] != 96:
            raise ValueError("continuous SHORT forward replay requires H96 refit labels")
        _verify_trial_claim(plan, trial_spec, receipt)
        _verify_executable_source_bindings(plan, inputs)
        prepared = prepare_registered_short_inputs(plan, inputs)
        frames = _validate_prepared_inputs(plan, prepared, inputs, candidate_id=candidate_id, regime_id=regime_id)
        if schedule["embargo_bars"] != prepared.embargo_bars:
            raise ValueError("continuous SHORT forward embargo differs from raw refit")
        contract, config = _execution_contract(plan, trial_spec)
        refits = {f["fold_id"]: dict(_match_refit(f, list(prepared.rolling_evidence))) for f in schedule["folds"]}
    if schedule["timeframe"] != "1h":
        raise ValueError("continuous forward engine supports only 1h")
    symbols = set(plan["scope"]["symbols"])
    if set(frames) != symbols or {f["symbol"] for f in schedule["folds"]} != symbols:
        raise ValueError("continuous forward folds must cover every registered symbol")
    hashes, refs = _raw_input_manifest(plan, prepared, inputs)
    observed = _observed_availability_for_trace(frames, prepared.observed_available_at,
        unknown_ohlcv_availability=plan.get("input_time_policy", {}).get("unknown_ohlcv_availability", "require_observed"))
    start, end, required_end = _forward_clock(plan, schedule, config)
    index = pd.date_range(start, end, freq="1h", inclusive="left")
    owners = _fold_owners(schedule)
    execution_frames = {}
    for symbol in sorted(symbols):
        frame = frames[symbol].loc[(frames[symbol].index >= start) & (frames[symbol].index < end)].copy()
        if index.empty or not frame.index.equals(index):
            raise ValueError("continuous forward execution requires exact raw clock including gaps/runoff")
        frame.loc[[ (symbol, stamp) not in owners for stamp in index ], "setup"] = False
        frame.attrs = {}
        execution_frames[symbol] = frame
    # Never instantiate per-fold brokers: pending entry, open position,
    # cooldown, extension and cross-symbol loss pause all survive boundaries.
    engine = run_engine(execution_frames, **config)
    trace = bind_decision_trace(engine, execution_frames, identity, observed_available_at=None if observed is None else {
        symbol: observed[symbol].reindex(index) for symbol in sorted(symbols)})
    ledger = []
    for trade in engine["trades"]:
        row = dict(trade)
        row["aggregate_round_trip_cost_bps"] = float(config["cost_bps"])
        row["funding_status"] = "NOT_MODELED"
        row["trade_id"] = _digest({"candidate_id": identity.candidate_id,
            "strategy_identity_hash": identity.identity_hash,
            **{key: row.get(key) for key in ("symbol", "side", "signal_time", "entry_time", "exit_time")}})
        ledger.append(row)
    unfinished = engine["unfinished"]
    complete = end == required_end and not unfinished["open"] and not unfinished["pending"] and not unfinished["broker_positions"]
    common = {"candidate_id": identity.candidate_id, "candidate_version": identity.candidate_version,
        "strategy_identity_hash": identity.identity_hash, "registration_hash": registration_hash,
        "selected_trial_id": receipt["trial_id"], "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_hash, "fold_schedule_sha256": walk_forward_schedule_hash(schedule),
        "raw_input_hashes": hashes}
    parent = {"schema_version": "continuous_forward_execution_v1", "lifecycle_policy": CONTINUOUS_FORWARD_POLICY,
        "schedule_method": schedule["method"], "initial_state": "flat", "trade_ownership_clock": "signal_bar_open",
        "start": start.isoformat(), "end_exclusive": end.isoformat(), "required_end_exclusive": required_end.isoformat(),
        "lifecycle_status": "COMPLETE" if complete else "NON_COMPARABLE",
        "execution_contract": contract, "engine_config": config, "engine_result": engine,
        "decision_trace": trace.to_dict(), "ledger_rows": ledger, "ledger_hash": _digest(ledger),
        "registered_raw_inputs": refs, "adapter_input_hashes": dict(prepared.input_hashes), "fold_rule_evidence": refits}
    parent["execution_sha256"] = _digest(parent)
    replay = {"artifact_kind": "registered_walk_forward_replay", "schema_version": "registered_walk_forward_replay_v2",
        "status": "EXECUTED", "validation_status": "NOT_VALIDATED",
        "reason": "Continuous raw execution; fixed-rule forward is not model refit. Lifecycle completeness, raw recomputation and economic acceptance are separate checks.",
        **common, "continuous_execution": parent,
        "folds": _continuous_fold_views(common, schedule, parent, refits)}
    replay["replay_sha256"] = _digest(replay)
    validate_registered_walk_forward_replay(replay, plan, raw_input_hashes=hashes)
    return replay


def _validate_continuous_replay(replay, plan, schedule):
    if replay.get("schema_version") != "registered_walk_forward_replay_v2":
        raise ValueError("continuous forward policy rejects flat per-fold replay")
    parent = replay.get("continuous_execution")
    if not isinstance(parent, dict) or parent.get("execution_sha256") != _digest({
        k: v for k, v in parent.items() if k != "execution_sha256"}):
        raise ValueError("continuous execution hash mismatch")
    if (parent.get("schema_version") != "continuous_forward_execution_v1"
            or parent.get("lifecycle_policy") != CONTINUOUS_FORWARD_POLICY
            or parent.get("schedule_method") != schedule["method"]
            or parent.get("initial_state") != "flat" or parent.get("trade_ownership_clock") != "signal_bar_open"):
        raise ValueError("continuous forward lifecycle contract mismatch")
    raw_refs = parent.get("registered_raw_inputs")
    if not isinstance(raw_refs, list) or not raw_refs or len({ref["path"] for ref in raw_refs}) != len(raw_refs):
        raise ValueError("continuous raw input roster must be non-empty and unique")
    if {ref["path"]: ref["sha256"] for ref in raw_refs} != replay["raw_input_hashes"]:
        raise ValueError("continuous raw input roster differs from bound hashes")
    if not set(parent["adapter_input_hashes"].values()).issubset(set(replay["raw_input_hashes"].values())):
        raise ValueError("continuous adapter inputs are outside registered raw hashes")
    if set(parent["fold_rule_evidence"]) != {fold["fold_id"] for fold in schedule["folds"]}:
        raise ValueError("continuous rule evidence must cover every fold")
    for fold in schedule["folds"]:
        rule = parent["fold_rule_evidence"][fold["fold_id"]]
        if schedule["method"] == FIXED_RULE_FORWARD_METHOD:
            if rule != {"method": FIXED_RULE_FORWARD_METHOD, "strategy_identity_hash": replay["strategy_identity_hash"],
                        "fit_performed": False, "selection_window": "train_only"}:
                raise ValueError("fixed-rule forward cannot invent model refits")
        else:
            _match_refit(fold, [rule])
    start, end, required = _forward_clock(plan, schedule, parent["engine_config"])
    if any(_timestamp(parent.get(key), key) != value for key, value in (
        ("start", start), ("end_exclusive", end), ("required_end_exclusive", required))):
        raise ValueError("continuous forward execution clock mismatch")
    trace = deserialize_decision_trace(parent["decision_trace"],
        expected_strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        expected_engine_input_hash=parent["engine_result"]["engine_input_hash"])
    clock = pd.date_range(start, end, freq="1h", inclusive="left")
    expected_keys = [(symbol, stamp) for symbol in sorted(plan["scope"]["symbols"]) for stamp in clock]
    if [(row.record.symbol, _timestamp(row.record.bar_open, "bar_open")) for row in trace.rows] != expected_keys:
        raise ValueError("continuous trace must cover every registered bar exactly once")
    owners = _fold_owners(schedule)
    if any(row.setup and (row.record.symbol, _timestamp(row.record.bar_open, "bar_open")) not in owners for row in trace.rows):
        raise ValueError("continuous forward gaps/runoff cannot introduce signals")
    engine = parent["engine_result"]
    engine_decisions = {(row["symbol"], _timestamp(row["bar_open"], "engine bar_open")): row for row in engine["decisions"]}
    if len(engine_decisions) != len(engine["decisions"]) or set(engine_decisions) != set(expected_keys):
        raise ValueError("continuous engine decisions differ from exact clock")
    for row in trace.rows:
        decision = engine_decisions[(row.record.symbol, _timestamp(row.record.bar_open, "bar_open"))]
        if decision["setup"] != row.setup or decision["decision"] != row.record.decision or decision["reason"] != row.record.reason:
            raise ValueError("continuous engine decisions disagree with trace")
    ledger = parent["ledger_rows"]
    if parent.get("ledger_hash") != _digest(ledger) or len(ledger) != len(engine["trades"]):
        raise ValueError("continuous ledger hash/count mismatch")
    if len({row["trade_id"] for row in ledger}) != len(ledger):
        raise ValueError("continuous ledger contains duplicate trade IDs")
    for row, raw in zip(ledger, engine["trades"], strict=True):
        if any(row.get(key) != value for key, value in raw.items()):
            raise ValueError("continuous ledger differs from actual execution")
        if row.get("funding_status") != "NOT_MODELED" or row.get("aggregate_round_trip_cost_bps") != parent["engine_config"]["cost_bps"]:
            raise ValueError("continuous ledger cost/funding contract mismatch")
        expected_id = _digest({"candidate_id": replay["candidate_id"],
            "strategy_identity_hash": replay["strategy_identity_hash"],
            **{key: row.get(key) for key in ("symbol", "side", "signal_time", "entry_time", "exit_time")}})
        if row["trade_id"] != expected_id:
            raise ValueError("continuous trade ID differs from its lifecycle")
        if not start <= _timestamp(row["signal_time"], "signal_time") < _timestamp(row["entry_time"], "entry_time") <= _timestamp(row["exit_time"], "exit_time") < end:
            raise ValueError("continuous ledger lifecycle is outside execution clock")
    unfinished = engine["unfinished"]
    complete = end == required and not unfinished["open"] and not unfinished["pending"] and not unfinished["broker_positions"]
    if complete and engine.get("broker_cash_match") is not True:
        raise ValueError("continuous completed execution must reconcile broker gross cash")
    if parent.get("lifecycle_status") != ("COMPLETE" if complete else "NON_COMPARABLE"):
        raise ValueError("continuous execution cannot hide unfinished lifecycle")
    common = {key: replay[key] for key in ("candidate_id", "candidate_version", "strategy_identity_hash", "registration_hash",
        "selected_trial_id", "selected_receipt_hash", "selected_result_sha256", "fold_schedule_sha256", "raw_input_hashes")}
    expected = _continuous_fold_views(common, schedule, parent, parent["fold_rule_evidence"])
    if replay["folds"] != expected:
        raise ValueError("continuous fold views differ from their parent execution")


def validate_registered_walk_forward_replay(
    replay: Mapping[str, Any], plan: Mapping[str, Any], *, raw_input_hashes: Mapping[str, str] | None = None
) -> None:
    """Adversarially validate replay bindings and complete schedule coverage."""
    schedule = plan.get("walk_forward_schedule")
    if not isinstance(schedule, Mapping):
        raise ValueError("registered walk-forward replay has no immutable schedule")
    schedule_hash = walk_forward_schedule_hash(schedule)
    identity = plan.get("strategy_identity", {})
    bindings = {
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": identity.get("identity_hash"),
        "fold_schedule_sha256": schedule_hash,
    }
    if not isinstance(replay, Mapping) or replay.get("status") != "EXECUTED" or replay.get("validation_status") != "NOT_VALIDATED":
        raise ValueError("walk-forward replay must remain execution evidence with NOT_VALIDATED status")
    if any(replay.get(key) != value for key, value in bindings.items()):
        raise ValueError("registered walk-forward replay candidate or schedule identity mismatch")
    if raw_input_hashes is not None and replay.get("raw_input_hashes") != dict(raw_input_hashes):
        raise ValueError("registered walk-forward replay raw input hashes mismatch")
    folds = replay.get("folds")
    normalized = validate_registered_fold_coverage(schedule, folds)
    if plan.get("execution", {}).get("walk_forward_lifecycle") == CONTINUOUS_FORWARD_POLICY:
        _validate_continuous_replay(replay, plan, normalized)
    elif replay.get("schema_version") != "registered_walk_forward_replay_v1":
        raise ValueError("unregistered continuous walk-forward lifecycle")
    expected_common = {
        **bindings,
        "registration_hash": replay.get("registration_hash"),
        "selected_trial_id": replay.get("selected_trial_id"),
        "selected_receipt_hash": replay.get("selected_receipt_hash"),
        "selected_result_sha256": replay.get("selected_result_sha256"),
        "raw_input_hashes": replay.get("raw_input_hashes"),
    }
    for index, (fold, scheduled) in enumerate(zip(folds, normalized["folds"], strict=True)):
        for key, value in expected_common.items():
            if fold.get(key) != value:
                raise ValueError(f"walk-forward fold[{index}] replay identity mismatch: {key}")
        if fold.get("status") != "EXECUTED":
            raise ValueError(f"walk-forward fold[{index}] was not executed")
        artifacts = fold.get("artifacts")
        if not isinstance(artifacts, Mapping) or set(artifacts) != set(_ARTIFACT_NAMES):
            raise ValueError(f"walk-forward fold[{index}] is missing required replay artifacts")
        for name, payload in artifacts.items():
            if not isinstance(payload, Mapping):
                raise ValueError(f"walk-forward fold[{index}] {name} artifact is malformed")
            if any(payload.get(key) != value for key, value in fold.items() if key in expected_common or key in {
                "fold_id", "symbol", "train_start", "train_end_exclusive", "test_start", "test_end_exclusive"
            }):
                raise ValueError(f"walk-forward fold[{index}] {name} binding mismatch")
            claimed = payload.get("artifact_sha256")
            unhashed = {key: value for key, value in payload.items() if key != "artifact_sha256"}
            if not isinstance(claimed, str) or claimed != _digest(unhashed):
                raise ValueError(f"walk-forward fold[{index}] {name} artifact hash mismatch")
        manifest = artifacts["raw_input_manifest"]
        if raw_input_hashes is not None and manifest.get("raw_input_hashes") != dict(raw_input_hashes):
            raise ValueError(f"walk-forward fold[{index}] raw input manifest hash mismatch")
        trace = artifacts["decision_trace"]
        trace_identity = trace.get("strategy_identity")
        if not isinstance(trace_identity, Mapping) or trace_identity.get("identity_hash") != bindings["strategy_identity_hash"]:
            raise ValueError(f"walk-forward fold[{index}] decision trace identity mismatch")
        start = _timestamp(scheduled["test_start"], "scheduled test_start")
        end = _timestamp(scheduled["test_end_exclusive"], "scheduled test_end")
        trace_rows = trace.get("rows")
        signal_rows = artifacts["signal_rows"].get("rows")
        if not isinstance(trace_rows, list) or len(trace_rows) != artifacts["shared_engine_execution"].get("decision_count"):
            raise ValueError(f"walk-forward fold[{index}] decision trace row count mismatch")
        for row in trace_rows:
            stamp = _timestamp(row.get("record", {}).get("bar_open"), "trace bar_open")
            if not start <= stamp < end:
                raise ValueError(f"walk-forward fold[{index}] decision trace leaks outside its test window")
        if not isinstance(signal_rows, list) or len(signal_rows) != len(trace_rows):
            raise ValueError(f"walk-forward fold[{index}] signal rows do not cover the exact test clock")
        for row in signal_rows:
            stamp = _timestamp(row.get("bar_open"), "signal bar_open")
            if row.get("symbol") != scheduled["symbol"] or not start <= stamp < end:
                raise ValueError(f"walk-forward fold[{index}] signal row leaks outside its test window")
        execution = artifacts["shared_engine_execution"]
        if execution.get("engine_input_hash") != trace.get("engine_input_hash") or execution.get("decision_trace_hash") != trace.get("trace_hash"):
            raise ValueError(f"walk-forward fold[{index}] engine and decision trace hashes differ")
        ledger_rows = artifacts["trade_ledger"].get("rows")
        if not isinstance(ledger_rows, list) or len(ledger_rows) != execution.get("trade_count"):
            raise ValueError(f"walk-forward fold[{index}] ledger row count mismatch")
        for row in ledger_rows:
            stamp = _timestamp(row.get("signal_time"), "ledger signal_time")
            if not start <= stamp < end:
                raise ValueError(f"walk-forward fold[{index}] ledger signal leaks outside its test window")
    if not isinstance(replay.get("replay_sha256"), str):
        raise ValueError("registered walk-forward replay hash is missing")
    unhashed_replay = {key: value for key, value in replay.items() if key != "replay_sha256"}
    if replay["replay_sha256"] != _digest(unhashed_replay):
        raise ValueError("registered walk-forward replay hash mismatch")


__all__ = [
    "replay_registered_walk_forward_folds",
    "validate_registered_walk_forward_replay",
]
