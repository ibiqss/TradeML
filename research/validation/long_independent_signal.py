"""Bind the frozen LONG oracle to a selected registered raw trial.

This is a gate implementation behind research_governance, not a new report
store or admission path. Unknown historical publication clocks still block it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
import sys
import types
import uuid

from analysis.strategy_factory import research_governance as gov

ORACLE_PATH = "research/validation/long_reference.py"
ORACLE_NAME = "research.validation.long_reference.generate_reference_long_signal_masks"
RAW_PATH = "analysis/strategy_factory/registered_short_raw_reference.py"


@dataclass(frozen=True)
class LongIndependentReplay:
    plan: dict
    selected: dict
    trace_masks: dict
    masks: dict
    clock: object
    setup_count: int
    generated_rows: tuple
    ledger_ref: dict


def _pinned_module(root, plan, inputs, source_path):
    refs = [ref for ref in plan["inputs"] if ref.get("role") == "code" and ref.get("path") == source_path]
    if len(refs) != 1:
        raise ValueError(f"independent LONG source must be uniquely pinned: {source_path}")
    captured = inputs.require(refs[0]).verified_bytes
    trusted = (Path(__file__).resolve().parents[2] / source_path).read_bytes()
    if captured != trusted or hashlib.sha256(captured).hexdigest() != refs[0]["sha256"]:
        raise ValueError(f"independent LONG trusted source drifted: {source_path}")
    # Compile the captured bytes, not cached imports or a report-supplied path.
    # Dataclasses require the temporary module to exist while it is compiled.
    name = "_tradebotu_long_oracle_" + uuid.uuid4().hex
    module = types.ModuleType(name)
    module.__file__ = str(root / source_path)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(captured, module.__file__, "exec"), module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module, refs[0]


def recompute_selected_long_masks(root, context, implementation_source_ref, implementation_name):
    import pandas as pd
    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
    from analysis.strategy_factory.registered_long_execution import _verify_executable_source_bindings, _execution_contract
    from analysis.strategy_factory.decision_trace import deserialize_decision_trace
    from analysis.strategy_factory.registered_long_input_adapter import _find_ref, _json_payload
    from research.validation.raw_reference import rebuild_registered_reference_frames

    root = Path(root).resolve(strict=True)
    plan, selected = context.get("plan"), context.get("v2_selected_context")
    if not isinstance(plan, dict) or not isinstance(selected, dict) or not gov._is_registered_long_execution_plan(plan):
        raise ValueError("independent LONG requires a selected registered raw LONG trial")
    if implementation_name != ORACLE_NAME or implementation_source_ref.get("path") != ORACLE_PATH:
        raise ValueError("independent LONG implementation identity mismatch")
    inputs = verify_registered_inputs(root, plan["inputs"])
    _verify_executable_source_bindings(plan, inputs)
    oracle, source_ref = _pinned_module(root, plan, inputs, ORACLE_PATH)
    if source_ref.get("sha256") != implementation_source_ref.get("sha256"):
        raise ValueError("independent LONG implementation source hash mismatch")
    raw_oracle, _ = _pinned_module(root, plan, inputs, RAW_PATH)
    result_ref, result, receipt = selected.get("selected_result_ref"), selected.get("selected_result"), selected.get("selected_receipt")
    if not all(isinstance(value, dict) for value in (result_ref, result, receipt)):
        raise ValueError("independent LONG selected result/receipt is malformed")
    if result_ref.get("sha256") != selected.get("selected_result_sha256") or gov._read_verified_json(root, result_ref) != result:
        raise ValueError("independent LONG selected result provenance mismatch")
    gov.validate_registered_trial_result(root, result, receipt, plan)
    artifacts = result["execution_artifacts"]
    if selected.get("selected_execution_ref") != artifacts["execution"]:
        raise ValueError("independent LONG selected execution reference mismatch")
    execution = gov._read_verified_json(root, artifacts["execution"])
    trace = deserialize_decision_trace(gov._read_verified_json(root, artifacts["decision_trace"]),
        expected_strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        expected_engine_input_hash=execution["engine_input_hash"])
    market_scope, frames = rebuild_registered_reference_frames(plan, inputs, adapter="LONG", raw_module=raw_oracle)
    source = _json_payload(inputs, _find_ref(market_scope.refs, input_kind="long_signal_source", adapter="LONG"), "signal source")
    gates = _json_payload(inputs, _find_ref(market_scope.refs, input_kind="long_exit_gates", adapter="LONG"), "exit gates")
    masks = oracle.generate_reference_long_signal_masks(frames, source, gates)
    expected_clock = market_scope.expected_scope
    trace_masks = {symbol: {} for symbol in plan["scope"]["symbols"]}
    for row in trace.rows:
        symbol, stamp = row.record.symbol, row.record.bar_open
        if symbol not in trace_masks or stamp in trace_masks[symbol]:
            raise ValueError("independent LONG trace has unknown/duplicate bars")
        trace_masks[symbol][stamp] = row.setup
        opened = pd.Timestamp(stamp)
        unavailable = row.record.decision == "BLOCKED" and row.record.reason == "required_context_unavailable"
        if opened not in frames[symbol].index or unavailable == bool(frames[symbol].loc[opened, "context_available"]):
            raise ValueError("independent LONG trace context suppression differs from raw reference")
    full_true_count = 0
    for symbol, actual in trace_masks.items():
        expected = {stamp.isoformat(): bool(masks[symbol].loc[stamp]) for stamp in expected_clock}
        if actual != expected:
            raise ValueError(f"independent LONG full raw-mask parity failed for {symbol}")
        full_true_count += sum(expected.values())
    # Separate signals enter the same real lifecycle engine. No accepted trade
    # timestamps or selected-ledger PnL are used to construct these inputs.
    engine, _ = _pinned_module(root, plan, inputs, "analysis/strategy_factory/backtrader_reference_strategy.py")
    trial_spec = next(spec for spec in plan["trial_specs"] if spec["trial_id"] == receipt["trial_id"])
    _, config = _execution_contract(plan, trial_spec)
    engine_frames = {}
    for symbol, raw in frames.items():
        frame = raw.loc[expected_clock, ["open", "high", "low", "close", "volume"]].copy()
        frame["setup"] = masks[symbol].reindex(expected_clock).astype(float)
        frame["context_available"] = raw["context_available"].reindex(expected_clock).astype(bool)
        for destination, source_column in (("oi6", "oi_pct_6"), ("shock", "shock_ratio")):
            frame[destination] = raw[source_column].reindex(expected_clock).replace([float("inf"), -float("inf")], float("nan")).fillna(0.0)
        engine_frames[symbol] = frame
    # Backtrader resolves feed/strategy metaclasses through their owning
    # module even after compilation. Keep this unique namespace alive only
    # for the execution; do not leak temporary modules into later trials.
    sys.modules[engine.__name__] = engine
    try:
        replay = engine.run_engine(engine_frames, **config)
    finally:
        sys.modules.pop(engine.__name__, None)
    if replay.get("decisions") != execution.get("engine_decisions"):
        raise ValueError("independent LONG suppression/execution decisions differ from selected trial")
    if replay.get("trades") != execution.get("engine_trades"):
        raise ValueError("independent LONG raw execution trades differ from selected trial")
    for key in ("events", "orders", "unfinished"):
        if replay.get(key) != execution.get("engine_" + key):
            raise ValueError(f"independent LONG {key} lifecycle differs from selected trial")
    if replay.get("engine_input_hash") != execution.get("engine_input_hash"):
        raise ValueError("independent LONG reconstructed engine input hash differs from selected trial")
    rows = []
    for raw in replay["trades"]:
        row = dict(raw)
        row.update(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"])
        rows.append(row)
    return LongIndependentReplay(plan, selected, trace_masks, masks, expected_clock, full_true_count, tuple(rows), artifacts["ledger"])


def validate_selected_long_independent_signal(evidence, root, context, implementation_source_ref, implementation_name):
    replay = recompute_selected_long_masks(root, context, implementation_source_ref, implementation_name)
    plan, selected = replay.plan, replay.selected
    trace_masks, masks, clock, count = replay.trace_masks, replay.masks, replay.clock, replay.setup_count
    receipt = selected["selected_receipt"]
    binding = {
        "candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"], "registration_hash": selected["registration"]["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": selected["selected_trial_id"], "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": selected["selected_result_ref"]["sha256"],
    }
    if receipt.get("trial_id") != selected["selected_trial_id"] or receipt.get("receipt_hash") != selected["selected_receipt_hash"]:
        raise ValueError("independent LONG selected receipt provenance mismatch")
    if any(evidence.get(key) != value for key, value in binding.items()):
        raise ValueError("independent LONG evidence is not bound to the selected trial")
    comparison = gov._read_verified_json(Path(root), evidence["comparison_artifact"])
    if comparison.get("selected_ledger_artifact") != replay.ledger_ref:
        raise ValueError("independent LONG comparison is not bound to the selected trial ledger")
    _, source_rows = gov._read_tabular_artifact(Path(root), comparison["source_artifact"], "independent LONG selected ledger view")
    ledger = gov._read_verified_json(Path(root), replay.ledger_ref)
    bound_rows = [dict(row, candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"]) for row in ledger["rows"]]
    if gov._normalise_event_rows(source_rows, "independent LONG selected ledger view") != gov._normalise_event_rows(bound_rows, "independent LONG native ledger"):
        raise ValueError("independent LONG comparison source is not derived from the selected ledger")
    _, generated = gov._read_tabular_artifact(Path(root), comparison["generated_artifact"], "independent LONG generated rows")
    if gov._normalise_event_rows(generated, "independent LONG generated rows") != gov._normalise_event_rows(list(replay.generated_rows), "independent LONG raw replay"):
        raise ValueError("independent LONG generated events are not derived from raw replay")
    by_symbol = evidence.get("signal_mask_comparison", {}).get("by_symbol", {})
    if set(by_symbol) != set(trace_masks):
        raise ValueError("independent LONG mask evidence omits a registered symbol")
    evaluation = gov._evidence_time(plan["split"]["evaluation_start"], "independent LONG evaluation start")
    for symbol, detail in by_symbol.items():
        expected = [(stamp.to_pydatetime(), bool(masks[symbol].loc[stamp])) for stamp in clock if stamp.to_pydatetime() >= evaluation]
        for key in ("expected", "actual"):
            snapshot = detail.get(key)
            if not isinstance(snapshot, dict):
                raise ValueError("independent LONG mask snapshot missing")
            gov._validate_mask_snapshot(snapshot, f"independent LONG {symbol} {key}",
                expected_start=evaluation, expected_end=gov._evidence_time(plan["scope"]["end"], "independent LONG scope end"),
                bar_seconds=3600)
            measured = [(gov._evidence_time(item.get("time", item.get("timestamp")), "independent LONG snapshot time"), item.get("signal"))
                        for item in snapshot["decisions"]]
            if measured != expected:
                raise ValueError("independent LONG snapshot is not derived from registered raw decisions")
    if count <= 0:
        raise ValueError("independent LONG oracle emitted no registered setup decisions")
