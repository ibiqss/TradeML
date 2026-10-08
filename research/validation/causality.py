"""Selected native raw-prefix causality proof, behind the governance boundary.

Every registered bar is replayed with future tables withheld. This is a
correctness replay of the production implementation, NOT independent signal
verification. No caller-supplied implementation or prefix counter is trusted.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from analysis.strategy_factory import research_governance as gov
from research.execution.registered_inputs import RegisteredTrialInputs, ContextTableResult

SCHEMA = "registered_raw_prefix_causality_v1"


@dataclass(frozen=True)
class _PrefixInputs(RegisteredTrialInputs):
    """A read-only parsed view; the original captured bytes/identity are intact."""
    cutoff: pd.Timestamp

    def load_ohlcv(self, ref, **kwargs):
        frame = super().load_ohlcv(ref, **kwargs)
        index = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"] if "timestamp" in frame else frame.index, utc=True))
        keep = index < self.cutoff
        result = frame.loc[keep].copy()
        for key in ("observed_available_at", "registered_decision_at"):
            if key in frame.attrs:
                values = frame.attrs[key]
                result.attrs[key] = tuple(value for value, retained in zip(values, keep) if retained)
        return result

    def load_context_table(self, ref, **kwargs):
        loaded = super().load_context_table(ref, **kwargs)
        clock = pd.DatetimeIndex(loaded.frame[kwargs["timestamp_column"]])
        keep = clock < self.cutoff
        # Funding events stamped exactly at the decision close may be observed
        # by that close; all later events are withheld. The adapter itself
        # selects only the current/past source buckets.
        if ref.get("input_kind") == "funding":
            keep = clock <= self.cutoff
        def selected(values):
            return values.loc[keep].reset_index(drop=True) if values is not None else None
        return ContextTableResult(loaded.frame.loc[keep].reset_index(drop=True),
            loaded.point_in_time_status, loaded.point_in_time_eligible,
            selected(loaded.available_at), selected(loaded.decision_at))


def _worker(plan):
    """Fresh-process trusted adapter + real engine, exhaustive prefix execution."""
    from research.execution.registered_inputs import verify_registered_inputs
    from analysis.strategy_factory.backtrader_reference_strategy import run_engine
    short = gov._is_registered_short_execution_plan(plan)
    if short:
        from research.execution.short_inputs import prepare_registered_short_inputs as prepare
        from research.execution.short_inputs import prepare_registered_short_prefix_inputs as prepare_prefix
        from analysis.strategy_factory.registered_short_execution import _execution_contract
    else:
        from research.execution.long_inputs import prepare_registered_long_inputs as prepare
        prepare_prefix = prepare
        from analysis.strategy_factory.registered_long_execution import _execution_contract
    inputs = verify_registered_inputs(Path(plan.pop("_project_root")), plan["inputs"])
    spec = plan.pop("_selected_trial_spec")
    _, engine_config = _execution_contract(plan, spec)
    full = prepare(plan, inputs)
    expected_clock = next(iter(full.engine_frames.values())).index
    end = pd.Timestamp(plan["scope"]["end"])
    full_engine = run_engine(full.engine_frames, **engine_config)
    full_decisions = full_engine["decisions"]
    fingerprints = []
    for length in range(1, len(expected_clock) + 1):
        cutoff = expected_clock[length - 1] + pd.Timedelta(hours=1)
        local = copy.deepcopy(plan)
        local["scope"]["end"] = cutoff.isoformat()
        prefix = prepare_prefix(local, _PrefixInputs(inputs._entries, cutoff))
        for symbol, frame in prefix.engine_frames.items():
            expected = full.engine_frames[symbol].iloc[:length]
            if not frame.equals(expected):
                raise ValueError(f"causality raw prefix changes prepared decisions/features: {symbol} {cutoff}")
        actual = run_engine(prefix.engine_frames, **engine_config)
        expected = [row for row in full_decisions if pd.Timestamp(row["bar_open"]) < cutoff]
        if actual["decisions"] != expected:
            raise ValueError(f"causality raw prefix changes suppression/lifecycle decisions: {cutoff}")
        fingerprints.append({"prefix_bars": length, "decision_count": len(expected),
                             "decision_sha256": gov.digest(actual["decisions"])})
    return {"schema_version": SCHEMA, "scope": plan["scope"],
            "source_inputs": plan["inputs"], "full_decisions": full_decisions,
            "prefixes": fingerprints, "closed_trades": full_engine["trades"],
            "context_point_in_time": full.context_point_in_time,
            "observed_available_at": {s: [v.isoformat() for v in values] for s, values in full.observed_available_at.items()},
            "end": end.isoformat()}


def recompute_selected_causality(root, context):
    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
    from research.execution.decision_trace import deserialize_decision_trace
    root = Path(root).resolve(strict=True)
    plan, selected = context.get("plan"), context.get("v2_selected_context")
    if not isinstance(plan, dict) or not isinstance(selected, dict) or not (
            gov._is_registered_long_execution_plan(plan) or gov._is_registered_short_execution_plan(plan)):
        raise ValueError("CAPABILITY_REQUIRED: causality requires selected v2 native raw-prefix execution")
    if gov._is_registered_short_execution_plan(plan) and plan.get("execution", {}).get(
            "rolling_final_inference_policy", "require_complete") != "score_observed_prefix":
        raise ValueError("CAPABILITY_REQUIRED: SHORT causal prefix replay requires preregistered score_observed_prefix")
    result, receipt, result_ref = selected.get("selected_result"), selected.get("selected_receipt"), selected.get("selected_result_ref")
    if not all(isinstance(value, dict) for value in (result, receipt, result_ref)):
        raise ValueError("causality selected result/receipt is malformed")
    if gov._read_verified_json(root, result_ref) != result or result_ref["sha256"] != selected.get("selected_result_sha256"):
        raise ValueError("causality selected result provenance mismatch")
    gov.validate_registered_trial_result(root, result, receipt, plan)
    artifacts = result["execution_artifacts"]
    if context.get("registered_ledger_ref") != artifacts["ledger"]:
        raise ValueError("causality selected ledger binding mismatch")
    execution = gov._read_verified_json(root, artifacts["execution"])
    trace = deserialize_decision_trace(gov._read_verified_json(root, artifacts["decision_trace"]),
        expected_strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        expected_engine_input_hash=execution["engine_input_hash"])
    # Unknown clocks may be retained for diagnostics, never turned into PIT
    # proof by a boolean in an outcome receipt.
    if trace.availability_basis != "observed-receipt" or any(
            token in status for status in execution.get("context_point_in_time", {}).values()
            for token in ("UNKNOWN", "NOT_CHECKED")):
        raise ValueError("CAPABILITY_REQUIRED: causality requires observed source availability for the complete decision trace")
    trusted_root = Path(gov.__file__).resolve().parents[2]
    captured = verify_registered_inputs(root, plan["inputs"])
    for ref in plan["inputs"]:
        if ref.get("role") != "code":
            continue
        path = (trusted_root / ref["path"]).resolve()
        if not path.is_relative_to(trusted_root) or not path.is_file() or path.read_bytes() != captured.require(ref).verified_bytes:
            raise ValueError("CAPABILITY_REQUIRED: causality registered implementation differs from trusted source closure")
    spec = next(item for item in plan["trial_specs"] if item["trial_id"] == receipt["trial_id"])
    request = copy.deepcopy(plan)
    request.update(_project_root=str(root), _selected_trial_spec=spec)
    child = "import json,sys;sys.path.insert(0,sys.argv[1]);from research.validation.causality import _worker;print(json.dumps(_worker(json.load(sys.stdin)),allow_nan=False))"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    process = subprocess.run([sys.executable, "-I", "-c", child, str(trusted_root)],
        input=json.dumps(request), text=True, capture_output=True, cwd=trusted_root, env=env)
    if process.returncode:
        raise ValueError("causality trusted raw-prefix replay failed: " + process.stderr[-2000:])
    replay = json.loads(process.stdout)
    if replay["full_decisions"] != execution.get("engine_decisions") or replay["closed_trades"] != execution.get("engine_trades"):
        raise ValueError("causality replay differs from selected execution decisions/trades")
    binding = {"candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"], "registration_hash": selected["registration"]["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": receipt["trial_id"], "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_ref["sha256"], "decision_trace_artifact": artifacts["decision_trace"],
        "ledger_artifact": artifacts["ledger"]}
    # The trace validator already checks availability <= decision_at on every
    # bar, including blocked/no-signal bars. Outcome clocks come from the real
    # engine and are bounded separately; setups suppressed by positions are
    # not spuriously required to produce closed trades.
    for row in replay["closed_trades"]:
        if gov.instant(row["outcome_available_at"]) <= gov.instant(row["signal_time"]) + gov.timedelta(hours=1):
            raise ValueError("causality outcome availability must be strictly later than its signal")
    return {"artifact_kind": "registered_raw_prefix_causality", **binding, "replay": replay}


def validate_raw_causality(evidence, root, context):
    proof_ref = evidence.get("raw_prefix_replay_artifact")
    if not gov._declared_artifact(proof_ref):
        raise ValueError("CAPABILITY_REQUIRED: causality requires recomputable raw-prefix execution, not supplied masks")
    proof = gov._read_verified_json(root, proof_ref)
    expected = recompute_selected_causality(root, context)
    if proof != expected:
        raise ValueError("causality artifact differs from exhaustive trusted raw-prefix execution")
    for key in ("candidate_id", "candidate_version", "experiment_id", "registration_hash",
                "strategy_identity_hash", "selected_trial_id", "selected_receipt_hash", "selected_result_sha256"):
        if evidence.get(key) != expected[key]:
            raise ValueError("causality evidence differs from selected raw execution identity")
    count = sum(row["decision_count"] for row in expected["replay"]["prefixes"])
    if evidence.get("real_prefix_decisions_checked") != count:
        raise ValueError("causality checked count differs from exhaustive raw-prefix execution")


def publish_causality_successor(root, source_report_ref):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import _publish_text
    from research.validation.report_successor import attach_gate_update
    root = Path(root).resolve(strict=True)
    source = gov._read_verified_json(root, source_report_ref)
    validated = gov.validate_report(source, root)
    registration = runner._canonical_registration(root, source["registration"])
    winner = next((row for row in source["trials"] if row["trial_id"] == validated["selected_trial_id"]), None)
    if winner is None:
        raise ValueError("causality successor requires a validated train-only winner")
    result = gov._read_verified_json(root, winner["artifact"])
    selected = {"registration": registration, "selected_trial_id": winner["trial_id"],
        "selected_receipt": winner["receipt"], "selected_receipt_hash": winner["receipt"]["receipt_hash"],
        "selected_result": result, "selected_result_ref": winner["artifact"], "selected_result_sha256": winner["artifact"]["sha256"]}
    context = {"plan": registration["plan"], "v2_selected_context": selected,
               "registered_ledger_ref": source["artifacts"]["ledger"]}
    base = Path("analysis/research_protocol/reports_v2") / source["experiment_id"] / source["trial_execution_seal_hash"] / "causality_gate_v1" / source_report_ref["sha256"]
    evidence = {"check_id": "causality", "method": gov.CHECKS["causality"],
        **{key: source[key] for key in ("candidate_id", "candidate_version", "experiment_id")},
        "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": registration["plan"]["strategy_identity"]["identity_hash"],
        "selected_trial_id": winner["trial_id"], "selected_receipt_hash": winner["receipt"]["receipt_hash"],
        "selected_result_sha256": winner["artifact"]["sha256"]}
    try:
        proof = recompute_selected_causality(root, context)
    except ValueError as exc:
        if "CAPABILITY_REQUIRED:" not in str(exc):
            raise
        evidence.update(status="NOT_VALIDATED", reason=str(exc))
    else:
        ref = runner._publish_json_artifact(root, (base / "raw_prefix_replay.json").as_posix(), proof)
        evidence.update(status="PASS", raw_prefix_replay_artifact=ref,
            real_prefix_decisions_checked=sum(row["decision_count"] for row in proof["replay"]["prefixes"]))
    evidence_ref = runner._publish_json_artifact(root, (base / "causality_evidence.json").as_posix(), evidence)
    human_ref = _publish_text(root, (base / "research_report.md").as_posix(),
        f"# Raw-prefix causality\n\nStatus: {evidence['status']}.\n\nParent: {source_report_ref['path']}\n\n"
        f"Evidence: {evidence_ref['path']}\n\nNo other gate or observation/live permission was changed.\n")
    check = {"status": evidence["status"], "evidence": evidence_ref}
    if evidence["status"] != "PASS":
        check["reason"] = evidence["reason"]
    successor = attach_gate_update(source, source_report_ref, "causality", check, human_ref)
    validation = gov.validate_report(successor, root)
    ref = runner._publish_json_artifact(root, (base / "research_report.json").as_posix(), successor)
    validation_ref = runner._publish_json_artifact(root, (base / "report_validation.json").as_posix(), validation)
    return {"report_artifact": ref, "human_report_artifact": human_ref, "validation_artifact": validation_ref,
            "validation": validation, "causality_status": evidence["status"]}
