from __future__ import annotations

import multiprocessing
from pathlib import Path

import pandas as pd
import pytest

from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
from analysis.strategy_factory.registered_short_execution import SHORT_REGISTERED_EXECUTION_VERSION
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS
from analysis.strategy_factory.trial_receipts import get_trial_execution_state
from tests.test_registered_trial_runner import _registered_long_plan
from tests.test_research_governance_v2 import _plan as _governance_plan
from test_registered_short_execution import _fixture as _short_execution_fixture
from test_registered_short_input_adapter import _fixture as _captured_short_fixture


SHORT_IDS = (IDS[1], IDS[2])
SHORT_HISTORY_BARS = 425 * 24


def _terminal_retry_without_execution(root, reference, trial_id, output):
    """Fresh-process retry guard: terminal receipts must bypass all execution."""
    from analysis.strategy_factory import registered_trial_runner as child_runner

    def forbidden(*args, **kwargs):
        raise AssertionError("terminal trial retry attempted to recapture inputs or execute")

    child_runner.verify_registered_inputs = forbidden
    child_runner._STATIC_ADAPTERS = {
        key: forbidden for key in child_runner._STATIC_ADAPTERS
    }
    result = child_runner.run_registered_trial(root, reference, trial_id)
    output.put(result)


def _fresh_process_retry(root, reference, trial_id):
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    process = context.Process(
        target=_terminal_retry_without_execution,
        args=(str(root), reference, trial_id, output),
    )
    try:
        process.start()
        result = output.get(timeout=60)
        process.join(timeout=10)
        assert not process.is_alive()
        assert process.exitcode == 0
        return result
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        output.close()


def _short_registered_plan(root: Path, candidate_id: str) -> dict:
    from analysis.strategy_factory.registered_short_input_adapter import (
        SHORT_CANDIDATE_VERSION,
    )

    raw_plan, raw_refs, index, _quantiles, _source_bytes = _captured_short_fixture(
        root,
        (candidate_id, SHORT_CANDIDATE_VERSION),
        history_bars=SHORT_HISTORY_BARS,
        scope_start_bar=0,
        scope_bars=SHORT_HISTORY_BARS,
        history_start="2024-01-01",
    )
    execution_plan, trial_spec, _receipt, execution_inputs, _prepared = (
        _short_execution_fixture(candidate_id=candidate_id)
    )
    code_entries = tuple(
        entry
        for entry in execution_inputs.verified_inputs
        if entry.reference.get("role") == "code"
    )
    code_refs = [entry.reference for entry in code_entries]
    for entry in code_entries:
        target = root / entry.reference["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(entry.verified_bytes)

    plan = _governance_plan(root)
    plan["experiment_id"] = f"candidate_raw_{candidate_id.lower()}"
    plan["candidate_id"] = candidate_id
    plan["candidate_version"] = SHORT_REGISTERED_EXECUTION_VERSION
    plan["candidate_family"] = candidate_id
    plan["seed"] = trial_spec["seed"]
    plan["scope"] = raw_plan["scope"]
    plan["input_time_policy"] = raw_plan["input_time_policy"]
    plan["split"] = {
        "train_end": index[365 * 24].isoformat(),
        "evaluation_start": index[395 * 24].isoformat(),
        "holdout_start": index[415 * 24].isoformat(),
        "purge_bars": 97,
        "embargo_bars": 3,
        "holdout_previously_seen": True,
    }
    plan["evaluated_periods"] = [{
        "period_id": "captured_fixture_scope",
        "start": raw_plan["scope"]["start"],
        "end": raw_plan["scope"]["end"],
        "previously_seen": True,
    }]
    plan["execution"]["max_label_horizon_bars"] = 96
    plan["execution"]["entry_latency_bars"] = 0
    plan["selection"]["max_trials"] = 1
    plan["trial_specs"] = [trial_spec]
    plan["inputs"] = [
        *(reference for reference in plan["inputs"] if reference["role"] != "code"),
        *raw_refs,
        *code_refs,
    ]
    plan["executable_source_artifacts"] = execution_plan[
        "executable_source_artifacts"
    ]
    identity = dict(execution_plan["strategy_identity"])
    from analysis.pipeline_contracts import strategy_definition_inputs
    identity["definition_inputs"] = strategy_definition_inputs(plan["inputs"])
    identity["blueprint_hash"] = gov.digest(
        gov._read_verified_json(root, plan["blueprint"])
    )
    identity["execution_profile_hash"] = plan["execution"]["profile_hash"]
    identity["parameter_hash"] = plan["selection"]["parameter_hash"]
    identity["identity_hash"] = gov.digest(
        {key: value for key, value in identity.items() if key != "identity_hash"}
    )
    plan["strategy_identity"] = identity

    # Registration verifies fixture bytes before the runner claims. The runner's
    # isolated adapter then re-reads only the registered references after claim.
    verify_registered_inputs(root, raw_refs)
    return plan


def _register_plan(root: Path, candidate_id: str) -> tuple[dict, dict]:
    if candidate_id == IDS[0]:
        plan = _registered_long_plan(root)
    else:
        plan = _short_registered_plan(root, candidate_id)
    path = gov.register(plan, root)
    registration = gov.registration(root, path)
    reference = {
        "path": path.relative_to(root).as_posix(),
        "sha256": gov.file_hash(path),
    }
    return reference, registration


@pytest.mark.parametrize(
    "candidate_id",
    (IDS[0], *SHORT_IDS),
    ids=("long-frozen-core-69k", "short-sideways-h96", "short-transition-h96"),
)
def test_registered_candidate_raw_trial_runs_from_claim_through_persisted_ledger(
    tmp_path, monkeypatch, candidate_id
):
    reference, registration = _register_plan(tmp_path, candidate_id)
    plan = registration["plan"]
    trial_id = plan["trial_specs"][0]["trial_id"]
    version = (
        LONG_REGISTERED_EXECUTION_VERSION
        if candidate_id == IDS[0]
        else SHORT_REGISTERED_EXECUTION_VERSION
    )
    assert (candidate_id, version) in runner._STATIC_ADAPTERS
    expected_adapter = (
        runner.execute_registered_long_trial_isolated
        if candidate_id == IDS[0]
        else runner.execute_registered_short_trial_isolated
    )
    assert runner._STATIC_ADAPTERS[(candidate_id, version)] is expected_adapter

    original_verify = runner.verify_registered_inputs
    code_capture_after_claim = []

    def verify_only_after_claim(root_arg, refs):
        refs = list(refs)
        assert refs and all(item.get("role") == "code" for item in refs)
        state = get_trial_execution_state(tmp_path, registration)
        assert len(state["claims"]) == 1, "pinned code was read before the durable claim"
        assert state["claims"][0]["trial_id"] == trial_id
        code_capture_after_claim.extend(item["path"] for item in refs)
        return original_verify(root_arg, refs)

    monkeypatch.setattr(runner, "verify_registered_inputs", verify_only_after_claim)
    result = runner.run_registered_trial(tmp_path, reference, trial_id)

    state = get_trial_execution_state(tmp_path, registration)
    result_payload = gov._read_verified_json(tmp_path, result["result_artifact"])
    assert result["status"] == "RESEARCH_MORE", result_payload.get("reason")
    assert result_payload["status"] == "RESEARCH_MORE"
    assert result_payload["status"] != "PASS"
    assert code_capture_after_claim
    assert result["outcome"]["status"] == "RESEARCH_MORE"
    assert len(state["claims"]) == len(state["outcomes"]) == 1
    assert state["claims"][0]["trial_id"] == trial_id
    assert state["outcomes"][0]["status"] == "RESEARCH_MORE"

    artifact_refs = result_payload["execution_artifacts"]
    assert {"execution", "decision_trace", "ledger"}.issubset(artifact_refs)
    execution = gov._read_verified_json(tmp_path, artifact_refs["execution"])
    trace = gov._read_verified_json(tmp_path, artifact_refs["decision_trace"])
    ledger = gov._read_verified_json(tmp_path, artifact_refs["ledger"])

    expected_bars = int(
        (pd.Timestamp(plan["scope"]["end"]) - pd.Timestamp(plan["scope"]["start"]))
        / pd.Timedelta(hours=1)
    )
    trace_rows = trace["rows"]
    assert len(trace_rows) == execution["decision_count"] == len(SYMBOLS) * expected_bars
    trace_keys = {
        (row["record"]["symbol"], row["record"]["bar_open"])
        for row in trace_rows
    }
    assert len(trace_keys) == len(trace_rows)
    assert {symbol for symbol, _stamp in trace_keys} == set(SYMBOLS)
    scope_clock = pd.date_range(
        plan["scope"]["start"],
        plan["scope"]["end"],
        freq="1h",
        inclusive="left",
    )
    assert trace_keys == {
        (symbol, stamp.isoformat())
        for symbol in SYMBOLS
        for stamp in scope_clock
    }
    assert execution["trade_count"] == len(ledger["rows"])
    assert execution["trade_count"] == len(execution["engine_trades"])
    assert ledger["rows"], "raw candidate fixture should produce ledgered executions"
    expected_side = "LONG" if candidate_id == IDS[0] else "SHORT"
    assert all(row["side"] == expected_side for row in ledger["rows"])
    assert trace["strategy_identity"]["candidate_id"] == candidate_id
    assert trace["strategy_identity"]["candidate_version"] == version
    assert trace["strategy_identity"]["identity_hash"] == plan["strategy_identity"]["identity_hash"]
    assert execution["point_in_time_status"] == "NOT_VALIDATED"
    assert execution["cost_model"]["funding_status"] == "NOT_MODELED"

    expected_input_pins = sorted(
        ({"path": item["path"], "sha256": item["sha256"]} for item in plan["inputs"]),
        key=lambda item: (item["path"], item["sha256"]),
    )
    assert execution["input_artifacts"] == expected_input_pins
    fixture_refs = [
        item for item in plan["inputs"]
        if item.get("input_kind") in {
            "ohlcv_1h", "flow_1h", "oi_metrics_5m", "funding", "short_signal_source",
            "long_signal_source", "long_exit_gates",
        }
    ]
    assert fixture_refs
    expected_pin_keys = {
        (item["path"], item["sha256"])
        for item in expected_input_pins
    }
    assert all((item["path"], item["sha256"]) in expected_pin_keys for item in fixture_refs)

    portfolio = gov._read_verified_json(
        tmp_path, artifact_refs["portfolio_diagnostic"]
    )
    assert portfolio["status"] in {"NOT_VALIDATED", "NON_COMPARABLE"}
    assert portfolio["replay_status"] == "NOT_VALIDATED"

    if candidate_id != IDS[0]:
        assert execution["sizing_diagnostics"]["status"] == "DIAGNOSTIC_ONLY"
        assert execution["risk_diagnostics"]["status"] == "DIAGNOSTIC_ONLY"
        assert execution["risk_diagnostics"]["portfolio_risk"] == "NOT_MODELED"
        assert "scientific acceptance remain unresolved" in result_payload["reason"]

    replay = _fresh_process_retry(tmp_path, reference, trial_id)
    assert replay["already_terminal"] is True
    assert replay["status"] == "RESEARCH_MORE"
    assert replay["receipt"] == result["receipt"]
    assert replay["outcome"] == result["outcome"]
    assert replay["result_artifact"] == result["result_artifact"]
    assert gov.file_hash(tmp_path / replay["result_artifact"]["path"]) == replay["result_artifact"]["sha256"]
    final_state = get_trial_execution_state(tmp_path, registration)
    assert final_state["claims"] == state["claims"]
    assert final_state["outcomes"] == state["outcomes"]


@pytest.mark.parametrize(
    "candidate_id",
    (IDS[0], *SHORT_IDS),
    ids=("long-frozen-core-69k", "short-sideways-h96", "short-transition-h96"),
)
def test_registered_raw_byte_drift_after_claim_fails_without_execution_artifacts(
    tmp_path, candidate_id
):
    reference, registration = _register_plan(tmp_path, candidate_id)
    plan = registration["plan"]
    trial_id = plan["trial_specs"][0]["trial_id"]
    raw_ref = next(
        item for item in plan["inputs"]
        if item.get("role") == "data" and item.get("input_kind") in {
            "ohlcv_1h", "flow_1h", "long_signal_source",
        }
    )
    raw_path = tmp_path / raw_ref["path"]
    raw_bytes = raw_path.read_bytes()
    raw_path.write_bytes(raw_bytes + b"\n")

    result = runner.run_registered_trial(tmp_path, reference, trial_id)

    state = get_trial_execution_state(tmp_path, registration)
    assert result["already_terminal"] is False
    assert result["status"] == "ERROR"
    assert state["claims"] == [result["receipt"]]
    assert len(state["outcomes"]) == 1
    assert state["outcomes"][0]["status"] == "ERROR"
    payload = gov._read_verified_json(tmp_path, result["result_artifact"])
    assert payload["status"] == "ERROR"
    assert payload.get("execution_artifacts") in (None, {})
    result_directory = (tmp_path / result["result_artifact"]["path"]).parent
    assert not (result_directory / "execution.json").exists()
    assert not (result_directory / "ledger.json").exists()
