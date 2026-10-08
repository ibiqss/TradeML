from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from analysis.pipeline_contracts import DecisionRecord, StrategyIdentity
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.decision_trace import BoundDecisionTrace, DecisionTraceRow
from analysis.strategy_factory.research_orchestrator import _registered_decision_trace_gate


_CANDIDATE = "SHORT_CAUSAL_RANKER_SIDEWAYS_H96"
_VERSION = "short_h96_rolling_raw_v1"


def _identity() -> StrategyIdentity:
    return StrategyIdentity(
        candidate_id=_CANDIDATE,
        candidate_version=_VERSION,
        blueprint_hash="1" * 64,
        execution_profile_hash="2" * 64,
        parameter_hash="3" * 64,
        executable_sources={
            role: f"{index:x}" * 64
            for index, role in enumerate(
                ("signal", "entry", "suppression", "exit", "sizing", "risk"),
                start=4,
            )
        },
    )


def _fixture(tmp_path: Path, *, bars: int = 1):
    identity = _identity()
    start = "2025-01-01T00:00:00+00:00"
    end = f"2025-01-01T{bars:02d}:00:00+00:00"
    plan = {
        "experiment_id": "registered_trace_gate_fixture",
        "candidate_id": _CANDIDATE,
        "candidate_version": _VERSION,
        "strategy_identity": identity.to_dict(),
        "scope": {"symbols": ["BTC"], "start": start, "end": end, "timeframe": "1h"},
        "inputs": [],
        "trial_specs": [{"trial_id": "trial-1"}],
    }
    receipt = {
        "trial_id": "trial-1",
        "receipt_hash": "a" * 64,
        "parameter_hash": "6" * 64,
    }
    refs = {
        "result": {"path": "result.json", "sha256": "b" * 64},
        "execution": {"path": "execution.json", "sha256": "c" * 64},
        "decision_trace": {"path": "trace.json", "sha256": "d" * 64},
        "ledger": {"path": "ledger.json", "sha256": "e" * 64},
        "portfolio_diagnostic": {
            "path": (
                "analysis/research_protocol/trial_results_v2/"
                "registered_trace_gate_fixture/" + receipt["receipt_hash"]
                + "/portfolio_diagnostic.json"
            ),
            "sha256": "f" * 64,
        },
    }
    result = {
        "artifact_kind": "trial_result",
        "status": "RESEARCH_MORE",
        "execution_artifacts": {
            "execution": refs["execution"],
            "decision_trace": refs["decision_trace"],
            "ledger": refs["ledger"],
            "portfolio_diagnostic": refs["portfolio_diagnostic"],
        },
    }
    record = DecisionRecord(
        candidate_id=_CANDIDATE,
        symbol="BTC",
        timeframe="1h",
        decision="NO_SIGNAL",
        reason="setup_false",
        bar_open=start,
        bar_close="2025-01-01T01:00:00+00:00",
        decision_at="2025-01-01T01:00:00+00:00",
        strategy_identity_hash=identity.identity_hash,
    )
    trace = BoundDecisionTrace(
        strategy_identity=identity,
        rows=(DecisionTraceRow(record=record, setup=False),),
        engine_input_hash="f" * 64,
    ).to_dict()
    execution = {
        "artifact_kind": "registered_short_execution",
        "experiment_id": plan["experiment_id"],
        "candidate_id": _CANDIDATE,
        "candidate_version": _VERSION,
        "strategy_identity_hash": identity.identity_hash,
        "trial_id": "trial-1",
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "input_artifacts": [],
        "engine_input_hash": "f" * 64,
        "engine_decisions": [],
        "engine_trades": [],
        "engine_events": [],
        "engine_orders": [],
        "engine_unfinished": [],
        "trade_count": 0,
        "decision_trace_hash": trace["trace_hash"],
        "decision_count": 1,
        "decision_trace_artifact": refs["decision_trace"],
        "ledger_artifact": refs["ledger"],
    }
    execution["execution_hash"] = gov.digest(execution)
    ledger = {
        "candidate_id": _CANDIDATE,
        "candidate_version": _VERSION,
        "experiment_id": plan["experiment_id"],
        "trial_id": "trial-1",
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "strategy_identity_hash": identity.identity_hash,
        "rows": [],
    }
    ledger["ledger_hash"] = gov.digest(ledger)
    execution["ledger_artifact"] = refs["ledger"]
    execution["execution_hash"] = gov.digest(execution)
    report = {
        "schema_version": "research_report_v2",
        "trials": [{
            "trial_id": "trial-1",
            "status": "RESEARCH_MORE",
            "receipt": receipt,
            "artifact": refs["result"],
        }],
    }
    by_path = {
        "result.json": result,
        "execution.json": execution,
        "trace.json": trace,
        "ledger.json": ledger,
        "_receipt": receipt,
    }
    _refresh_portfolio_diagnostic(plan, result, receipt, by_path)
    return plan, report, {"plan": plan}, by_path


def _refresh_portfolio_diagnostic(plan, result, receipt, by_path):
    from analysis.strategy_factory.registered_portfolio_execution import (
        _artifact_content_hash,
        build_registered_portfolio_execution_evidence,
    )

    artifacts = result["execution_artifacts"]
    execution = by_path[artifacts["execution"]["path"]]
    ledger = by_path[artifacts["ledger"]["path"]]
    artifacts["ledger"]["sha256"] = _artifact_content_hash(ledger)
    execution["ledger_artifact"] = artifacts["ledger"]
    execution["input_artifacts"] = sorted(
        ({"path": item["path"], "sha256": item["sha256"]} for item in plan["inputs"]),
        key=lambda item: (item["path"], item["sha256"]),
    )
    execution.pop("execution_hash", None)
    execution["execution_hash"] = gov.digest(execution)
    artifacts["execution"]["sha256"] = _artifact_content_hash(execution)
    diagnostic = build_registered_portfolio_execution_evidence(
        plan,
        receipt,
        execution,
        ledger,
        execution_artifact_ref=artifacts["execution"],
        ledger_artifact_ref=artifacts["ledger"],
    )
    by_path[artifacts["portfolio_diagnostic"]["path"]] = diagnostic


def _install_reader(monkeypatch, by_path):
    monkeypatch._registered_trace_fixture_by_path = by_path
    monkeypatch.setattr(gov, "_trial_specs_by_id", lambda _plan: {"trial-1": {}})
    monkeypatch.setattr(
        gov,
        "_read_verified_json",
        lambda _root, reference: by_path[reference["path"]],
    )
    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *_args: None)


def test_registered_trace_without_raw_input_snapshots_remains_unvalidated(tmp_path, monkeypatch):
    plan, report, registered, by_path = _fixture(tmp_path)
    _install_reader(monkeypatch, by_path)

    gate = _registered_decision_trace_gate(tmp_path, report, registered)

    assert gate["status"] == "NOT_VALIDATED"
    assert "raw input snapshots are unavailable" in gate["reason"]
    assert gate["strategy_identity_hash"] == plan["strategy_identity"]["identity_hash"]


def _install_raw_replay(
    monkeypatch,
    plan,
    replay_trace,
    engine_hash="f" * 64,
    *,
    replay_engine_result=None,
    replay_ledger_rows=(),
):
    plan["inputs"] = [{"path": "registered_raw.csv", "sha256": "9" * 64, "role": "data"}]
    by_path = monkeypatch._registered_trace_fixture_by_path
    _refresh_portfolio_diagnostic(
        plan, by_path["result.json"], by_path["_receipt"], by_path
    )
    from types import SimpleNamespace
    from analysis.strategy_factory import research_orchestrator as orchestrator

    engine_result = replay_engine_result or {
        "engine_input_hash": engine_hash,
        "decisions": [],
        "trades": [],
        "events": [],
        "orders": [],
        "unfinished": [],
    }
    monkeypatch.setattr(
        orchestrator,
        "_replay_registered_trial_for_decision_trace",
        lambda *_args: SimpleNamespace(
            decision_trace=SimpleNamespace(to_dict=lambda: replay_trace),
            engine_result=engine_result,
            ledger_rows=replay_ledger_rows,
        ),
    )


def test_registered_raw_replay_is_required_for_trace_pass(tmp_path, monkeypatch):
    plan, report, registered, by_path = _fixture(tmp_path)
    _install_reader(monkeypatch, by_path)
    expected_trace = by_path["trace.json"]
    _install_raw_replay(monkeypatch, plan, expected_trace)

    gate = _registered_decision_trace_gate(tmp_path, report, registered)

    assert gate["status"] == "PASS"
    assert gate["method"] == "registered_complete_raw_data_execution_ledger_replay_v3"
    assert gate["trials"][0]["raw_input_replay"] == "PASS"
    assert gate["trials"][0]["execution_and_ledger_replay"] == "PASS"
    assert gate["trials"][0]["trade_count"] == 0


def test_raw_input_replay_must_reproduce_persisted_trades_and_ledger(tmp_path, monkeypatch):
    plan, report, registered, by_path = _fixture(tmp_path)
    _install_reader(monkeypatch, by_path)
    replayed_trade = {"symbol": "BTC", "trade_id": "replayed-only"}
    _install_raw_replay(
        monkeypatch,
        plan,
        by_path["trace.json"],
        replay_engine_result={
            "engine_input_hash": "f" * 64,
            "decisions": [],
            "trades": [replayed_trade],
            "events": [],
            "orders": [],
            "unfinished": [],
        },
        replay_ledger_rows=(replayed_trade,),
    )

    with pytest.raises(ValueError, match="persisted engine_trades disagree"):
        _registered_decision_trace_gate(tmp_path, report, registered)


def test_raw_input_replay_requires_separate_ledger_row_parity(tmp_path, monkeypatch):
    plan, report, registered, by_path = _fixture(tmp_path)
    _install_reader(monkeypatch, by_path)
    replayed_trade = {"symbol": "BTC", "trade_id": "replayed-only"}
    _install_raw_replay(
        monkeypatch,
        plan,
        by_path["trace.json"],
        replay_ledger_rows=(replayed_trade,),
    )

    with pytest.raises(ValueError, match="persisted ledger rows disagree"):
        _registered_decision_trace_gate(tmp_path, report, registered)


def test_resealed_trace_different_from_raw_replay_is_rejected(tmp_path, monkeypatch):
    plan, report, registered, by_path = _fixture(tmp_path)
    _install_reader(monkeypatch, by_path)
    expected_trace = by_path["trace.json"]
    _install_raw_replay(monkeypatch, plan, expected_trace)

    forged = BoundDecisionTrace(
        strategy_identity=StrategyIdentity.from_dict(plan["strategy_identity"]),
        rows=(DecisionTraceRow(record=DecisionRecord(
            candidate_id=_CANDIDATE,
            symbol="BTC",
            timeframe="1h",
            decision="NO_SIGNAL",
            reason="setup_false",
            bar_open="2025-01-01T00:00:00+00:00",
            bar_close="2025-01-01T01:00:00+00:00",
            decision_at="2025-01-01T01:00:00+00:00",
            strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        ), setup=False),),
        engine_input_hash="e" * 64,
    ).to_dict()
    by_path["trace.json"] = forged
    execution = by_path["execution.json"]
    execution["engine_input_hash"] = "e" * 64
    execution["decision_trace_hash"] = forged["trace_hash"]
    execution["execution_hash"] = gov.digest(
        {key: value for key, value in execution.items() if key != "execution_hash"}
    )
    _refresh_portfolio_diagnostic(
        plan, by_path["result.json"], by_path["_receipt"], by_path
    )

    with pytest.raises(ValueError, match="disagrees with raw-input replay"):
        _registered_decision_trace_gate(tmp_path, report, registered)


def test_short_raw_replay_dispatch_uses_registered_inputs_and_preparer(tmp_path, monkeypatch):
    from analysis.strategy_factory import research_orchestrator as orchestrator
    from analysis.strategy_factory import research_governance as governance
    from analysis.strategy_factory import registered_short_execution as short_execution
    from analysis.strategy_factory import registered_short_input_adapter as short_inputs
    from analysis.strategy_factory import registered_trial_inputs as trial_inputs

    plan = {"candidate_id": _CANDIDATE, "candidate_version": _VERSION,
            "inputs": [{"path": "captured.csv", "sha256": "a" * 64, "role": "data"}]}
    trial_spec = {"trial_id": "trial-1"}
    receipt = {"trial_id": "trial-1"}
    verified = object()
    prepared = object()
    expected = object()
    calls = []
    monkeypatch.setattr(governance, "_is_registered_long_execution_plan", lambda _plan: False)
    monkeypatch.setattr(governance, "_is_registered_short_execution_plan", lambda _plan: True)
    monkeypatch.setattr(trial_inputs, "verify_registered_inputs", lambda root, refs: verified)
    monkeypatch.setattr(short_execution, "_verify_executable_source_bindings",
                        lambda p, inputs: calls.append(("verify", p, inputs)))
    monkeypatch.setattr(short_inputs, "prepare_registered_short_inputs",
                        lambda p, inputs: prepared)
    monkeypatch.setattr(short_execution, "execute_registered_short_trial",
                        lambda p, spec, r, inputs, frames: expected if (p, spec, r, inputs, frames) ==
                        (plan, trial_spec, receipt, verified, prepared) else None)

    result = orchestrator._replay_registered_trial_for_decision_trace(
        tmp_path, plan, trial_spec, receipt
    )

    assert result is expected
    assert calls == [("verify", plan, verified)]


def test_short_raw_replay_runs_captured_market_adapter_and_engine(tmp_path, monkeypatch):
    import hashlib

    from analysis.pipeline_contracts import STRATEGY_IDENTITY_SCHEMA_VERSION, canonical_hash
    from analysis.strategy_factory import research_orchestrator as orchestrator
    from analysis.strategy_factory.registered_short_execution import (
        SHORT_EXECUTION_CONTRACT,
        SHORT_REGISTERED_EXECUTION_VERSION,
        _IDENTITY_SOURCE_PATHS,
        _REQUIRED_RUNTIME_SOURCE_PATHS,
    )
    from analysis.strategy_factory.registered_short_signal_generator import (
        HORIZON_BARS,
        LABEL_AVAILABILITY_BARS,
        MIN_CALIBRATION_ROWS,
        MIN_TRAIN_ROWS,
        MODEL_PARAMETERS,
    )
    from analysis.strategy_factory.three_reference_strategy_backtrader import SYMBOLS
    from tests.test_registered_short_input_adapter import (
        _CANDIDATES,
        _fixture as short_input_fixture,
        _stub_classifier,
    )

    train_lookback_bars = 365 * 24
    calibration_bars = 30 * 24
    inference_bars = 30 * 24
    history_bars = train_lookback_bars + calibration_bars + inference_bars
    scope_start_bar = train_lookback_bars + calibration_bars
    plan, refs, _, _, _ = short_input_fixture(
        tmp_path,
        _CANDIDATES[0],
        history_bars=history_bars,
        scope_start_bar=scope_start_bar,
        scope_bars=inference_bars,
        history_start="2024-01-01",
    )
    candidate_id, candidate_version = _CANDIDATES[0]
    plan["schema_version"] = "research_plan_v2"
    plan["candidate_id"] = candidate_id
    plan["candidate_version"] = candidate_version
    plan["seed"] = 20260901
    plan["selection"] = {"max_trials": 1}
    trial_spec = {
        "trial_id": "short-replay-test",
        "parameters": {"execution_contract": dict(SHORT_EXECUTION_CONTRACT)},
        "seed": plan["seed"],
    }
    trial_spec["trial_config_hash"] = gov.digest({
        "parameters": trial_spec["parameters"], "seed": trial_spec["seed"],
    })
    plan["trial_specs"] = [trial_spec]

    repo = Path(__file__).resolve().parents[1]
    source_hashes = {}
    code_paths = sorted(set(_REQUIRED_RUNTIME_SOURCE_PATHS) | set(_IDENTITY_SOURCE_PATHS.values()))
    for relative in code_paths:
        raw = (repo / relative).read_bytes()
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        ref = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "role": "code"}
        refs.append(ref)
        for role, source_path in _IDENTITY_SOURCE_PATHS.items():
            if source_path == relative:
                source_hashes[role] = ref["sha256"]
    identity = {
        "schema_version": STRATEGY_IDENTITY_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "blueprint_hash": "1" * 64,
        "execution_profile_hash": "2" * 64,
        "parameter_hash": "3" * 64,
        "executable_sources": source_hashes,
        "definition_inputs": {"short_signal_source": next(ref["sha256"] for ref in refs if ref.get("input_kind") == "short_signal_source")},
    }
    identity["identity_hash"] = canonical_hash(identity)
    plan["strategy_identity"] = identity
    plan["executable_source_artifacts"] = {
        role: {"path": relative, "sha256": source_hashes[role]}
        for role, relative in _IDENTITY_SOURCE_PATHS.items()
    }
    receipt = {
        "trial_id": trial_spec["trial_id"],
        "parameter_hash": trial_spec["trial_config_hash"],
        "strategy_identity_hash": identity["identity_hash"],
    }

    regime = plan["scope"]["regimes"][0]
    _stub_classifier(monkeypatch, regime)

    replayed = orchestrator._replay_registered_trial_for_decision_trace(
        tmp_path, plan, trial_spec, receipt
    )

    expected_scope = pd.date_range(
        plan["scope"]["start"], plan["scope"]["end"], freq="1h", inclusive="left"
    )
    expected_keys = {
        (symbol, stamp.isoformat())
        for symbol in SYMBOLS
        for stamp in expected_scope
    }
    trace_rows = replayed.decision_trace.rows
    actual_keys = {
        (row.record.symbol, row.record.bar_open)
        for row in trace_rows
    }
    assert replayed.decision_trace.strategy_identity.identity_hash == identity["identity_hash"]
    assert replayed.decision_trace.engine_input_hash == replayed.engine_result["engine_input_hash"]
    assert actual_keys == expected_keys
    assert len(trace_rows) == len(expected_keys)
    assert len(replayed.engine_result["decisions"]) == len(expected_keys)

    rolling_evidence = replayed.prepared_inputs.rolling_evidence
    assert len(rolling_evidence) == len(SYMBOLS)
    assert {item["symbol"] for item in rolling_evidence} == set(SYMBOLS)
    for fold in rolling_evidence:
        fixed = fold["fixed_parameters"]
        inference = fold["inference_interval"]
        calibration = fold["calibration_interval"]
        assert fold["fold"] == 1
        assert fold["training_rows"] >= MIN_TRAIN_ROWS
        assert calibration["rows"] >= MIN_CALIBRATION_ROWS
        assert fold["calibration_label_uses"] == "none"
        assert fixed["horizon_bars"] == HORIZON_BARS == 96
        assert fixed["label_available_after_bars"] == LABEL_AVAILABILITY_BARS == 97
        assert fixed["model"] == "HistGradientBoostingRegressor"
        assert fixed["model_parameters"] == MODEL_PARAMETERS
        assert fixed["train_lookback_bars"] == train_lookback_bars
        assert fixed["calibration_bars"] == calibration_bars
        assert fixed["inference_bars"] == inference_bars
        assert fixed["step_bars"] == inference_bars
        assert inference["start"] == plan["scope"]["start"]
        assert inference["end_exclusive"] == plan["scope"]["end"]
        assert fold["registered_scope_rows"] == inference_bars
        symbol_scope_rows = [
            row for row in trace_rows if row.record.symbol == fold["symbol"]
        ]
        assert fold["registered_scope_setup_rows"] == sum(
            row.setup for row in symbol_scope_rows
        )
        assert (
            pd.Timestamp(fold["training_max_label_available_at_plus_embargo"])
            < pd.Timestamp(fold["fit_cutoff"])
        )


def test_trace_missing_registered_candle_is_rejected(tmp_path, monkeypatch):
    plan, report, registered, by_path = _fixture(tmp_path, bars=2)
    _install_reader(monkeypatch, by_path)

    with pytest.raises(ValueError, match="does not cover every registered candle"):
        _registered_decision_trace_gate(tmp_path, report, registered)


def test_missing_execution_artifacts_remain_not_validated(tmp_path, monkeypatch):
    _, report, registered, by_path = _fixture(tmp_path)
    by_path["result.json"] = {"status": "RESEARCH_MORE"}
    _install_reader(monkeypatch, by_path)

    gate = _registered_decision_trace_gate(tmp_path, report, registered)

    assert gate["status"] == "NOT_VALIDATED"
    assert "complete execution artifact set" in gate["reason"]


def test_raw_control_plan_requires_the_persisted_engine_frame_snapshot(tmp_path, monkeypatch):
    from analysis.strategy_factory import research_governance as gov

    _, report, registered, by_path = _fixture(tmp_path)
    registered["plan"]["raw_control_replay"] = {"registered": True}
    by_path["result.json"] = {
        "status": "RESEARCH_MORE",
        "execution_artifacts": {
            "execution": {"path": "execution.json"},
            "decision_trace": {"path": "trace.json"},
            "ledger": {"path": "ledger.json"},
        },
    }
    _install_reader(monkeypatch, by_path)
    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *_args, **_kwargs: None)

    gate = _registered_decision_trace_gate(tmp_path, report, registered)

    assert gate["status"] == "NOT_VALIDATED"
    assert "complete execution artifact set" in gate["reason"]


def test_unknown_candidate_version_cannot_assert_trace_pass(tmp_path):
    _, report, registered, _ = _fixture(tmp_path)
    registered["plan"]["candidate_version"] = "unregistered-version"

    gate = _registered_decision_trace_gate(tmp_path, report, registered)

    assert gate["status"] == "NOT_VALIDATED"
    assert "no registered raw-data execution adapter" in gate["reason"]
