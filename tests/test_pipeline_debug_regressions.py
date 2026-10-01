"""Adversarial regressions from the general pipeline review (no strategy tuning)."""
from types import SimpleNamespace

import pandas as pd
import pytest

from analysis.pipeline_contracts import ExecutionProfile, describe_artifact
from analysis.strategy_factory.research_orchestrator import build_validation_snapshot, write_run_outputs


def run_stub():
    return SimpleNamespace(run_id="test", candidate_id="C", candidate_version="v1",
                           execution_profile_id="p", scope="full", scenario="base", engine="canonical")


@pytest.mark.parametrize("gates", [{}, {"profit_factor": {"status": "PASS"}}, {"safety_pass": {"status": "NOT_VALIDATED"}}])
def test_missing_safety_never_permits_observation(gates):
    result = build_validation_snapshot(run_stub(), {}, gates)
    assert not result.shadow_observation_allowed
    assert result.validation_status != "PASS"


def test_explicit_unknown_safety_overrides_caller_boolean():
    result = build_validation_snapshot(run_stub(), {}, {"safety_pass": {"status": "NON_COMPARABLE"}}, contract_ok=True, safety_ok=True)
    assert not result.shadow_observation_allowed


def test_missing_quality_checks_are_serialized_not_only_counted():
    from analysis.strategy_factory.research_governance import CHECKS
    result = build_validation_snapshot(run_stub(), {}, {}, contract_ok=True, safety_ok=True)
    assert result.validation_status == "RESEARCH_MORE"
    assert not result.shadow_observation_allowed
    assert all(result.gates[key]["status"] == "NOT_VALIDATED" for key in CHECKS)


def test_shadow_requires_every_registered_research_gate_to_pass():
    from analysis.strategy_factory.research_governance import CHECKS

    gates = {key: {"status": "PASS"} for key in CHECKS}
    result = build_validation_snapshot(run_stub(), {}, gates, contract_ok=True, safety_ok=True)
    assert result.shadow_observation_allowed

    gates["walk_forward"] = {"status": "NOT_VALIDATED", "reason": "missing refit evidence"}
    result = build_validation_snapshot(run_stub(), {}, gates, contract_ok=True, safety_ok=True)
    assert not result.shadow_observation_allowed


def test_failed_contract_cannot_retain_pass_label():
    result = build_validation_snapshot(run_stub(), {}, {"contract_pass": {"status": "PASS"}}, contract_ok=False, safety_ok=True)
    assert result.gates["contract_pass"]["status"] == "FAIL"
    assert not result.shadow_observation_allowed


@pytest.mark.parametrize("kwargs", [dict(fee_bps_per_side=float("nan")), dict(leverage=float("inf")), dict(horizon_bars=1.5), dict(entry_latency_bars=float("nan")), dict(signal_on_closed_candle=False), dict(same_bar_priority="target_before_stop"), dict(timezone="local")])
def test_invalid_execution_profiles_rejected(kwargs):
    assert not ExecutionProfile(**kwargs).validate()[0]


@pytest.mark.parametrize("side,latency", [("LONG", 0), ("SHORT", 0), ("LONG", 1), ("SHORT", 1)])
def test_entry_bar_stop_even_after_pending(side, latency):
    from analysis.optimized_backtest import OptimizedBacktest
    idx = pd.date_range("2026-01-01", periods=64, freq="h")
    frame = pd.DataFrame(dict(open=100., high=100.1, low=99.9, close=100., volume=100., atr=1.), index=idx)
    entry = 60 + latency
    frame.loc[idx[entry], "low" if side == "LONG" else "high"] = 90. if side == "LONG" else 110.
    bt = OptimizedBacktest(entry_latency_bars=latency, sl_atr_mult=1., tp_atr_mult=50., leverage=1, slippage_model="fixed")
    bt._external_signals = {idx[59]: side}
    bt.run(frame)
    assert len(bt.trades) == 1
    assert bt.trades[0]["reason"] == "SL"
    assert bt.trades[0]["exit_time"] == idx[entry]
    assert bt.trades[0]["net_pnl"] < 0


@pytest.mark.parametrize("missing", [False, True])
def test_source_change_cannot_be_rehashed_as_immutable(tmp_path, missing):
    path = tmp_path / "source.json"
    path.write_text("{}", encoding="utf-8")
    record = describe_artifact(tmp_path, path, kind="trade_ledger")
    run = run_stub()
    run.artifacts = (record,)
    if missing:
        path.unlink()
    else:
        path.write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="source artifact"):
        write_run_outputs(tmp_path, run, {}, None, None, update_latest_pointer=False)
    assert not (tmp_path / "analysis/runs/latest_shadow_bundle.json").exists()


def test_write_run_outputs_rejects_artifact_outside_project_root(tmp_path):
    outside = tmp_path.parent / "outside_research_source.json"
    outside.write_text("{}", encoding="utf-8")
    record = describe_artifact(tmp_path, outside, kind="trade_ledger")
    run = run_stub()
    run.artifacts = (record,)

    with pytest.raises(ValueError, match="outside project root"):
        write_run_outputs(tmp_path, run, {}, None, None, update_latest_pointer=False)


def test_write_run_outputs_rejects_distinct_sources_with_same_basename(tmp_path):
    first = tmp_path / "first" / "evidence.json"
    second = tmp_path / "second" / "evidence.json"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text('{"same": true}', encoding="utf-8")
    second.write_text('{"same": true}', encoding="utf-8")
    run = run_stub()
    run.artifacts = (
        describe_artifact(tmp_path, first, kind="evidence_a"),
        describe_artifact(tmp_path, second, kind="evidence_b"),
    )

    with pytest.raises(ValueError, match="basename collision"):
        write_run_outputs(tmp_path, run, {}, None, None, update_latest_pointer=False)


def test_default_costs_do_not_read_runtime_feedback(monkeypatch):
    from analysis import scoring
    monkeypatch.setattr(scoring, "_apply_live_slippage_feedback_to", lambda _: pytest.fail("implicit live feedback"))
    assert scoring.get_pipeline_execution_defaults()["slippage"] == 0.0005


def test_iid_diagnostic_cannot_claim_portfolio_monte_carlo_pass():
    from analysis.strategy_factory.research_experiment import _monte_carlo
    result = _monte_carlo([{"net_return_bps": 10.}] * 20, 100, 1)
    assert result["diagnostic_status"] == "PASS"
    assert result["status"] == "NOT_VALIDATED"
