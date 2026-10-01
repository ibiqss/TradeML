from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.research_experiment import _is_contiguous, _walk_forward, summarize_rows
from analysis.strategy_factory.five_strategy_execution_stress_lab import (
    _bootstrap_daily_returns, _causal_slippage_bps, _prior_bar, _protective_stop_path,
)
from analysis.strategy_factory.temporal_validation import purged_training_mask
from tools.validate_transition_long_ranker_loss_pause import _apply_loss_pause
from tools.validate_transition_long_barrier_classifier_loss_pause import _barrier_labels


def stamp(hour):
    return pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=hour)


def trade(name, signal, exit_, pnl):
    return dict(symbol=name, signal_time=stamp(signal), exit_time=stamp(exit_), net_return_bps=pnl)


def test_future_loss_does_not_block_a_signal_before_exit():
    rows = [trade("A", 0, 10, -100), trade("B", 3, 15, 300), trade("C", 11, 20, 200)]
    assert [r["symbol"] for r in _apply_loss_pause(rows, 4)] == ["A", "B"]


def test_skipped_future_loss_never_extends_pause():
    rows = [trade("A", 0, 2, -100), trade("B", 3, 30, -100), trade("C", 7, 8, 200)]
    assert [r["symbol"] for r in _apply_loss_pause(rows, 4)] == ["A", "C"]


def test_exit_availability_not_open_label_controls_pause():
    a = trade("A", 0, 2, -100)
    a["outcome_available_at"] = stamp(3)
    rows = [a, trade("B", 2, 8, 100), trade("C", 3, 9, 100)]
    assert [r["symbol"] for r in _apply_loss_pause(rows, 4)] == ["A", "B"]


def test_first_gap_is_not_dropped_from_continuity_check():
    index = pd.DatetimeIndex([stamp(0), stamp(2), stamp(3)])
    assert not _is_contiguous(index, 0, 2, pd.Timedelta(hours=1))


def test_purge_excludes_labels_reaching_fit_cutoff():
    index = pd.date_range(stamp(0), periods=20, freq="h")
    mask = purged_training_mask(index, stamp(0), stamp(10), 3)
    assert index[mask].tolist() == index[:6].tolist()


def test_incomplete_barrier_targets_are_not_training_labels():
    index = pd.date_range(stamp(0), periods=6, freq="h")
    f = pd.DataFrame(dict(open=100., high=101., low=99., close=100.), index=index)
    f.attrs["_contract_regime_table"] = pd.DataFrame({"regime_id": "TRANSITION"}, index=index)
    labels = _barrier_labels(f, horizon=3, up_bps=500, down_bps=300)
    assert labels.iloc[-3:].isna().all()
    assert labels.iloc[:3].notna().all()


def test_week_internal_drawdown_is_not_erased():
    result = _bootstrap_daily_returns([.5, -.3, 0, 0, 0, 0, 0], 10_000, 42)
    assert result["bootstrap_drawdown_p95_pct"] == pytest.approx(30)
    assert not result["bootstrap_gate_pass"]
    assert result == _bootstrap_daily_returns([.5, -.3, 0, 0, 0, 0, 0], 10_000, 42)


def test_realized_slices_do_not_claim_model_walkforward():
    result = _walk_forward([trade(str(i), i, i+1, 10) for i in range(12)])
    assert result["status"] == "NOT_VALIDATED"


def test_unclosed_5m_bar_cannot_calibrate_slippage():
    f = pd.DataFrame({"x": [1, 2]}, index=[stamp(0), stamp(0) + pd.Timedelta(minutes=5)])
    assert _prior_bar(f, stamp(0) + pd.Timedelta(minutes=7), 0)["x"] == 1
    with pytest.raises(ValueError):
        _prior_bar(f, stamp(1), 1)


def test_slippage_does_not_hide_high_participation_with_a_cap():
    bar = pd.Series(dict(atr14_bps=1, range_bps=1, quote_volume=1000))
    assert _causal_slippage_bps(bar, 2000) > _causal_slippage_bps(bar, 1000) > 75


@pytest.mark.parametrize("side,opened,high,low,expected", [
    ("LONG", 100, 120, 20, -700), ("SHORT", 100, 200, 80, -700),
    ("LONG", 90, 150, 20, -1000), ("SHORT", 110, 200, 20, -1000),
])
def test_post_stop_extremes_are_not_position_mae(side, opened, high, low, expected):
    f = pd.DataFrame(dict(open=[opened], high=[high], low=[low]), index=[stamp(0)])
    result = _protective_stop_path(f, entry_time=stamp(0), planned_exit_time=stamp(0), entry_price=100, side=side, stop_bps=700)
    assert result["mae_bps"] == pytest.approx(expected)
    assert result["mfe_bps"] == 0


def test_one_missing_bar_is_not_comparable_even_with_99pct_coverage():
    index = pd.date_range(stamp(0), periods=201, freq="5min")
    f = pd.DataFrame(dict(open=100., high=101., low=99.), index=index).drop(index[100])
    result = _protective_stop_path(f, entry_time=index[0], planned_exit_time=index[-1], entry_price=100, side="LONG", stop_bps=700)
    assert result["path_coverage_pct"] > 99
    assert not result["path_complete"]


def test_drawdown_includes_first_loss_and_is_input_order_invariant():
    rows = [trade("A", 0, 1, -100), trade("B", 1, 2, 200), trade("C", 2, 3, -50)]
    assert summarize_rows(rows)["max_dd_bps"] == 100
    assert summarize_rows(rows[::-1]) == summarize_rows(rows)


def test_invalidated_bundle_is_rejected_even_without_manifest_verification(tmp_path):
    from live_trading.core.shadow_bundle import load_shadow_bundle, ShadowBundleError
    bundle = tmp_path / "shadow_bundle.json"
    bundle.write_text("{}", encoding="utf-8")
    (tmp_path / "INVALIDATED.json").write_text('{"status":"INVALIDATED"}', encoding="utf-8")
    with pytest.raises(ShadowBundleError, match="invalidated"):
        load_shadow_bundle(bundle, require_unfrozen=False, verify_manifest=False)


def test_funding_detects_interior_gap_with_good_outer_coverage():
    from analysis.strategy_factory.five_strategy_execution_stress_lab import _interval_funding
    times = np.array([stamp(i).tz_localize(None).to_datetime64() for i in (0, 8, 24, 32)])
    _, covered = _interval_funding((times, np.array([0, .001, .002, .003, .004])), entry_time=stamp(1), exit_time=stamp(30), side="LONG")
    assert not covered


def test_partial_fill_scales_wallet_and_future_exit_slip_does_not_size_entry(monkeypatch):
    import analysis.strategy_factory.five_strategy_execution_stress_lab as lab
    monkeypatch.setattr(lab, "_stored_slippage", lambda *a, **kw: 0.)
    profile = dict(protective_stop_bps_by_candidate={"X": 700.}, primary_wallet_usd=100., symbol_risk_cap_pct=10., same_direction_risk_cap_pct=15., wallet_utilization_pct=85., max_equity_at_risk_drawdown_pct=20.)
    row = dict(candidate_id="X", symbol="BTC", side="LONG", actual_entry_time=stamp(0), actual_exit_time=stamp(2), entry_price=100., entry_fee_bps=0., exit_fee_bps=0., entry_slippage_bps=0., exit_slippage_bps=0., gross_return_bps=1000., mae_bps=-100., min_notional_usdt=0., fill_fraction=1.)
    def replay(item):
        return lab._portfolio_replay(pd.DataFrame([item]), profile, risk_pct=1., leverage=2., global_cap_pct=20.)
    full = replay(row)
    partial = replay({**row, "fill_fraction": .5})
    future_changed = replay({**row, "exit_slippage_bps": 10000.})
    assert partial["final_equity_usd"] - 100 == pytest.approx((full["final_equity_usd"] - 100) / 2)
    assert partial["max_margin_utilization_pct"] == pytest.approx(full["max_margin_utilization_pct"] / 2)
    assert future_changed["final_equity_usd"] == full["final_equity_usd"]


def test_immutable_run_reuses_identical_and_rejects_changed_or_corrupt(tmp_path, monkeypatch):
    import analysis.strategy_factory.five_strategy_execution_stress_lab as lab
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    report = dict(candidates={}, maker_status="RESEARCH_ONLY", decision="RESEARCH_MORE", hard_scenario_gate_pass=False, risk_gate_pass=False, bootstrap_gate_pass=False, portfolio_best_under_20pct_dd=None)
    snapshot = dict(snapshot_id="test", snapshot_hash="test")
    def write(value):
        return lab.write_run(value, snapshot, pd.DataFrame(), pd.DataFrame(), dict(run_id="test_run", inputs={}), tmp_path / "outputs")
    folder = write(report)
    assert write(report) == folder
    with pytest.raises(FileExistsError):
        write({**report, "maker_status": "CHANGED"})
    (folder / "candidate_summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted"):
        write(report)


def test_price_gross_arithmetic_is_not_a_tautological_net_check(tmp_path, monkeypatch):
    import json
    import analysis.strategy_factory.economic_optimization_lab as lab
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    source = tmp_path / "ledger.json"
    source.write_text(json.dumps({"trades": [{"symbol": "BTC", "side": "LONG", "entry_time": str(stamp(0)), "exit_time": str(stamp(1)), "entry_price": 100, "exit_price": 101, "gross_return_bps": 200, "net_return_bps": 180}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="price/gross"):
        lab._load_candidate_ledger("X", {"path": str(source), "format": "json"})
