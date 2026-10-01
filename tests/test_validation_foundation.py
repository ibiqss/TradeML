from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.ledger_reconciliation import reconcile_ledger, summarize
from analysis.strategy_factory.temporal_validation import rolling_refit
from analysis.strategy_factory.portfolio_mtm import replay_sized_fills, bootstrap_mtm_path
from analysis.strategy_factory.research_governance import _validate_portfolio_risk_limits_plan, file_hash


def ledger_fixture(tmp_path):
    plan = dict(candidate_id="C", candidate_version="v1", scope=dict(start="2024-01-01T00:00:00Z", end="2025-01-01T00:00:00Z", symbols=["ETH"], regimes=["R"], timeframe="1h"), split=dict(train_end="2024-05-01T00:00:00Z", evaluation_start="2024-06-01T00:00:00Z", holdout_start="2024-10-01T00:00:00Z"))
    row = dict(trade_id="1", candidate_id="C", candidate_version="v1", symbol="ETH", regime="R", timeframe="1h", scenario_id="base", engine="canonical", side="LONG", signal_available_at="2024-10-02T00:00:00Z", entry_time="2024-10-02T01:00:00Z", outcome_available_at="2024-10-02T02:00:00Z", entry_price=100., exit_price=99., fee_bps=10., slippage_bps=5., funding_pnl_bps=2., gross_return_bps=-100., net_return_bps=-113.)
    metrics = {k: summarize([] if k == "train_diagnostic" else [row]) for k in ("train_diagnostic", "evaluation", "holdout", "recent_120d")}
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"trades": [row]}), encoding="utf-8")
    return path, plan, row, metrics


def test_ledger_recomputes_net_and_initial_drawdown(tmp_path):
    path, plan, _, metrics = ledger_fixture(tmp_path)
    result = reconcile_ledger(path, plan, metrics, dict(scenario_id="base", engine="canonical"))
    assert result["metrics"]["evaluation"]["max_dd_bps"] == 113.


def test_ledger_reconciliation_uses_supplied_verified_bytes(tmp_path):
    path, plan, _, metrics = ledger_fixture(tmp_path)
    verified = path.read_bytes()
    path.write_text("this path must not be reopened", encoding="utf-8")

    result = reconcile_ledger(
        path,
        plan,
        metrics,
        dict(scenario_id="base", engine="canonical"),
        verified_bytes=verified,
    )

    assert result["status"] == "PASS"
    assert result["row_count"] == 1


@pytest.mark.parametrize("mutation", [lambda r: r.update(net_return_bps=999.), lambda r: r.update(side="SHORT"), lambda r: r.update(scenario_id="stress"), lambda r: r.update(symbol="BTC"), lambda r: r.update(fee_bps=-1.), lambda r: r.update(outcome_available_at="2024-01-01T00:00:00Z")])
def test_ledger_rejects_false_economics(tmp_path, mutation):
    path, plan, row, metrics = ledger_fixture(tmp_path)
    mutation(row)
    path.write_text(json.dumps({"trades": [row]}), encoding="utf-8")
    with pytest.raises(ValueError):
        reconcile_ledger(path, plan, metrics, dict(scenario_id="base", engine="canonical"))


def test_false_report_metric_and_duplicate_rejected(tmp_path):
    path, plan, row, metrics = ledger_fixture(tmp_path)
    metrics["holdout"]["net_bps"] = 1.
    with pytest.raises(ValueError, match="metric mismatch"):
        reconcile_ledger(path, plan, metrics, dict(scenario_id="base", engine="canonical"))
    path.write_text(json.dumps([row, row]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        reconcile_ledger(path, plan, metrics, dict(scenario_id="base", engine="canonical"))


def wf_fixture():
    idx = pd.date_range("2024-01-01", periods=40, freq="h", tz="UTC")
    x = pd.DataFrame({"x": np.arange(40.)}, index=idx)
    y = pd.Series(np.arange(40.), index=idx)
    availability = pd.Series(idx + pd.Timedelta(hours=3), index=idx)
    folds = [dict(train_start=idx[0], test_start=idx[15], test_end=idx[20]), dict(train_start=idx[0], test_start=idx[20], test_end=idx[25])]
    return idx, x, y, availability, folds


def test_rolling_refit_fits_fresh_purged_models_without_test_labels():
    idx, x, y, available, folds = wf_fixture()
    fitted = []
    class Model:
        def fit(self, a, b):
            fitted.append((a.index, b.copy()))
            self.mean = b.mean()
        def predict(self, a):
            return np.repeat(self.mean, len(a))
    result = rolling_refit(x, y, available, folds, Model, holdout_start=idx[30], purge_bars=3, embargo_bars=1)
    assert len(fitted) == 2
    assert fitted[0][0].max() == idx[10]
    assert len(result["predictions"]) == 10
    changed = y.copy()
    changed.loc[idx[25]:] = 99999.
    other = rolling_refit(x, changed, available, folds, Model, holdout_start=idx[30], purge_bars=3, embargo_bars=1)
    pd.testing.assert_series_equal(result["predictions"], other["predictions"])
    assert result["status"] == "NOT_VALIDATED"  # no profitability claim


def test_refit_rejects_holdout_fold():
    idx, x, y, available, folds = wf_fixture()
    with pytest.raises(ValueError, match="holdout"):
        rolling_refit(x, y, available, folds, lambda: None, holdout_start=idx[16], purge_bars=3, embargo_bars=1)


def test_real_sklearn_preprocessor_is_refitted_inside_each_fold():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression
    idx, x, y, available, folds = wf_fixture()
    models = []
    def factory():
        model = make_pipeline(StandardScaler(), LinearRegression())
        models.append(model)
        return model
    result = rolling_refit(x, y * 2 + 1, available, folds, factory, holdout_start=idx[30], purge_bars=3, embargo_bars=1)
    np.testing.assert_allclose(result["predictions"], np.arange(15, 25) * 2 + 1)
    assert models[0][0].mean_[0] == 5.
    assert models[1][0].mean_[0] == 7.5


def test_two_coins_mark_together_instead_of_summing_separate_maes():
    idx, marks, trade = mtm_fixture()
    marks["BTC"] = [100., 105., 100., 100.]
    other = dict(trade, trade_id="2", symbol="BTC", quantity=.5)
    trade["quantity"] = .5
    result = replay_sized_fills([trade, other], marks, [], initial_equity=100., maintenance_rates={"ETH": .005, "BTC": .005}, expected_funding_events=[])
    assert result["max_drawdown_pct"] == 0.


def test_funding_settles_before_exit_and_quantity_cap_is_enforced():
    idx, marks, trade = mtm_fixture()
    event = dict(trade_id="1", time=idx[2], cash_delta_usd=-2.)
    result = replay_sized_fills([trade], marks, [event], initial_equity=100., maintenance_rates={"ETH": .005}, expected_funding_events=[event])
    assert result["final_equity"] == 98.
    huge = dict(trade, quantity=100.)
    result = replay_sized_fills([huge], marks, [], initial_equity=100., maintenance_rates={"ETH": .005}, expected_funding_events=[])
    assert result["rejected"][0]["reason"] == "SIZE_EXCEEDS_CURRENT_CAP"
    assert result["final_equity"] == 100.


def mtm_fixture():
    idx = pd.date_range("2024-01-01", periods=4, freq="5min", tz="UTC")
    marks = pd.DataFrame({"ETH": [100., 95., 100., 100.]}, index=idx)
    trade = dict(trade_id="1", candidate_id="C", symbol="ETH", side="LONG", entry_time=idx[0], exit_time=idx[2], entry_price=100., exit_price=100., quantity=1., leverage=2., stop_price=94., entry_fee_usd=0., exit_fee_usd=0., close_cost_reserve_usd=0.)
    return idx, marks, trade


def test_mtm_sees_intratrade_drawdown_when_final_pnl_zero():
    _, marks, trade = mtm_fixture()
    result = replay_sized_fills([trade], marks, [], initial_equity=100., maintenance_rates={"ETH": .005}, expected_funding_events=[])
    assert result["max_drawdown_pct"] == 5.
    assert result["final_equity"] == 100.
    assert result["mark_frequency"] == "5min"
    assert [row["time"] for row in result["path"]] == [stamp.isoformat() for stamp in marks.index]
    assert all(len(row["position_marks"]) == (1 if index < 2 else 0) for index, row in enumerate(result["path"]))
    assert len(result["event_path"]) > len(result["path"])


def test_mtm_reports_distinct_exposure_metrics_and_summaries_under_defaults():
    _, marks, trade = mtm_fixture()
    trade["close_cost_reserve_usd"] = 2.0

    result = replay_sized_fills(
        [trade], marks, [], initial_equity=100.0,
        maintenance_rates={"ETH": 0.005}, expected_funding_events=[],
    )

    entry_stage = next(
        row for row in result["event_path"]
        if row["stage"] == "post_entry" and row["time"] == marks.index[0].isoformat()
    )
    assert result["status"] == "PASS"  # omitted new caps preserve legacy behavior
    assert entry_stage["exposure_pct"] == pytest.approx(50.0)  # margin/equity
    assert entry_stage["gross_exposure_pct"] == pytest.approx(100.0)  # notional/equity
    assert entry_stage["maintenance_utilization_pct"] == pytest.approx(0.5)
    assert entry_stage["cumulative_funding_debit_pct"] == pytest.approx(0.0)
    assert entry_stage["open_risk_pct"] == pytest.approx(8.0)
    assert result["max_margin_pct"] == pytest.approx(
        max(row["exposure_pct"] for row in result["event_path"])
    )
    assert result["max_gross_exposure_pct"] == pytest.approx(
        max(row["gross_exposure_pct"] for row in result["event_path"])
    )
    assert result["max_maintenance_utilization_pct"] == pytest.approx(
        max(row["maintenance_utilization_pct"] for row in result["event_path"])
    )
    assert result["max_funding_debit_pct"] == pytest.approx(0.0)
    assert result["max_open_risk_pct"] == pytest.approx(
        max(row["open_risk_pct"] for row in result["event_path"])
    )


def test_mtm_gross_exposure_cap_fails_closed_and_keeps_stage_violation():
    idx, marks, trade = mtm_fixture()
    trade.update(quantity=2.0, leverage=3.0, exit_time=idx[1], exit_price=95.0)
    result = replay_sized_fills(
        [trade], marks, [], initial_equity=100.0,
        maintenance_rates={"ETH": 0.005}, expected_funding_events=[],
        max_gross_exposure_pct=205.0,
        global_risk_pct=50.0, symbol_risk_pct=50.0, direction_risk_pct=50.0,
    )

    assert result["status"] == "FAIL"
    assert result["fail_closed"] is True
    assert result["max_gross_exposure_pct"] > 205.0
    assert any(
        "GROSS_EXPOSURE_CAP" in violation["reasons"]
        and violation["stage"] == "pre_exit"
        for violation in result["violations"]
    )
    assert any(
        row["stage"] == "pre_exit" and row["gross_exposure_pct"] > 205.0
        for row in result["event_path"]
    )
    canonical_at_exit = next(row for row in result["path"] if row["time"] == idx[1].isoformat())
    assert canonical_at_exit["open_positions"] == 0
    assert canonical_at_exit["gross_exposure_pct"] == 0.0


def test_mtm_maintenance_utilization_cap_uses_equity_denominator():
    _, marks, trade = mtm_fixture()
    result = replay_sized_fills(
        [trade], marks, [], initial_equity=100.0,
        maintenance_rates={"ETH": 0.005}, expected_funding_events=[],
        max_maintenance_utilization_pct=0.4,
    )

    entry_stage = next(
        row for row in result["event_path"]
        if row["stage"] == "post_entry" and row["time"] == marks.index[0].isoformat()
    )
    assert entry_stage["maintenance_utilization_pct"] == pytest.approx(
        entry_stage["maintenance"] / entry_stage["equity"] * 100.0
    )
    assert result["max_maintenance_utilization_pct"] > 0.4
    assert result["status"] == "FAIL"
    assert any(
        "MAINTENANCE_UTILIZATION_CAP" in violation["reasons"]
        for violation in result["violations"]
    )


def test_mtm_funding_debit_cap_accumulates_negative_cashflows_without_netting_credits():
    idx, marks, trade = mtm_fixture()
    debits_and_credits = [
        dict(trade_id="1", time=idx[1], cash_delta_usd=-3.0),
        dict(trade_id="1", time=idx[2], cash_delta_usd=10.0),
    ]
    result = replay_sized_fills(
        [trade], marks, debits_and_credits, initial_equity=100.0,
        maintenance_rates={"ETH": 0.005}, expected_funding_events=debits_and_credits,
        max_funding_debit_pct=2.9,
    )

    at_debit = [
        row for row in result["event_path"]
        if row["time"] == idx[1].isoformat()
    ]
    after_credit = [
        row for row in result["event_path"]
        if row["time"] == idx[2].isoformat()
    ]
    assert all(row["cumulative_funding_debit_pct"] == pytest.approx(3.0) for row in at_debit)
    assert all(row["cumulative_funding_debit_pct"] == pytest.approx(3.0) for row in after_credit)
    assert result["max_funding_debit_pct"] == pytest.approx(3.0)
    assert result["status"] == "FAIL"
    assert result["fail_closed"] is True
    assert any(
        "FUNDING_DEBIT_CAP" in violation["reasons"]
        and violation["stage"] == "pre_exit"
        for violation in result["violations"]
    )


def test_mtm_open_risk_is_adverse_distance_to_stop():
    idx = pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC")
    trade = dict(
        trade_id="risk-direction",
        candidate_id="C",
        symbol="ETH",
        side="LONG",
        entry_time=idx[0],
        exit_time=idx[2],
        entry_price=100.0,
        exit_price=100.0,
        quantity=1.0,
        leverage=2.0,
        stop_price=94.0,
        entry_fee_usd=0.0,
        exit_fee_usd=0.0,
        close_cost_reserve_usd=0.0,
    )

    profitable = replay_sized_fills(
        [trade],
        pd.DataFrame({"ETH": [100.0, 110.0, 100.0]}, index=idx),
        [],
        initial_equity=100.0,
        maintenance_rates={"ETH": 0.005},
        expected_funding_events=[],
    )
    marked_entry = next(row for row in profitable["path"] if row["time"] == idx[0].isoformat())
    marked_profit = next(row for row in profitable["path"] if row["time"] == idx[1].isoformat())
    assert marked_entry["open_risk"] == pytest.approx(6.0)
    assert marked_profit["open_risk"] == pytest.approx(16.0)

    adverse = replay_sized_fills(
        [trade],
        pd.DataFrame({"ETH": [100.0, 95.0, 100.0]}, index=idx),
        [],
        initial_equity=100.0,
        maintenance_rates={"ETH": 0.005},
        expected_funding_events=[],
    )
    marked_loss = next(row for row in adverse["path"] if row["time"] == idx[1].isoformat())
    assert marked_loss["open_risk"] == pytest.approx(1.0)


@pytest.mark.parametrize("side,stop", [("LONG", 50.0), ("SHORT", 150.0)])
def test_mtm_open_risk_cap_counts_distance_to_protective_stop(side, stop):
    idx = pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC")
    trade = {
        "trade_id": f"risk-cap-{side}", "candidate_id": "C", "symbol": "ETH",
        "side": side, "entry_time": idx[0], "exit_time": idx[2],
        "entry_price": 100.0, "exit_price": 100.0, "quantity": 1.0,
        "leverage": 2.0, "stop_price": stop, "entry_fee_usd": 0.0,
        "exit_fee_usd": 0.0, "close_cost_reserve_usd": 0.0,
    }

    accepted = replay_sized_fills(
        [trade], pd.DataFrame({"ETH": [100.0] * 3}, index=idx), [],
        initial_equity=100.0, maintenance_rates={"ETH": 0.005},
        expected_funding_events=[], global_risk_pct=60.0,
        symbol_risk_pct=60.0, direction_risk_pct=60.0,
    )
    assert accepted["status"] == "PASS"
    assert accepted["max_open_risk_pct"] == pytest.approx(50.0)

    rejected = replay_sized_fills(
        [trade], pd.DataFrame({"ETH": [100.0] * 3}, index=idx), [],
        initial_equity=100.0, maintenance_rates={"ETH": 0.005},
        expected_funding_events=[], global_risk_pct=40.0,
        symbol_risk_pct=40.0, direction_risk_pct=40.0,
    )
    assert rejected["status"] == "FAIL"
    assert rejected["fail_closed"] is True
    assert rejected["rejected"][0]["reason"] == "SIZE_EXCEEDS_CURRENT_CAP"


@pytest.mark.parametrize(
    "side, prices, stop",
    [
        ("LONG", [100., 94., 100.], 94.),
        ("SHORT", [100., 106., 100.], 106.),
    ],
)
def test_mtm_reports_stop_breach_without_synthetic_fill(side, prices, stop):
    idx = pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC")
    marks = pd.DataFrame({"ETH": prices}, index=idx)
    trade = dict(
        trade_id="1",
        candidate_id="C",
        symbol="ETH",
        side=side,
        entry_time=idx[0],
        exit_time=idx[2],
        entry_price=100.,
        exit_price=100.,
        quantity=1.,
        leverage=2.,
        stop_price=stop,
        entry_fee_usd=0.,
        exit_fee_usd=0.,
        close_cost_reserve_usd=0.,
    )

    result = replay_sized_fills(
        [trade],
        marks,
        [],
        initial_equity=100.,
        maintenance_rates={"ETH": .005},
        expected_funding_events=[],
    )

    stop_violations = [
        violation
        for violation in result["violations"]
        if "STOP_BREACH" in violation["reasons"]
    ]
    assert result["status"] == "FAIL"
    assert result["fail_closed"] is True
    assert len(stop_violations) == 1
    assert stop_violations[0]["reason"] == "STOP_BREACH"
    assert stop_violations[0]["trade_ids"] == ["1"]
    assert result["stop_breaches"] == stop_violations
    assert result["final_equity"] == 100.


def test_mtm_exits_before_new_entry_same_timestamp():
    idx, marks, trade = mtm_fixture()
    second = dict(trade, trade_id="2", entry_time=idx[2], exit_time=idx[3])
    result = replay_sized_fills([trade, second], marks, [], initial_equity=100., maintenance_rates={"ETH": .005}, expected_funding_events=[])
    assert result["rejected"] == []


def test_missing_marks_and_funding_rejected():
    idx, marks, trade = mtm_fixture()
    with pytest.raises(ValueError, match="mark grid"):
        replay_sized_fills([trade], marks.drop(idx[1]), [], initial_equity=100., maintenance_rates={"ETH": .005}, expected_funding_events=[])
    with pytest.raises(ValueError, match="funding coverage"):
        replay_sized_fills([trade], marks, [], initial_equity=100., maintenance_rates={"ETH": .005}, expected_funding_events=[dict(trade_id="1", time=idx[1])])


def test_bootstrap_keeps_joint_intraday_drawdown_and_determinism():
    stamps = pd.date_range("2024-01-01", periods=14*2 + 1, freq="12h", tz="UTC")
    report = dict(method="synchronous_mark_to_market_overlap", status="PASS", initial_equity=100., mark_frequency="12h", path=[dict(time=t.isoformat(), equity=100. if i == 0 or i % 2 == 0 else 90.) for i, t in enumerate(stamps)])
    first = bootstrap_mtm_path(report, runs=10000, seed=7)
    assert first == bootstrap_mtm_path(report, runs=10000, seed=7)
    assert first["drawdown_p95"] == pytest.approx(10.)
    assert first["status"] == "FAIL"  # flat terminal equity is not positive alpha


def test_bootstrap_rejects_path_that_jumps_before_first_mark():
    stamps = pd.date_range("2024-01-01", periods=14 * 2, freq="12h", tz="UTC")
    report = dict(
        method="synchronous_mark_to_market_overlap",
        status="PASS",
        initial_equity=100.0,
        mark_frequency="12h",
        path=[dict(time=t.isoformat(), equity=90.0 if i % 2 == 0 else 100.0) for i, t in enumerate(stamps)],
    )
    with pytest.raises(ValueError, match="equity path"):
        bootstrap_mtm_path({**report, "initial_equity": 95.0}, runs=10, seed=7)


@pytest.mark.parametrize("corruption", ["duplicate_timestamp", "missing_bar"])
def test_bootstrap_rejects_duplicate_or_missing_mark_timestamps(corruption):
    stamps = pd.date_range("2024-01-01", periods=14 * 2 + 1, freq="12h", tz="UTC")
    path = [dict(time=t.isoformat(), equity=100.0) for t in stamps]
    if corruption == "duplicate_timestamp":
        path[-1]["time"] = path[-2]["time"]
    else:
        path.pop(4)
    report = {
        "method": "synchronous_mark_to_market_overlap",
        "status": "PASS",
        "initial_equity": 100.0,
        "mark_frequency": "12h",
        "path": path,
    }
    with pytest.raises(ValueError, match="unique|complete mark frequency"):
        bootstrap_mtm_path(report, runs=10, seed=7)


def test_portfolio_risk_limits_must_be_complete_and_funding_schedule_pinned(tmp_path):
    schedule_path = tmp_path / "funding_schedule.json"
    schedule_path.write_text(json.dumps({"events": []}), encoding="utf-8")
    schedule_ref = {"path": schedule_path.name, "sha256": file_hash(schedule_path)}
    limits = {
        "model": "explicit_cross_margin_maintenance_rates_v1",
        "maintenance_rates": {"BTC": 0.005},
        "max_drawdown_pct": 20.0,
        "max_margin_pct": 85.0,
        "max_maintenance_utilization_pct": 90.0,
        "max_gross_exposure_pct": 200.0,
        "global_risk_pct": 20.0,
        "symbol_risk_pct": 10.0,
        "direction_risk_pct": 15.0,
        "max_funding_debit_pct": 5.0,
        "expected_funding_schedule_artifact": schedule_ref,
    }
    plan = {
        "scope": {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T02:00:00Z",
                  "timeframe": "1h", "symbols": ["BTC"]},
        "execution": {"portfolio_initial_equity_usd": 1000.0, "portfolio_risk_limits": limits},
        "inputs": [{**schedule_ref, "role": "context"}],
    }

    _validate_portfolio_risk_limits_plan(plan, tmp_path)

    incomplete = json.loads(json.dumps(plan))
    incomplete["execution"]["portfolio_risk_limits"].pop("max_gross_exposure_pct")
    with pytest.raises(ValueError, match="complete registered risk contract"):
        _validate_portfolio_risk_limits_plan(incomplete, tmp_path)

    unpinned = json.loads(json.dumps(plan))
    unpinned["inputs"] = []
    with pytest.raises(ValueError, match="registered data/context input"):
        _validate_portfolio_risk_limits_plan(unpinned, tmp_path)
