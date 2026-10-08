import copy

import pandas as pd
import pytest

from research.validation import economic_assessment as checks
from tests.test_economic_backtrader import profile, inputs


def toy():
    frames, marks = inputs(240)
    settings = profile()
    settings["portfolio_start"] = frames["SOL"].index[0].isoformat()
    plan = dict(seed=42, scope=dict(start=settings["portfolio_start"], end=(frames["SOL"].index[-1]+pd.Timedelta(hours=1)).isoformat()),
        split=dict(evaluation_start=settings["portfolio_start"], holdout_start=(frames["SOL"].index[200]).isoformat()))
    spec = dict(parameters=dict(economic_profile=settings))
    plan["financial_validation_schedule"] = checks.locked_schedule(plan, random_runs=2)
    return plan, spec, frames, marks


@pytest.mark.parametrize("runs", [True, 0, 1001, 2.5])
def test_invalid_random_budget(runs):
    plan, *_ = toy()
    with pytest.raises(ValueError):
        checks.locked_schedule(plan, random_runs=runs)


def test_schedule_cannot_hide_or_rename_case():
    plan, *_ = toy()
    assert checks.validate_schedule(plan)["random_runs"] == 2
    plan["financial_validation_schedule"]["cases"][0]["case_id"] = "pretend"
    with pytest.raises(ValueError, match="locked static protocol"):
        checks.validate_schedule(plan)


def test_real_wallet_controls_and_funding_stress(monkeypatch):
    plan, spec, frames, marks = toy()
    config = dict(side="LONG", delay=0, horizon=3, extensions=None, loss_pause=False,
        legacy_reservations=False, exit_mode="next_open", cost_bps=20.)
    monkeypatch.setattr(checks, "_execution_contract", lambda *_: ({}, config.copy()))
    t = frames["SOL"].index
    events = [dict(symbol="SOL", timestamp=t[2], funding_rate=.001, mark_price=100.)]
    base_case = plan["financial_validation_schedule"]["cases"][0]
    base, engine = checks.run_case(plan, spec, frames, marks, events, base_case)
    assert base["metrics"]["net_pnl_usdt"] == pytest.approx(-.15)
    assert len(engine["decisions"]) == 240
    stressed = next(c for c in plan["financial_validation_schedule"]["cases"] if c["case_id"] == "S2")
    result, _ = checks.run_case(plan, spec, frames, marks, events, stressed)
    assert result["metrics"]["net_pnl_usdt"] == pytest.approx(-.25)
    random_cases = [c for c in plan["financial_validation_schedule"]["cases"] if c["kind"] == "random"]
    nulls = [checks.run_case(plan, spec, frames, marks, events, c)[0] for c in random_cases]
    assert all(r["metrics"]["lifecycle_status"] == "COMPARABLE" for r in nulls)
    assert nulls[0]["setup_counts"] == {"SOL": 1}
    assert checks.compare_random(base, nulls, 2)["runs"] == 2
    with pytest.raises(ValueError, match="every registered run"):
        checks.compare_random(base, nulls[:1], 2)


def test_runoff_incomplete_is_not_comparable():
    engine = dict(unfinished=dict(open=[], pending=["SOL"], broker_positions={}), broker_cash_match=True)
    assert checks.complete(engine) is False


def test_missing_or_failed_lifecycle_deadline_evidence_is_not_comparable():
    engine = dict(unfinished=dict(open=[], pending=[], broker_positions={}), broker_cash_match=True)
    assert checks.complete(engine) is False
    engine["lifecycle_violations"] = [dict(reason="maximum_horizon_exceeded", bars_held=467)]
    assert checks.complete(engine) is False
    engine["lifecycle_violations"] = []
    assert checks.complete(engine) is True


def test_reference_removes_only_order_counter():
    left = dict(trades=[dict(entry_ref=1, net_pnl_usdt=7.)])
    right = dict(trades=[dict(entry_ref=100, net_pnl_usdt=7.)])
    assert checks.lifecycle_semantics(left) == checks.lifecycle_semantics(right)
    right["trades"][0]["net_pnl_usdt"] = 8.
    assert checks.lifecycle_semantics(left) != checks.lifecycle_semantics(right)
