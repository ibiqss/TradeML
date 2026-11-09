import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import carry_sim as cs  # noqa: E402
import exit_sim as x  # noqa: E402
import forward_monitor as fm  # noqa: E402


def a(*v):
    return np.array(v, float)


def test_time_exit_when_nothing_triggers():
    assert x.exit_path(a(100, 101), a(101, 102), a(99.5, 100), a(101, 101.5), 100.0, 1, stop=0.05, take=0.05) == (1, 101.5, "TIME")


def test_stop_fills_at_level_and_at_gap():
    assert x.exit_path(a(100), a(100), a(90), a(92), 100.0, 1, stop=0.05)[1:] == (95.0, "STOP")
    assert x.exit_path(a(90), a(91), a(89), a(90), 100.0, 1, stop=0.05)[1:] == (90.0, "STOP")


def test_short_stop_and_take():
    assert x.exit_path(a(100), a(110), a(99), a(105), 100.0, -1, stop=0.05)[1:] == (105.0, "STOP")
    assert x.exit_path(a(100), a(100), a(90), a(92), 100.0, -1, take=0.05)[1:] == (95.0, "TAKE")


def test_stop_comes_first_when_both_hit_in_one_bar():
    assert x.exit_path(a(100), a(110), a(90), a(100), 100.0, 1, stop=0.05, take=0.05)[2] == "STOP"


def test_take_profit_gets_a_better_open():
    assert x.exit_path(a(110), a(111), a(109), a(110), 100.0, 1, take=0.05)[1:] == (110.0, "TAKE")


def test_trailing_stop_moves_only_after_a_close():
    r = x.exit_path(a(100, 110, 106), a(101, 111, 107), a(99.5, 100, 103), a(110, 106, 104), 100.0, 1, trail=0.05)
    assert r == (1, 104.5, "STOP")  # close 110 in bar 0 sets 104.5; bar 1 trades through it


def test_trailing_stop_is_not_hit_in_the_bar_that_set_the_peak():
    assert x.exit_path(a(100), a(120), a(100), a(120), 100.0, 1, trail=0.05)[2] == "TIME"


def test_bar_returns_compound_to_the_exit_price():
    c = a(101, 103, 90)
    r = x.bar_returns(c, 100.0, 1, 2, 95.0)
    assert len(r) == 3 and abs(np.prod(1 + r) - 0.95) < 1e-12
    r2 = x.bar_returns(c, 100.0, -1, 0, 102.0)
    assert len(r2) == 1 and abs(r2[0] + 0.02) < 1e-12


def test_distances_and_cost():
    assert x.distances(x.Exits(stop_sigma=2.0), 0.03) == (0.06, None, None)
    assert x.exit_cost("TAKE", 0.0002, 0.0005) == 0.0002
    assert x.exit_cost("STOP", 0.0002, 0.0005) == 0.0005 + x.STOP_SLIP


HOURS = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")


def test_carry_pays_funding_and_costs_on_equity():
    s = pd.Series(100.0, index=HOURS)
    f = pd.Series(0.001, index=HOURS)
    pos = pd.Series([1.0, 1.0, 1.0, 0.0, 0.0], index=HOURS)
    net, carry, basis, cost = cs.carry_hourly(s, s, f, pos, spot_fee=0.001, perp_fee=0.0005, leverage=3.0)
    k = 0.75
    assert abs(carry.sum() - 3 * 0.001 * k) < 1e-12 and basis.abs().sum() == 0
    assert abs(cost.sum() - 2 * 0.0015 * k) < 1e-12
    assert abs(net.sum() - (carry.sum() - cost.sum())) < 1e-12


def test_carry_basis_widening_loses_on_the_short_perp():
    s = pd.Series([100.0, 100.0], index=HOURS[:2])
    p = pd.Series([100.0, 101.0], index=HOURS[:2])
    _, _, basis, _ = cs.carry_hourly(s, p, pd.Series(0.0, index=HOURS[:2]), pd.Series(1.0, index=HOURS[:2]), leverage=3.0)
    assert abs(basis.iloc[1] + 0.01 * 0.75) < 1e-12


def test_carry_position_limits_and_breakeven():
    with pytest.raises(ValueError):
        cs.position_from_daily(pd.Series([1.5], index=HOURS[:1]), HOURS)
    assert abs(cs.turnover_breakeven_days(0.365, 0.001, 0.0005) - 3.0) < 1e-12
    assert cs.turnover_breakeven_days(0.0) == float("inf")


def bt():
    return pd.Series(np.random.default_rng(1).normal(0.002, 0.02, 1200))


def test_forward_too_short():
    assert fm.compare(bt(), pd.Series([0.01] * 5))["status"] == "TOO_SHORT"


def test_forward_consistent_record():
    r = fm.compare(bt(), bt().iloc[:90], draws=800)
    assert r["status"] == "CONSISTENT" and 0.05 < r["percentile_total"] < 1


def test_forward_failing_record_triggers_review():
    f = pd.Series(np.random.default_rng(3).normal(-0.02, 0.02, 90))
    r = fm.compare(bt(), f, draws=800)
    assert r["status"] == "REVIEW" and "RETURN_BELOW_BACKTEST" in r["triggers"] and "CUSUM_ALARM" in r["triggers"]


def test_cusum_lower_hand_values():
    assert fm.cusum_lower([-1.5, -1.5, 3.0], k=0.5).tolist() == [1.0, 2.0, 0.0]


def test_block_paths_shape_and_values():
    p = fm.block_paths([1.0, 2.0, 3.0], 5, 7, np.random.default_rng(1))
    assert p.shape == (7, 5) and set(np.unique(p)) <= {1.0, 2.0, 3.0}


def test_load_forward_from_paper_json(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps(dict(legs=dict(F={"200": dict(days=[dict(time="2026-10-14", net_pct=1.5)])}))), encoding="utf-8")
    assert fm.load_forward(p, "legs.F.200.days").iloc[0] == 0.015
