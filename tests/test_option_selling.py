import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import option_selling as o  # noqa: E402

EXP = pd.Timestamp("2024-06-14 08:00", tz="UTC")


def trades():
    rows = [
        ("2024-06-07 08:10", "BTC-14JUN24-70000-C", 0.020, 50.0, 70000.0),
        ("2024-06-07 09:50", "BTC-14JUN24-70000-C", 0.021, 51.0, 70100.0),
        ("2024-06-07 09:00", "BTC-14JUN24-70000-P", 0.019, 52.0, 70000.0),
        ("2024-06-07 09:00", "BTC-14JUN24-75000-C", 0.004, 55.0, 70000.0),
        ("2024-06-07 09:00", "BTC-14JUN24-65000-P", 0.003, 58.0, 70000.0),
        ("2024-06-07 09:00", "BTC-21JUN24-70000-C", 0.030, 50.0, 70000.0),
    ]
    return pd.DataFrame(rows, columns=["timestamp", "instrument_name", "mark_price", "iv", "index_price"]).assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))


def test_last_marks_uses_the_last_trade_and_the_expiry():
    m = o.last_marks(trades(), EXP)
    assert set(m) == {("C", 70000.0), ("P", 70000.0), ("C", 75000.0), ("P", 65000.0)}
    assert abs(m[("C", 70000.0)][0] - 0.021 * 70100.0) < 1e-9 and m[("C", 70000.0)][1] == 51.0


def test_pick_straddle_and_strangle():
    m = o.last_marks(trades(), EXP)
    assert o.pick(m, 70300.0, "SHORT_STRADDLE") == (70000.0, 70000.0)
    assert o.pick(m, 70000.0, "SHORT_STRANGLE") == (75000.0, 65000.0)
    assert o.pick({("C", 1.0): (1, 1)}, 1.0, "SHORT_STRADDLE") is None


def test_costs_and_payoff():
    assert o.option_cost(1000.0, 70000.0, 0.03) == 70000.0 * 0.0003 + 30.0
    assert o.option_cost(100.0, 70000.0, 0.0) == 12.5  # fee capped at 12.5 % of the price
    assert o.payoff("C", 100.0, 110.0) == 10.0 and o.payoff("P", 100.0, 110.0) == 0.0 and o.payoff("P", 100.0, 90.0) == 10.0
    assert o.settle_cost(0.0, 100.0) == 0.0 and o.settle_cost(1000.0, 70000.0) == 70000.0 * 0.00015


def test_week_result_hand_value():
    m = {("C", 100.0): (5.0, 50.0), ("P", 100.0): (4.0, 50.0)}
    r = o.week_result(m, 100.0, 103.0, "SHORT_STRADDLE", spread=0.0)
    fee = min(0.0003 * 100, 0.125 * 5) + min(0.0003 * 100, 0.125 * 4)
    settle = min(0.00015 * 103, 0.125 * 3)
    assert abs(r["net"] - (9.0 - 3.0 - fee - settle) / 100) < 1e-12 and r["hedge"] == 0.0


def test_straddle_delta_limits():
    assert abs(o.straddle_delta(100, 100, 0.5, 7 / 365)) < 0.05
    assert o.straddle_delta(200, 100, 0.5, 7 / 365) > 0.99
    assert o.straddle_delta(50, 100, 0.5, 7 / 365) < -0.99
    assert o.straddle_delta(101, 100, 0.5, 0) == 1.0


def test_hedge_pnl_deep_in_the_money_tracks_the_move():
    path = np.linspace(200.0, 220.0, 49)
    p = o.hedge_pnl(path, 100.0, 0.5, 2 / 365, step_hours=24, cost=0.0)
    assert abs(p - 20.0) < 1e-6  # delta ~ +1: the hedge earns the whole move, which the short call loses


def test_hedge_pnl_pays_costs_on_entry_and_exit():
    path = np.full(25, 200.0)
    assert abs(o.hedge_pnl(path, 100.0, 0.5, 1 / 365, step_hours=24, cost=0.001) + 2 * 200.0 * 0.001 * 1.0) < 1e-6


GOOD = dict(n=40, mean_net=0.001, p=0.05, q=0.1, period_means=dict(half1=0.0, half2=0.001, test=0.001), mean_stress=0.0005, coin_means=dict(BTC=0.001, ETH=0.0))


def test_decide():
    assert o.decide(**GOOD)[0] == "PAPER-IZLEME"


@pytest.mark.parametrize("k,v", [("n", 29), ("p", 0.2), ("q", 0.3), ("mean_stress", 0.0), ("coin_means", dict(BTC=0.001, ETH=-0.0001)), ("period_means", dict(half1=None, half2=0.0, test=0.0))])
def test_decide_rejects(k, v):
    assert o.decide(**dict(GOOD, **{k: v}))[0] == "RED"
