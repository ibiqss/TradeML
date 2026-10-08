"""Synthetic shared-engine compatibility, not a registered CORE market run.

Compare new lifecycle primitives with the preserved funded engine's actual
orders/funding/stops/closed outcomes. Do not interpret this as v8 admission.
"""
import json

import pandas as pd
import numpy as np
import pytest

from research.execution.economic_backtrader import run_economic_engine
from research.execution.rule_lifecycle import ClosedLossPause, checkpoint_decision
from research.validation.rule_lifecycle_reference import reference_loss_pause
from tests.test_economic_backtrader import inputs, profile
from tests.test_rule_lifecycle import checkpoint, policy


def execute(frames, marks, *, horizon=48, extensions=None, pause=False, events=()):
    return run_economic_engine(frames, marks, list(events), profile(), side="LONG", delay=0,
        horizon=horizon, extensions=extensions, loss_pause=pause, legacy_reservations=False,
        exit_mode="next_open", cost_bps=20.)


@pytest.mark.parametrize("feature,value,extends", [
    ("oi6", .0010801461861917883, True),
    ("oi6", float(np.nextafter(.0010801461861917883, -np.inf)), False),
    ("shock", .7290683712425301, True),
    ("shock", float(np.nextafter(.7290683712425301, -np.inf)), False),
])
def test_real_h48_to_h96_engine_matches_independent_checkpoint_boundary(feature, value, extends):
    frames, marks = inputs(104)
    frame = frames["SOL"]
    frame["oi6"], frame["shock"] = .002, 1.
    frame.loc[frame.index[48], feature] = value
    selected = checkpoint()
    old = dict(SOL=dict(horizon=96, conditions=[dict(feature=c["feature"] if c["feature"] != "position_return_bps" else "close_ret_bps",
        operator=c["op"], threshold=c["threshold"]) for c in selected["conditions"]]))
    event = dict(symbol="SOL", timestamp=frame.index[50], funding_rate=.001, mark_price=100.)
    result = execute(frames, marks, extensions=old, events=[event])
    assert len(result["trades"]) == 1
    row = result["trades"][0]
    when = frame.index[48] + pd.Timedelta(3600, unit="s")
    measurements = {name: dict(value=float(frame.loc[frame.index[48], name]), available_at=when.isoformat())
                    for name in ("oi6", "shock")}
    measurements["position_return_bps"] = dict(value=(float(frame.close.iloc[48])/row["entry_price"]-1)*10000,
                                               available_at=when.isoformat())
    decision = checkpoint_decision(selected, base_horizon=48, age=48, decision_at=when.isoformat(), measurements=measurements)
    assert (decision["status"] == "EXTENDED") == extends
    assert row["bars_held"] == decision["horizon_bars"]
    assert row["exit_time"] == frame.index[97 if extends else 49].isoformat()
    assert row["exit_reason"] == ("MAX_TIME_EXTENDED" if extends else "MAX_TIME")
    assert row["funding_pnl_usdt"] == pytest.approx(-.05 if extends else 0)
    assert result["final_cash_usdt"] == pytest.approx(200+row["net_pnl_usdt"])
    assert not any(result["unfinished"].values())
    assert len(result["decisions"]) == len(frame)


def test_actual_closed_cash_net_outcomes_drive_pause_not_future_trade_rows():
    frames, marks = inputs(145)
    frame = frames["SOL"]
    frame["setup"] = 1
    frame.loc[frame.index[-5:], "setup"] = 0
    events = [dict(symbol="SOL", timestamp=frame.index[i]+pd.Timedelta(1, unit="ms"),
                   funding_rate=.001, mark_price=100.) for i in range(2, 145, 8)]
    result = execute(frames, marks, horizon=3, pause=True, events=events)
    assert len(result["trades"]) >= 4
    assert all(row["gross_return_bps"] == 0 and row["net_return_bps"] < 0 for row in result["trades"])
    assert result["risk_breaches"] == []
    closed = [dict(trade_id=f"{row['symbol']}:{row['entry_time']}", net_return_bps=row["net_return_bps"],
                   outcome_available_at=row["outcome_available_at"], observed_at=row["outcome_available_at"])
              for row in result["trades"]]
    closed.sort(key=lambda event: pd.Timestamp(event["observed_at"]))
    decisions = result["decisions"]
    oracle = reference_loss_pause(policy(), closed, [row["decision_at"] for row in decisions])
    state, cursor = ClosedLossPause(policy()), 0
    pauses, signals = 0, 0
    for row, expected in zip(decisions, oracle):
        while cursor < len(closed) and pd.Timestamp(closed[cursor]["observed_at"]) <= pd.Timestamp(row["decision_at"]):
            state.record(**closed[cursor])
            cursor += 1
        blocked = state.blocked(row["decision_at"])
        assert blocked == expected["blocked"]
        if row["reason"] == "loss_pause":
            assert blocked
            pauses += 1
        if row["decision"] == "SIGNAL":
            assert not blocked
            signals += 1
        state = ClosedLossPause.restore(json.loads(json.dumps(state.snapshot(), allow_nan=False)), expected_policy=policy())
    assert pauses > 0 and signals >= 4
    assert len(decisions) == len(frame)
    assert result["broker_cash_match"] and not any(result["unfinished"].values())


def test_actual_entry_bar_protective_stop_prevents_later_fictitious_extension():
    frames, marks = inputs(104)
    frame = frames["SOL"]
    frame["oi6"], frame["shock"] = .1, 10.
    marks["SOL"].loc[frame.index[1], "low"] = 97
    frame.loc[frame.index[1], "low"] = 94
    selected = checkpoint()
    old = dict(SOL=dict(horizon=96, conditions=[dict(feature="shock", operator="ge", threshold=.7290683712425301)]))
    result = execute(frames, marks, extensions=old, pause=True)
    assert len(result["trades"]) == 1
    row = result["trades"][0]
    assert row["exit_reason"] == "PROTECTIVE_MARK_STOP" and row["exit_price"] == 94
    assert not [event for event in result["events"] if event["event"] == "extension"]
    assert pd.Timestamp(row["outcome_available_at"]) < frame.index[selected["checkpoint_bars"]]
