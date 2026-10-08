"""v2 lifecycle: closed-signal exit and signal continuation (capability 1).

Engine, separate oracle and evidence wiring only; not alpha or admission.
"""
import copy

import pandas as pd
import pytest

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs
from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames, serialize_engine_frames
from research.execution.economic_backtrader import run_economic_engine
from research.execution.rule_execution import engine_config, run_raw
from research.execution.rule_lifecycle import continuation_decision, signal_exit_decision
from research.execution.rule_lifecycle_inputs import ATTR, SINGLE_OWNER
from research.strategies.rule_lifecycle_contract import empty_lifecycle, maximum_horizon
from research.strategies.rule_program import (
    LIFECYCLE_PORTFOLIO_SCHEMA, LIFECYCLE_PROGRAM_SCHEMA, history_requirement, validate_program,
)
from research.validation.rule_lifecycle_reference import compare_funded_lifecycle
from tests.test_economic_backtrader import inputs, profile
from tests.test_rule_program_pipeline import program

EXIT = "closed_signal_exit_v1"
CONTINUE = "closed_signal_continuation_v1"
BELOW_100 = {"left": {"field": "close"}, "op": "lt", "right": {"value": 100}}


def lifecycle(exit_rule=BELOW_100, min_hold=1, max_horizon=9, continuation=True):
    value = dict(empty_lifecycle(), schema_version="registered_rule_lifecycle_v2",
                 signal_exit=None if exit_rule is None else dict(schema_version=EXIT, min_hold_bars=min_hold, condition=copy.deepcopy(exit_rule)),
                 continuation=dict(schema_version=CONTINUE, max_horizon_bars=max_horizon) if continuation else None)
    return value


def staged(horizon=3, mode="open", **kw):
    selected = program()
    selected.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={}, lifecycle=lifecycle(**kw))
    selected["exit"].update(horizon_bars=horizon, mode=mode)
    return selected


def market(n=30, dips=()):
    frames, marks = inputs(n)
    raw = {"SOL": frames["SOL"][["open", "high", "low", "close", "volume"]].copy()}
    t = raw["SOL"].index
    for i in dips:  # close 99.5 keeps the entry rule (close > 99) true and fires close < 100
        raw["SOL"].loc[t[i], ["low", "close"]] = [98.5, 99.5]
        marks["SOL"].loc[t[i], ["low", "close"]] = [98.5, 99.5]
    clocks = {"SOL": pd.Series(t + pd.Timedelta(hours=1), index=t)}
    return raw, marks, clocks


def run(selected, raw, marks, clocks, settings=None, **kw):
    settings = settings or profile()
    result, compiled, _ = run_raw(selected, raw, clocks, marks, [], settings, **kw)
    compared = compare_funded_lifecycle(selected, raw, clocks, result, settings)
    assert compared["mismatches"] == 0, compared
    return result, compiled


def trades(result):
    return [(r["entry_time"][11:16], r["bars_held"], r["exit_reason"]) for r in result["trades"]]


# ---- policies and decisions -------------------------------------------------

@pytest.mark.parametrize("change", ["schema", "hold_above_base", "max_not_above_base", "both_with_checkpoint",
                                    "no_policy", "unknown_field", "portfolio_level"])
def test_invalid_v2_lifecycles_fail_closed(change):
    selected = staged()
    life = selected["lifecycle"]
    if change == "schema": life["signal_exit"]["schema_version"] = "closed_signal_exit_v9"
    elif change == "hold_above_base": life["signal_exit"]["min_hold_bars"] = 4
    elif change == "max_not_above_base": life["continuation"]["max_horizon_bars"] = 3
    elif change == "both_with_checkpoint":
        life["checkpoint_extension"] = dict(schema_version="closed_checkpoint_extension_v1", checkpoint_bars=3,
            horizon_bars=6, conditions=[dict(feature="position_return_bps", op="ge", threshold=0.)])
    elif change == "no_policy": life.update(signal_exit=None, continuation=None)
    elif change == "unknown_field": life["signal_exit"]["condition"] = {"left": {"field": "oi"}, "op": "lt", "right": {"value": 1}}
    else:
        child = staged()
        component = dict(component_id="sol", candidate_id="SYNTHETIC_V2", candidate_version="v2", symbols=["SOL"],
                         program=child, program_hash=canonical_hash(child))
        selected = dict(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, side="MIXED", timeframe="1h", fields=child["fields"],
            context={}, lifecycle=lifecycle(exit_rule=None), entry=child["entry"], exit=child["exit"], components=[component],
            component_priority=["sol"], conflict_policy="registered_component_priority_one_net_position")
    with pytest.raises(ValueError):
        validate_program(selected)


def test_exit_rule_counts_toward_history_and_continuation_toward_runoff():
    selected = staged()
    selected["features"]["slow"] = dict(op="rolling_mean", arg=dict(field="close"), bars=20)
    selected["lifecycle"]["signal_exit"]["condition"] = {"left": {"field": "close"}, "op": "lt", "right": {"feature": "slow"}}
    validate_program(selected)
    assert history_requirement(selected) == 19
    assert maximum_horizon(selected) == 9


def test_decision_statuses_never_exit_or_extend_on_unknown_or_late_signals():
    exit_policy, cont = dict(schema_version=EXIT, min_hold_bars=2), dict(schema_version=CONTINUE, max_horizon_bars=7)
    when = "2026-01-01T05:00:00+00:00"
    env = lambda value, at=when: dict(value=value, available_at=at)
    assert signal_exit_decision(exit_policy, base_horizon=3, age=1, horizon=3, decision_at=when, envelope=env(True))["status"] == "NOT_DUE"
    assert signal_exit_decision(exit_policy, base_horizon=3, age=2, horizon=3, decision_at=when, envelope=env(True))["status"] == "EXIT"
    assert signal_exit_decision(exit_policy, base_horizon=3, age=2, horizon=3, decision_at=when, envelope=env(False))["status"] == "HOLD"
    assert signal_exit_decision(exit_policy, base_horizon=3, age=2, horizon=3, decision_at=when, envelope=env(None))["status"] == "BLOCKED"
    late = env(True, "2026-01-01T05:00:01+00:00")
    assert signal_exit_decision(exit_policy, base_horizon=3, age=2, horizon=3, decision_at=when, envelope=late)["status"] == "BLOCKED"
    assert continuation_decision(cont, base_horizon=3, age=3, horizon=3, decision_at=when, envelope=env(True))["horizon_bars"] == 6
    assert continuation_decision(cont, base_horizon=3, age=6, horizon=6, decision_at=when, envelope=env(True))["horizon_bars"] == 7
    assert continuation_decision(cont, base_horizon=3, age=7, horizon=7, decision_at=when, envelope=env(True))["status"] == "CAPPED"
    assert continuation_decision(cont, base_horizon=3, age=3, horizon=3, decision_at=when, envelope=late)["status"] == "BLOCKED"
    assert continuation_decision(cont, base_horizon=3, age=3, horizon=3, decision_at=when, envelope=env(False))["status"] == "KEPT"
    with pytest.raises(ValueError):
        signal_exit_decision(exit_policy, base_horizon=3, age=2, horizon=3, decision_at=when, envelope=env(1))


# ---- funded engine + separate oracle ----------------------------------------

def test_signal_exit_fills_next_open_releases_reservation_and_continuation_caps():
    raw, marks, clocks = market(dips=(14,))
    result, _ = run(staged(), raw, marks, clocks)
    # 01:00 continues 3 -> 6 -> 9 (cap); 11:00 exits on the 14:00 dip at 15:00;
    # the dip bar's own setup is blocked, the next bar's setup enters at 16:00.
    assert trades(result) == [("01:00", 9, "MAX_TIME_EXTENDED"), ("11:00", 4, "SIGNAL_EXIT"), ("16:00", 9, "MAX_TIME_EXTENDED")]
    exit_row = result["trades"][1]
    assert exit_row["exit_time"].endswith("T15:00:00+00:00")
    assert [d["status"] for d in result["continuation_decisions"][:3]] == ["CONTINUED", "CONTINUED", "CAPPED"]
    assert result["broker_cash_match"] is False and result["lifecycle_violations"] == []


def test_exit_wins_over_continuation_on_the_same_bar():
    raw, marks, clocks = market(dips=(3,))
    result, _ = run(staged(), raw, marks, clocks)
    first = result["trades"][0]
    assert (first["bars_held"], first["exit_reason"]) == (3, "SIGNAL_EXIT")
    assert not any(d["entry_time"] == first["entry_time"] for d in result["continuation_decisions"])


def test_timed_close_mode_still_fills_signal_exits_at_next_open():
    raw, marks, clocks = market(dips=(2,))
    result, _ = run(staged(mode="close", continuation=False), raw, marks, clocks)
    first = result["trades"][0]
    assert first["exit_reason"] == "SIGNAL_EXIT" and first["exit_time"].endswith("T03:00:00+00:00")


def test_minimum_hold_defers_exit_and_late_receipt_blocks_it():
    raw, marks, clocks = market(dips=(1, 4))
    result, _ = run(staged(min_hold=2, continuation=False), raw, marks, clocks)
    assert trades(result)[0] == ("01:00", 3, "MAX_TIME")  # dip at age 1 ignored, age-3 bar not a dip
    raw, marks, clocks = market(dips=(2,))
    clocks["SOL"].iloc[2] += pd.Timedelta(seconds=90)  # beyond the 60s receipt bound
    result, _ = run(staged(continuation=False), raw, marks, clocks)
    blocked = [d for d in result["signal_exit_decisions"] if d["decision_at"].endswith("T03:00:00+00:00")]
    assert blocked and blocked[0]["status"] == "BLOCKED"
    assert result["trades"][0]["exit_reason"] == "MAX_TIME"


@pytest.mark.parametrize("defect", ["remove_exit", "flip_continuation", "bars_held", "reason", "extra_decision", "binding"])
def test_oracle_detects_altered_signal_lifecycle(defect):
    raw, marks, clocks = market(dips=(14,))
    selected = staged()
    result, _ = run(selected, raw, marks, clocks)
    bad = copy.deepcopy(result)
    if defect == "remove_exit": bad["signal_exit_decisions"] = [d for d in bad["signal_exit_decisions"] if d["status"] != "EXIT"]
    elif defect == "flip_continuation": bad["continuation_decisions"][0]["status"] = "KEPT"
    elif defect == "bars_held": bad["trades"][1]["bars_held"] = 5
    elif defect == "reason": bad["trades"][1]["exit_reason"] = "MAX_TIME"
    elif defect == "extra_decision": bad["signal_exit_decisions"].append(dict(bad["signal_exit_decisions"][0], decision_at="2026-01-03T00:00:00+00:00"))
    else: bad["rule_lifecycle"]["signal_exits"][SINGLE_OWNER]["min_hold_bars"] = 2
    assert compare_funded_lifecycle(selected, raw, clocks, bad, profile())["mismatches"] > 0


def test_v2_inputs_are_hashed_codec_safe_and_bound_to_their_contract():
    raw, marks, clocks = market(dips=(14,))
    selected = staged()
    result, compiled = run(selected, raw, marks, clocks)
    restored = deserialize_engine_frames(serialize_engine_frames(compiled))
    assert hash_engine_inputs(restored) == hash_engine_inputs(compiled)
    replay = run_economic_engine(restored, marks, [], profile(), **engine_config(selected, profile()))
    assert replay["signal_exit_decisions"] == result["signal_exit_decisions"]
    assert replay["continuation_decisions"] == result["continuation_decisions"]
    changed = copy.deepcopy(compiled)
    first = next(iter(changed["SOL"].attrs[ATTR]["signal_exit_inputs"][SINGLE_OWNER]))
    changed["SOL"].attrs[ATTR]["signal_exit_inputs"][SINGLE_OWNER][first]["value"] = True
    assert hash_engine_inputs(changed) != hash_engine_inputs(compiled)
    missing = copy.deepcopy(compiled)
    del missing["SOL"].attrs[ATTR]["continuation_inputs"]
    with pytest.raises(ValueError):
        run_economic_engine(missing, marks, [], profile(), **engine_config(selected, profile()))


def test_components_apply_their_own_signal_policies_in_one_wallet():
    from tests.test_rule_multi_position import basket
    from tests.test_rule_mixed_portfolio import mixed_program
    frames, marks, settings, _ = basket(n=40)
    raw = {s: f[["open", "high", "low", "close", "volume"]].copy() for s, f in frames.items()}
    t = raw["SOL"].index
    for s in ("SOL", "ETH"):
        raw[s].loc[t[2], ["low", "close"]] = [98.5, 99.5]
        marks[s].loc[t[2], ["low", "close"]] = [98.5, 99.5]
    clocks = {s: pd.Series(f.index + pd.Timedelta(hours=1), index=f.index) for s, f in raw.items()}
    selected = mixed_program()
    selected.update(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, context={}, lifecycle=empty_lifecycle())
    for i, component in enumerate(selected["components"]):
        child = component["program"]
        child.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={},
                     lifecycle=lifecycle(continuation=False) if i == 0 else empty_lifecycle())
        component["program_hash"] = canonical_hash(child)
    result, _ = run(selected, raw, marks, clocks, settings=settings, signal_end=t[2])
    reasons = {(r["symbol"], r["exit_reason"]) for r in result["trades"]}
    owner = selected["components"][0]["symbols"]
    assert any(reason == "SIGNAL_EXIT" and symbol in owner for symbol, reason in reasons)
    assert all(reason != "SIGNAL_EXIT" for symbol, reason in reasons if symbol not in owner)


def test_signal_lifecycle_runs_with_the_5m_stop_model():
    from research.execution.subbar_stops import MODEL
    raw, marks, clocks = market(dips=(14,))
    index = pd.date_range(raw["SOL"].index[0], periods=len(raw["SOL"]) * 12, freq="5min")
    pairs = {"SOL": {}}
    for kind, hourly in (("trade", raw["SOL"]), ("mark", marks["SOL"])):
        five = pd.DataFrame(index=index, columns=["open", "high", "low", "close"], dtype=float)
        for opened, row in hourly.iterrows():
            block = five.loc[opened: opened + pd.Timedelta(minutes=55)]
            five.loc[block.index] = [row.open, row.open, row.open, row.open]
            five.loc[block.index[0], ["high", "low"]] = [row.high, row.low]
            five.loc[block.index[-1], "close"] = row.close
            five.loc[block.index[-1], ["high", "low"]] = [max(row.open, row.close), min(row.open, row.close)]
        pairs["SOL"][kind] = five
    settings = dict(profile(), stop_fill_model=MODEL)
    selected = staged()
    result, _, _ = run_raw(selected, raw, clocks, marks, [], settings, rules=dict(filters=None, stop_subbars=pairs))
    assert ("11:00", 4, "SIGNAL_EXIT") in trades(result)
    assert compare_funded_lifecycle(selected, raw, clocks, result, settings)["mismatches"] == 0
