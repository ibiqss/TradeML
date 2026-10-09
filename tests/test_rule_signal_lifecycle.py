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


def lifecycle(exit_rule=BELOW_100, min_hold=1, max_horizon=9, continuation=True, risk=None):
    value = dict(empty_lifecycle(), schema_version="registered_rule_lifecycle_v2",
                 signal_exit=None if exit_rule is None else dict(schema_version=EXIT, min_hold_bars=min_hold, condition=copy.deepcopy(exit_rule)),
                 continuation=dict(schema_version=CONTINUE, max_horizon_bars=max_horizon) if continuation else None,
                 position_risk=risk)
    return value


def risk(volatility, **kw):
    value = dict(schema_version="closed_volatility_position_risk_v1", volatility=volatility, stop_multiple=2.,
                 min_stop_fraction=.005, max_stop_fraction=.05, risk_per_trade_pct=.5, max_notional_multiple=3.)
    value.update(kw)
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


# ---- capability 2: volatility-scaled stop and risk-budget sizing -------------

def sized(volatility, *, settings=None, dips=(), exit_rule=None, **kw):
    raw, marks, clocks = market(n=12, dips=dips)
    selected = staged(exit_rule=exit_rule, continuation=False, risk=risk(volatility, **kw))
    settings = settings or dict(profile(), max_gross_exposure_pct=100., max_margin_pct=50.)
    result, _ = run(selected, raw, marks, clocks, settings=settings)
    return result


@pytest.mark.parametrize("vol,fraction,notional", [
    (.005, .01, 100.),     # 0.5% of 200 USDT = 1 USDT risk / 1% stop
    (.5, .05, 20.),        # clamped to the maximum stop fraction
    (.0001, .005, 150.),   # minimum stop fraction, notional capped at 3 x 50
])
def test_stop_and_size_follow_volatility_and_risk_budget(vol, fraction, notional):
    result = sized({"value": vol})
    row = result["trades"][0]
    assert row["stop_fraction"] == pytest.approx(fraction)
    assert row["quantity"] * row["entry_price"] == pytest.approx(notional)
    assert row["stop_price"] == pytest.approx(100 * (1 - fraction))
    assert row["risk_budget_usdt"] == pytest.approx(1.) and row["sizing_equity_usdt"] == pytest.approx(200.)
    assert result["lifecycle_violations"] == []


def test_feature_volatility_and_unknown_volatility_blocks_entry():
    flat = {"op": "rolling_std", "arg": {"op": "pct_change", "arg": {"field": "close"}, "bars": 1}, "bars": 3}
    result = sized(flat)  # flat synthetic closes -> zero volatility -> no entry
    assert result["trades"] == []
    assert any(e.get("reason") == "volatility_unavailable" for e in result["events"])


def test_volatility_stop_is_the_live_protective_level():
    raw, marks, clocks = market(n=12)
    t = raw["SOL"].index
    for frame in (raw["SOL"], marks["SOL"]):
        frame.loc[t[3], "low"] = 98.9  # below the 1% stop (99), above the fixed 2% one (98)
    selected = staged(exit_rule=None, continuation=False, risk=risk({"value": .005}))
    settings = dict(profile(), max_gross_exposure_pct=100., max_margin_pct=50.)
    result, _ = run(selected, raw, marks, clocks, settings=settings)
    assert result["trades"][0]["exit_reason"] == "PROTECTIVE_MARK_STOP"
    assert result["trades"][0]["stop_price"] == pytest.approx(99.)


def test_pending_entries_reserve_their_own_stop_distance():
    from tests.test_rule_multi_position import basket
    from tests.test_rule_mixed_portfolio import mixed_program
    frames, marks, settings, _ = basket(n=12)
    settings.update(max_open_stop_risk_pct=2.9, max_gross_exposure_pct=100., max_margin_pct=60.)
    raw = {s: f[["open", "high", "low", "close", "volume"]].copy() for s, f in frames.items()}
    clocks = {s: pd.Series(f.index + pd.Timedelta(hours=1), index=f.index) for s, f in raw.items()}
    selected = mixed_program()
    selected.update(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, context={}, lifecycle=empty_lifecycle())
    for component in selected["components"]:
        child = component["program"]
        child.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={},
                     lifecycle=lifecycle(exit_rule=None, continuation=False, risk=risk({"value": .005}, risk_per_trade_pct=.3)))
        component["program_hash"] = canonical_hash(child)
    t = raw["SOL"].index
    result, _ = run(selected, raw, marks, clocks, settings=settings, signal_end=t[2])
    # Each 60 USDT leg reserves 60 x (1% + 2 x 0.1%) + 1 = 1.72 USDT: three
    # legs = 5.16 <= 5.8 (2.9% of 200). Reserving pending legs with the
    # profile's 2% stop (2.32 each) would reach 6.36 and reject the third.
    assert len(result["trades"]) == 3


@pytest.mark.parametrize("defect", ["stop_fraction", "size", "volatility"])
def test_oracle_recomputes_volatility_sizing(defect):
    raw, marks, clocks = market(n=12)
    selected = staged(exit_rule=None, continuation=False, risk=risk({"value": .005}))
    settings = dict(profile(), max_gross_exposure_pct=100., max_margin_pct=50.)
    result, _ = run(selected, raw, marks, clocks, settings=settings)
    bad = copy.deepcopy(result)
    row = bad["trades"][0]
    if defect == "stop_fraction": row["stop_fraction"] = .02
    elif defect == "size": row["size"] *= 1.5
    else: row["entry_volatility"] = .006
    assert compare_funded_lifecycle(selected, raw, clocks, bad, settings)["mismatches"] > 0


def test_invalid_position_risk_policies_fail_closed():
    for change in (dict(min_stop_fraction=.1, max_stop_fraction=.05), dict(risk_per_trade_pct=0.), dict(stop_multiple=-1.)):
        selected = staged(exit_rule=None, continuation=False, risk=risk({"value": .01}, **change))
        with pytest.raises(ValueError):
            validate_program(selected)
    selected = staged(exit_rule=None, continuation=False, risk=risk({"field": "oi"}))
    with pytest.raises(ValueError):
        validate_program(selected)


# ---- capability 3: per-component holding horizons ----------------------------

def horizon_portfolio(horizons, lifecycles=None):
    from tests.test_rule_mixed_portfolio import mixed_program
    selected = mixed_program()
    selected.update(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, context={}, lifecycle=empty_lifecycle())
    for i, component in enumerate(selected["components"]):
        child = component["program"]
        child.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={},
                     lifecycle=(lifecycles or {}).get(i, empty_lifecycle()))
        child["exit"]["horizon_bars"] = horizons[i]
        component["program_hash"] = canonical_hash(child)
    selected["exit"]["horizon_bars"] = max(horizons)
    return selected


def basket_market(n=30):
    from tests.test_rule_multi_position import basket
    frames, marks, settings, _ = basket(n=n)
    raw = {s: f[["open", "high", "low", "close", "volume"]].copy() for s, f in frames.items()}
    clocks = {s: pd.Series(f.index + pd.Timedelta(hours=1), index=f.index) for s, f in raw.items()}
    return raw, marks, clocks, settings


def test_components_hold_for_their_own_horizons_and_reenter_on_their_own_clock():
    raw, marks, clocks, settings = basket_market()
    selected = horizon_portfolio([3, 6, 9])
    validate_program(selected)
    contract = engine_config(selected, settings)["rule_lifecycle"]
    assert contract["schema_version"] == "rule_engine_lifecycle_contract_v2"
    assert contract["base_horizons"] == {"sol_long": 3, "eth_short": 6, "btc_long": 9}
    result, _ = run(selected, raw, marks, clocks, settings=settings)
    held = {}
    for row in result["trades"]:
        held.setdefault(row["symbol"], []).append(row["bars_held"])
    assert set(held["SOL"]) == {3} and set(held["ETH"]) == {6} and set(held["BTC"]) == {9}
    # Each symbol re-enters right after its own exit, not on a shared clock.
    assert len(held["SOL"]) > len(held["ETH"]) > len(held["BTC"])
    assert all(r["exit_reason"] == "MAX_TIME" for r in result["trades"])


def test_component_policies_use_their_own_base_horizon():
    raw, marks, clocks, settings = basket_market()
    life = lifecycle(exit_rule=None, max_horizon=12)  # continuation of a 6-bar component up to 12
    selected = horizon_portfolio([3, 6, 3], {1: life})
    result, _ = run(selected, raw, marks, clocks, settings=settings)
    eth = [r for r in result["trades"] if r["symbol"] == "ETH"]
    assert eth and all(r["bars_held"] == 12 and r["exit_reason"] == "MAX_TIME_EXTENDED" for r in eth)
    assert [d["horizon_bars"] for d in result["continuation_decisions"][:2]] == [12, 12]


@pytest.mark.parametrize("change", ["portfolio_not_longest", "mode_differs"])
def test_per_component_horizon_contract_fails_closed(change):
    selected = horizon_portfolio([3, 6, 9])
    if change == "portfolio_not_longest":
        selected["exit"]["horizon_bars"] = 6
    else:
        child = selected["components"][1]["program"]
        child["exit"]["mode"] = "close"
        selected["components"][1]["program_hash"] = canonical_hash(child)
    with pytest.raises(ValueError):
        validate_program(selected)


def test_oracle_checks_component_horizons():
    raw, marks, clocks, settings = basket_market()
    selected = horizon_portfolio([3, 6, 9])
    result, _ = run(selected, raw, marks, clocks, settings=settings)
    bad = copy.deepcopy(result)
    bad["rule_lifecycle"]["base_horizons"]["eth_short"] = 9
    assert compare_funded_lifecycle(selected, raw, clocks, bad, settings)["mismatches"] > 0
