"""Capabilities 7-11: decision cadence, portfolio hypothesis, linked legs,
maker entries and the causal rolling-ridge model feature. Wiring tests only."""
import copy

import numpy as np
import pandas as pd
import pytest

from analysis.pipeline_contracts import canonical_hash
from research.execution.rule_execution import run_raw
from research.strategies.rule_lifecycle_contract import empty_lifecycle
from research.strategies.rule_program import (
    LIFECYCLE_PORTFOLIO_SCHEMA, LIFECYCLE_PROGRAM_SCHEMA, evaluate_program, history_requirement, validate_program,
)
from research.validation.rule_lifecycle_reference import compare_funded_lifecycle
from research.validation.rule_reference import reference_masks
from tests.test_economic_backtrader import profile
from tests.test_rule_program_pipeline import program
from tests.test_rule_signal_lifecycle import basket_market, budget, lifecycle, market, staged


def v3(side="LONG", **entry):
    selected = program(side)
    selected.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={}, lifecycle=empty_lifecycle())
    selected["entry"].update(entry)
    return selected


# ---- 7: decision cadence ------------------------------------------------------

def test_entries_are_decided_only_on_the_cadence_grid():
    raw, marks, clocks = market(n=30)
    selected = v3(decision_cadence_hours=4)
    selected["exit"]["horizon_bars"] = 4
    validate_program(selected)
    decided = evaluate_program(selected, raw["SOL"])
    oracle, _ = reference_masks(selected, raw["SOL"])
    np.testing.assert_array_equal(decided.setup, oracle)
    assert all((stamp.hour + 1) % 4 == 0 for stamp in raw["SOL"].index[decided.setup])
    assert (decided.reason == "outside_decision_cadence").any()
    result, _, _ = run_raw(selected, raw, clocks, marks, [], profile())
    assert result["trades"] and all(pd.Timestamp(r["entry_time"]).hour % 4 == 0 for r in result["trades"])


@pytest.mark.parametrize("cadence", [5, 0, 48, 4.0])
def test_unsupported_cadences_fail_closed(cadence):
    with pytest.raises(ValueError):
        validate_program(v3(decision_cadence_hours=cadence))


def test_cadence_is_a_v3_capability_only():
    selected = program()
    selected["entry"]["decision_cadence_hours"] = 4
    with pytest.raises(ValueError):
        validate_program(selected)


def test_portfolio_components_keep_their_own_cadence_grid():
    from tests.test_rule_mixed_portfolio import mixed_program
    raw, marks, clocks, settings = basket_market(n=30)
    selected = mixed_program()
    selected.update(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, context={}, lifecycle=empty_lifecycle())
    for component, cadence in zip(selected["components"], (4, None, 2)):
        child = component["program"]
        child.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={}, lifecycle=empty_lifecycle())
        if cadence:
            child["entry"]["decision_cadence_hours"] = cadence
        component["program_hash"] = canonical_hash(child)
    validate_program(selected)
    result, _, _ = run_raw(selected, raw, clocks, marks, [], settings)
    compared = compare_funded_lifecycle(selected, raw, clocks, result, settings)
    assert compared["mismatches"] == 0, compared
    grids = {"sol_long": 4, "eth_short": 1, "btc_long": 2}
    assert {r["component_id"] for r in result["trades"]} == set(grids)
    assert all(pd.Timestamp(r["entry_time"]).hour % grids[r["component_id"]] == 0 for r in result["trades"])
    shared = copy.deepcopy(selected)
    shared["entry"]["decision_cadence_hours"] = 4  # the wallet has no decision grid of its own
    with pytest.raises(ValueError):
        validate_program(shared)


# ---- 8: portfolio-level hypothesis ---------------------------------------------

def test_portfolio_hypothesis_is_one_test_with_component_attribution():
    from research.validation.portfolio_hypothesis import portfolio_hypothesis
    rng = np.random.default_rng(7)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    trades = []
    for day in range(90):
        for owner, drift in (("trend", .4), ("carry", .1)):
            when = start + pd.Timedelta(days=day, hours=12)
            trades.append(dict(component_id=owner, outcome_available_at=when.isoformat(), net_pnl_usdt=float(rng.normal(drift, 1.))))
    stats = portfolio_hypothesis(dict(trades=trades), initial_equity=1000., start=start, end=start + pd.Timedelta(days=89))
    assert stats["hypotheses"] == 1 and stats["days"] == 90 and stats["status"] == "DIAGNOSTIC_NOT_GATE"
    assert stats["net_pnl_usdt"] == pytest.approx(sum(t["net_pnl_usdt"] for t in trades))
    assert stats["component_net_pnl_usdt"]["trend"] + stats["component_net_pnl_usdt"]["carry"] == pytest.approx(stats["net_pnl_usdt"])
    assert set(stats["component_daily_pnl_correlation"]) == {"trend", "carry"}
    assert 0 <= stats["probabilistic_sharpe"] <= 1 and stats["t_stat"] == pytest.approx(stats["daily_sharpe"] * np.sqrt(90))
    short = portfolio_hypothesis(dict(trades=trades[:4]), initial_equity=1000., start=start, end=start + pd.Timedelta(days=1))
    assert short["status"] == "INSUFFICIENT_DATA"


# ---- 9: linked legs ---------------------------------------------------------------

def pair_portfolio(budgets=None):
    from tests.test_rule_mixed_portfolio import mixed_program
    selected = mixed_program()
    selected.update(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, context={}, lifecycle=empty_lifecycle())
    for i, component in enumerate(selected["components"]):
        child = component["program"]
        link = dict(schema_version="linked_legs_v1", group="sol_eth") if i < 2 else None
        child.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA, context={},
                     lifecycle=lifecycle(exit_rule=None, continuation=False, budget=(budgets or {}).get(i)) | {"link_group": link}
                     if link or (budgets or {}).get(i) else empty_lifecycle())
        component["program_hash"] = canonical_hash(child)
    validate_program(selected)
    return selected


def run_pair(selected, raw, marks, clocks, settings, t):
    result, _, _ = run_raw(selected, raw, clocks, marks, [], settings, signal_end=t[2])
    compared = compare_funded_lifecycle(selected, raw, clocks, result, settings)
    assert compared["mismatches"] == 0, compared
    return result


def test_linked_legs_enter_together_and_a_rejected_leg_cancels_the_group():
    raw, marks, clocks, settings = basket_market(n=12)
    t = raw["SOL"].index
    together = run_pair(pair_portfolio(), raw, marks, clocks, settings, t)
    first = {r["symbol"]: r["entry_time"] for r in together["trades"]}
    assert first["SOL"] == first["ETH"]
    rejected = run_pair(pair_portfolio(budgets={1: budget(gross=20.)}), raw, marks, clocks, settings, t)
    assert {r["symbol"] for r in rejected["trades"]} == {"BTC"}
    reasons = {e.get("reason") for e in rejected["events"]}
    assert {"component_risk_budget", "linked_leg_rejected"} <= reasons


def test_a_stopped_leg_closes_its_sibling_at_the_next_open():
    raw, marks, clocks, settings = basket_market(n=12)
    t = raw["SOL"].index
    for frame in (raw["SOL"], marks["SOL"]):
        frame.loc[t[2], "low"] = 97.  # below SOL's 2% stop (98)
    result = run_pair(pair_portfolio(), raw, marks, clocks, settings, t)
    rows = {r["symbol"]: r for r in result["trades"]}
    assert rows["SOL"]["exit_reason"] == "PROTECTIVE_MARK_STOP"
    assert rows["ETH"]["exit_reason"] == "LINKED_EXIT"
    assert pd.Timestamp(rows["ETH"]["exit_time"]) == pd.Timestamp(rows["SOL"]["outcome_available_at"])


def test_linked_groups_need_two_single_symbol_legs():
    selected = pair_portfolio()
    child = selected["components"][1]["program"]
    child["lifecycle"]["link_group"] = None
    selected["components"][1]["program_hash"] = canonical_hash(child)
    with pytest.raises(ValueError):
        validate_program(selected)


# ---- 10: maker entries ----------------------------------------------------------

BELOW_90 = {"left": {"field": "close"}, "op": "lt", "right": {"value": 90}}


def maker(offset=10., ttl=2, fee=2.):
    return dict(schema_version="maker_limit_entry_v1", offset_bps=offset, ttl_bars=ttl, maker_fee_bps_per_side=fee)


def maker_program(**kw):
    selected = staged(exit_rule=None, continuation=False)
    selected["lifecycle"]["maker_entry"] = maker(**kw)
    selected["exit"]["horizon_bars"] = 4
    return selected


def test_maker_entry_fills_at_its_limit_and_pays_the_maker_fee():
    raw, marks, clocks = market(n=12)
    selected = maker_program()
    result, _, _ = run_raw(selected, raw, clocks, marks, [], profile(), signal_end=raw["SOL"].index[2])
    row = result["trades"][0]
    assert row["maker_entry"] and row["entry_price"] == pytest.approx(99.9)
    assert row["entry_cost_usdt"] == pytest.approx(row["quantity"] * 99.9 * 2 / 10000)
    assert row["stop_price"] == pytest.approx(99.9 * .98)
    assert result["broker_cash_match"] is True  # maker refund reconciles with the ledger
    compared = compare_funded_lifecycle(selected, raw, clocks, result, profile())
    assert compared["mismatches"] == 0 and compared["compared_maker_entries"] >= 1, compared


def test_a_maker_entry_filled_on_a_later_bar_starts_its_horizon_at_the_fill():
    raw, marks, clocks = market(n=14)
    t = raw["SOL"].index
    for frame in (raw["SOL"], marks["SOL"]):
        frame.loc[t[1], "low"] = 99.95  # above the 99.9 limit: the order rests through the first bar
    selected = staged(exit_rule=BELOW_90, continuation=True, max_horizon=8)
    selected["lifecycle"]["maker_entry"] = maker()
    selected["exit"]["horizon_bars"] = 4
    result, _, _ = run_raw(selected, raw, clocks, marks, [], profile())
    row = result["trades"][0]
    assert row["maker_entry"] and row["entry_time"] == t[2].isoformat()
    assert row["bars_held"] == 8 and pd.Timestamp(row["exit_time"]) == t[2] + pd.Timedelta(hours=8)
    first = min(pd.Timestamp(d["decision_at"]) for d in result["signal_exit_decisions"] if d["entry_time"] == row["entry_time"])
    assert first == t[3]  # the first exit decision is at the fill bar's close, at age 1
    compared = compare_funded_lifecycle(selected, raw, clocks, result, profile())
    assert compared["mismatches"] == 0, compared


def test_unfilled_maker_entry_expires_without_a_position():
    raw, marks, clocks = market(n=12)
    result, _, _ = run_raw(maker_program(offset=200.), raw, clocks, marks, [], profile())  # limit 98 < every low (99)
    assert result["trades"] == [] and not result["unfinished"]["open"]


def test_maker_ttl_must_end_before_the_horizon():
    with pytest.raises(ValueError):
        validate_program(maker_program(ttl=4))


# ---- 11: causal rolling ridge model ------------------------------------------------

def random_walk(n=160, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .01, n)))
    return close


RIDGE = dict(op="rolling_ridge", inputs=[dict(op="pct_change", arg=dict(field="close"), bars=1)], target=dict(field="close"),
             horizon_bars=3, train_bars=40, refit_bars=6, min_train=20, ridge=.01)


def ridge_both(close):
    from research.strategies.rule_primitives import rolling_ridge
    from research.validation.rule_primitives_reference import reference_ridge
    ret = np.r_[np.nan, close[1:] / close[:-1] - 1]
    production = rolling_ridge(ret[:, None], close, horizon=3, train=40, refit=6, min_train=20, ridge=.01)
    reference = reference_ridge(RIDGE, lambda node: ret if "op" in node else close)
    return production, reference


def test_ridge_matches_its_independent_reference():
    production, reference = ridge_both(random_walk())
    assert np.isfinite(production).sum() > 50
    np.testing.assert_allclose(production, reference, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_ridge_never_uses_unclosed_labels():
    close = random_walk()
    base, _ = ridge_both(close)
    for cut in (60, 100, 140):
        changed = close.copy()
        changed[cut + 1:] *= 1.5  # rewrite the future after bar `cut`
        after, _ = ridge_both(changed)
        np.testing.assert_array_equal(after[:cut + 1], base[:cut + 1])


def test_ridge_is_a_validated_anchored_program_feature():
    selected = v3()
    selected["features"]["forecast"] = copy.deepcopy(RIDGE)
    selected["setup"] = dict(left=dict(feature="forecast"), op="gt", right=dict(value=0))
    validate_program(selected)
    assert history_requirement(selected) is None
    bad = copy.deepcopy(selected)
    bad["features"]["forecast"]["min_train"] = 1
    with pytest.raises(ValueError):
        validate_program(bad)


def test_wallet_limits_count_a_resting_maker_order_from_when_it_was_placed():
    from tests.test_rule_signal_lifecycle import exposure, limited_portfolio, run
    raw, marks, clocks, settings = basket_market(n=12)
    t = raw["SOL"].index
    selected = limited_portfolio(("LONG", "LONG", "LONG"), exposure=exposure(100.))
    sol = selected["components"][0]
    sol["program"]["lifecycle"] = dict(lifecycle(exit_rule=None, continuation=False), maker_entry=maker())
    sol["program_hash"] = canonical_hash(sol["program"])
    validate_program(selected)
    for frame in (raw["SOL"], marks["SOL"]):
        frame.loc[t[1], "low"] = 99.95  # SOL's limit rests through the bar where ETH and BTC enter
    result, _ = run(selected, raw, marks, clocks, settings=settings, signal_end=t[2])  # run() asserts zero oracle mismatches
    rows = {r["symbol"]: r for r in result["trades"] if r["entry_time"] <= t[2].isoformat()}
    assert rows["SOL"]["maker_entry"] and rows["SOL"]["entry_time"] == t[2].isoformat()
    assert rows["SOL"]["limit_snapshot_at"] == t[1].isoformat() == rows["ETH"]["entry_time"]
    # ETH's net exposure already includes the resting SOL order placed at the same open.
    assert rows["ETH"]["net_exposure_pct"] > rows["SOL"]["net_exposure_pct"]


def test_a_leg_exiting_at_the_open_adds_no_stop_distance_to_its_owner_budget():
    from tests.test_rule_signal_lifecycle import run
    raw, marks, clocks, settings = basket_market(n=14)
    for table in (raw, marks, clocks):
        table.pop("BTC")
    settings.update(symbol_priority=["SOL", "ETH"], max_positions=2)
    t = raw["SOL"].index
    raw["ETH"].loc[t[0]:t[2], ["low", "close"]] = [97., 98.]  # ETH's rule (close > 99) first fires at t[3] -> enters at SOL's exit open t[4]
    child = v3()
    child["lifecycle"] = dict(lifecycle(exit_rule=None, continuation=False, budget=budget()))
    from tests.test_rule_mixed_portfolio import mixed_program
    selected = mixed_program()
    selected.update(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, context={}, lifecycle=empty_lifecycle())
    selected["components"] = [dict(component_id="both", candidate_id="SYNTHETIC_BOTH", candidate_version="v1", symbols=["SOL", "ETH"],
                                   program=child, program_hash=canonical_hash(child))]
    selected["component_priority"] = ["both"]
    validate_program(selected)
    result, _ = run(selected, raw, marks, clocks, settings=settings)  # run() asserts zero oracle mismatches
    first_sol = min((r for r in result["trades"] if r["symbol"] == "SOL"), key=lambda r: r["entry_time"])
    eth = next(r for r in result["trades"] if r["symbol"] == "ETH")
    assert first_sol["exit_time"] == eth["entry_time"] == t[4].isoformat()


def test_same_open_market_entries_are_reserved_at_the_open_not_the_future_close():
    from tests.test_rule_signal_lifecycle import exposure, limited_portfolio, run
    raw, marks, clocks, settings = basket_market(n=12)
    t = raw["SOL"].index
    for frame in (raw["SOL"], marks["SOL"]):
        frame.loc[t[1], ["high", "close"]] = [111., 110.]  # SOL (first priority) closes far above its entry open
    selected = limited_portfolio(("LONG", "LONG", "LONG"), exposure=exposure(100.))
    result, _ = run(selected, raw, marks, clocks, settings=settings, signal_end=t[2])  # run() asserts zero oracle mismatches
    rows = {r["symbol"]: r for r in result["trades"] if r["entry_time"] == t[1].isoformat()}
    sol, eth = rows["SOL"], rows["ETH"]
    # ETH's net exposure counts SOL's same-open order at the 100 open, never the unknown 110 close.
    expected = 100 * (sol["size"] * 100. + eth["size"] * eth["entry_price"]) / eth["limit_equity_usdt"]
    assert eth["net_exposure_pct"] == pytest.approx(expected)
