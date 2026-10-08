"""Synthetic equation/recipe migration, not a historical strategy trial."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.pipeline_contracts import canonical_hash
from research.features.hourly import _fast_asset_frame_from_frames
from research.features.context import _join_context_from_tables
from research.features.regimes import classify_regimes
from research.features.market_context import join_context, context_summary
from research.strategies.long_core import _choice_masks, _arrays, _apply
from research.strategies.rule_expression_graph import ExpressionGraph
from research.strategies.rule_program import evaluate_program, validate_program, history_requirement
from research.validation.rule_expression_reference import ReferenceExpressions
from research.validation.rule_reference import reference_masks, reference_context_join
from tests.test_market_context_pipeline import source

ROOT = Path(__file__).resolve().parents[1]
IDEAS = ROOT/"analysis/strategy_factory/ideas/long_core_rehabilitation_20261006"
SOURCE = ROOT/"archive/strategy_surface_overflow_20260903/long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json"
GATES = ROOT/"archive/strategy_surface_overflow_20260903/long_50k_loss_gate_combo_search_730d_20260828.json"


def program(symbol):
    return json.loads((IDEAS/(symbol.lower()+"_raw_program_v3.json")).read_text(encoding="utf-8"))


def synthetic_market(n=480):
    rng = np.random.default_rng(691496)
    index = pd.date_range("2025-01-01",periods=n,freq="h",tz="UTC")
    raw,legacy,sources = {},{},{}
    for number,symbol in enumerate(("BTC","ETH","SOL")):
        close = (number+1)*100*np.exp(np.cumsum(rng.normal(.00005,.002,n)))
        if symbol == "SOL": close = 300*(1+np.arange(n)*.0001)
        opened = np.r_[close[0],close[:-1]]
        candle = pd.DataFrame(dict(open=opened,close=close,
            high=np.maximum(opened,close)+rng.uniform(.03,1.2,n),
            low=np.minimum(opened,close)-rng.uniform(.03,1.2,n),
            volume=rng.uniform(1,10,n),delta_ratio=rng.uniform(-.2,.2,n)),index=index)
        agg = pd.DataFrame(index=index)
        agg["agg_trade_quote_volume"] = 10000.
        for threshold in ("10k","50k"):
            agg["agg_large_buy_quote_"+threshold] = rng.uniform(100,3000,n)
            agg["agg_large_sell_quote_"+threshold] = rng.uniform(100,3000,n)
            agg["agg_large_delta_quote_"+threshold] = agg["agg_large_buy_quote_"+threshold]-agg["agg_large_sell_quote_"+threshold]
        # The legacy definition really uses canonical taker delta on these bars.
        agg.loc[index[::29],"agg_trade_quote_volume"] = 0.
        agg.loc[index[::31],"agg_large_delta_quote_10k"] = np.nan
        metric_dates = pd.date_range(index[0],periods=n*12,freq="5min")
        metrics = pd.DataFrame(dict(timestamp=metric_dates,
            sum_open_interest=100+np.arange(n*12)*.001+np.sin(np.arange(n*12)/71)))
        prepared = _fast_asset_frame_from_frames(candle,agg,symbol)
        prepared = _join_context_from_tables(prepared,symbol,metrics_5m=metrics)
        for key,value in classify_regimes(prepared).items(): prepared[key] = value
        legacy[symbol] = prepared
        raw[symbol] = candle
        for column in ("agg_trade_quote_volume","agg_large_delta_quote_10k"):
            sources[("aggtrades_1h",symbol,column)] = source(index+pd.Timedelta(hours=1),agg[column].to_numpy(),proven=False)
        for column in ("close","delta_ratio"):
            sources[("ohlcv_1h",symbol,column)] = source(index+pd.Timedelta(hours=1),candle[column].to_numpy(),proven=False)
        sources[("metrics_5m",symbol,"sum_open_interest")] = source(metric_dates+pd.Timedelta(minutes=5),metrics.sum_open_interest.to_numpy(),proven=False)
    peer = pd.concat({s:f.close.pct_change(24,fill_method=None) for s,f in raw.items()},axis=1).median(axis=1)
    for symbol,value in legacy.items():
        value["peer_basket_return_24"] = peer
        value["relative_strength_24"] = value.return24-peer
    return raw,legacy,sources


@pytest.fixture(scope="module")
def market(): return synthetic_market()


@pytest.mark.parametrize("symbol",["BTC","ETH","SOL"])
def test_preserved_finite_features_match_old_equations_and_separate_scalar(market,symbol):
    raw,legacy,sources = market
    selected = program(symbol)
    clocks = pd.Series(raw[symbol].index+pd.Timedelta(hours=1),index=raw[symbol].index)
    joined = join_context(selected["context"],symbol,raw[symbol],clocks,sources)
    independent = reference_context_join(selected["context"],symbol,raw[symbol],clocks,sources)
    pd.testing.assert_frame_equal(joined,independent)
    graph = ExpressionGraph(selected["features"],joined,selected["fields"])
    oracle = ReferenceExpressions(selected["features"],independent)
    mappings = dict(range48="range_position48",rvol="rvol20",location="close_location",
        ema24="ema24",shock="shock_ratio",atr14="atr14",atr_rank="atr_rank_240",flow="flow_delta",
        peer24="peer_basket_return_24",oi6="oi_pct_6")
    for name in selected["features"]:
        actual = graph.evaluate(dict(feature=name))
        np.testing.assert_allclose(actual,oracle.evaluate(dict(feature=name)),rtol=1e-10,atol=1e-10,equal_nan=True)
        if name in mappings:
            np.testing.assert_allclose(actual,legacy[symbol][mappings[name]],rtol=1e-10,atol=1e-10,equal_nan=True)
    signal,known = reference_masks(selected,independent)
    actual = evaluate_program(selected,joined,observed_available_at=clocks,symbol=symbol)
    np.testing.assert_array_equal(actual.setup,signal)
    np.testing.assert_array_equal(actual.eligible,known)
    # Synthetic provenance is explicitly diagnostic, never PIT evidence.
    assert context_summary({symbol:joined})[symbol]["status"] == "NOT_VALIDATED"


def test_registered_recipe_thresholds_and_warmed_masks_preserve_parent(market):
    raw,legacy,sources = market
    parent = json.loads(SOURCE.read_text(encoding="utf-8"))
    gates = json.loads(GATES.read_text(encoding="utf-8"))
    old = _choice_masks(legacy,parent)
    arrays = _arrays(legacy)
    for gate in gates["results"][0]["gates"]: _apply(old,arrays,gate)
    for symbol in raw:
        selected = program(symbol)
        clocks = pd.Series(raw[symbol].index+pd.Timedelta(hours=1),index=raw[symbol].index)
        joined = join_context(selected["context"],symbol,raw[symbol],clocks,sources)
        actual = evaluate_program(selected,joined,observed_available_at=clocks,symbol=symbol)
        np.testing.assert_array_equal(actual.setup.iloc[253:],old[symbol][253:])
        assert actual.setup.iloc[253:].any(), "warm-mask parity must cover actual positive decisions"
        assert selected["entry"]["latency_bars"] == 4
        assert selected["exit"] == dict(horizon_bars=48,mode="open")
        assert selected["lifecycle"]["loss_pause"] == dict(schema_version="closed_trade_loss_pause_v1",loss_count=2,window_hours=48,pause_hours=48)
        assert history_requirement(selected) is None  # EMA must use the anchored prefix.
    basket = json.loads((IDEAS/"portfolio_raw_program_v3.json").read_text(encoding="utf-8"))
    validate_program(basket)
    assert basket["component_priority"] == ["core-btc","core-eth","core-sol"]
    for c in basket["components"]:
        assert c["program"] == program(c["symbols"][0])
        assert c["program_hash"] == canonical_hash(c["program"])


def test_strict_missing_oi_does_not_restore_legacy_permissive_exclusion(market):
    raw,_,sources = market
    selected = program("BTC")
    sources = copy.deepcopy(sources)
    sources[("metrics_5m","BTC","sum_open_interest")]["value"] = np.nan
    clocks = pd.Series(raw["BTC"].index+pd.Timedelta(hours=1),index=raw["BTC"].index)
    joined = join_context(selected["context"],"BTC",raw["BTC"],clocks,sources)
    actual = evaluate_program(selected,joined,observed_available_at=clocks,symbol="BTC")
    assert not actual.eligible.any() and not actual.setup.any()
    assert actual.reason.eq("required_data_missing_or_stale").all()


def test_single_wallet_costbound_does_not_reject_an_entry_allowed_by_parent_margin():
    from research.execution.economic_backtrader import validate_profile
    p = json.loads((IDEAS/"economic_profile_200_single_costbound_v2.json").read_text())
    validate_profile(p)
    parent = json.loads((ROOT/"analysis/research_protocol/plans/long_risk_wallet_halt_20261002_v3_final/economic_profile.json").read_text())
    for key,value in parent.items():
        if key not in {"schema_version","portfolio_start"}: assert p[key] == value
    notional = p["margin_per_trade_usdt"]*p["leverage"]
    rate = (p["fee_bps_per_side"]+p["slippage_bps_per_side"])/10000
    reserved_loss = notional*(p["stop_fraction"]+2*rate)+p["cost_reserve_usdt"]
    minimum_equity = p["margin_per_trade_usdt"]/(p["max_margin_pct"]/100)
    implied_bound = 100*reserved_loss/minimum_equity
    assert implied_bound == pytest.approx(1.26)
    assert p["max_open_stop_risk_pct"] == pytest.approx(implied_bound)
    assert 100*reserved_loss/p["initial_equity_usdt"] < p["max_open_stop_risk_pct"]
    assert p["max_positions"] == p["max_positions_per_symbol"] == 1


def test_costbound_profile_actually_fills_and_matches_parent_single_position_cash():
    from tests.test_rule_program_pipeline import program as fixed_program,frame
    from research.strategies.rule_lifecycle_contract import empty_lifecycle
    from research.execution.rule_execution import run_raw
    from research.execution.economic_backtrader import run_economic_engine
    old_profile = json.loads((ROOT/"analysis/research_protocol/plans/long_risk_wallet_halt_20261002_v3_final/economic_profile.json").read_text())
    new_profile = json.loads((IDEAS/"economic_profile_200_single_costbound_v2.json").read_text())
    for p in (old_profile,new_profile): p.update(symbol_priority=["SOL"],portfolio_start=None)
    raw = frame(12)
    marks = {"SOL":raw[["open","high","low","close"]]}
    clocks = {"SOL":pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)}
    child = fixed_program()
    child.update(schema_version="tradebotu_rule_program_v3",context={},lifecycle=empty_lifecycle())
    component = dict(component_id="sol",candidate_id="SYNTHETIC_COSTBOUND",candidate_version="v1",
                     symbols=["SOL"],program=child,program_hash=canonical_hash(child))
    basket = {k:copy.deepcopy(child[k]) for k in ("timeframe","fields","context","entry","exit","lifecycle")}
    basket.update(schema_version="tradebotu_rule_portfolio_v3",side="MIXED",components=[component],
        component_priority=["sol"],conflict_policy="registered_component_priority_one_net_position")
    actual,_,_ = run_raw(basket,{"SOL":raw},clocks,marks,[],new_profile,signal_end=raw.index[2])
    old_frame = raw.copy()
    old_frame["setup"] = [1]+[0]*(len(raw)-1)
    old_frame["oi6"] = 0.
    old_frame["shock"] = 0.
    expected = run_economic_engine({"SOL":old_frame},marks,[],old_profile,side="LONG",horizon=3,exit_mode="next_open",extensions=None,loss_pause=False,legacy_reservations=False)
    assert len(actual["trades"]) == len(expected["trades"]) == 1
    assert not actual["risk_breaches"] and not any(actual["unfinished"].values())
    assert actual["final_equity_usdt"] == pytest.approx(expected["final_equity_usdt"])
    for key in ("entry_time","exit_time","entry_price","exit_price","quantity","net_pnl_usdt"):
        assert actual["trades"][0][key] == expected["trades"][0][key]


def test_entry_costbound_is_not_a_nonbinding_full_lifecycle_risk_cap():
    from tests.test_rule_program_pipeline import program as fixed_program,frame
    from research.strategies.rule_lifecycle_contract import empty_lifecycle
    from research.execution.rule_execution import run_raw
    original = json.loads((ROOT/"analysis/research_protocol/plans/long_risk_wallet_halt_20261002_v3_final/economic_profile.json").read_text())
    costbound = json.loads((IDEAS/"economic_profile_200_single_costbound_v2.json").read_text())
    for p in (original,costbound): p.update(symbol_priority=["SOL"],portfolio_start=None)
    raw = frame(12)
    raw.loc[:,["open","high","low","close"]] = [100.,101.,99.,100.]
    raw.loc[raw.index[2]:,["open","high","low","close"]] = [108.,109.,107.,108.]
    marks = {"SOL":raw[["open","high","low","close"]]}
    clocks = {"SOL":pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)}
    child = fixed_program()
    child.update(schema_version="tradebotu_rule_program_v3",context={},lifecycle=empty_lifecycle())
    basket = {key:copy.deepcopy(child[key]) for key in ("timeframe","fields","context","entry","exit","lifecycle")}
    basket.update(schema_version="tradebotu_rule_portfolio_v3",side="MIXED",
        components=[dict(component_id="sol",candidate_id="SYNTHETIC_PROFIT_GIVEBACK",candidate_version="v1",symbols=["SOL"],
            program=child,program_hash=canonical_hash(child))],component_priority=["sol"],
        conflict_policy="registered_component_priority_one_net_position")
    legacy,_,_ = run_raw(basket,{"SOL":raw},clocks,marks,[],original,signal_end=raw.index[2],
        portfolio_wallet_policy="explicit_single_position_v1_compatibility")
    constrained,_,_ = run_raw(basket,{"SOL":raw},clocks,marks,[],costbound,signal_end=raw.index[2])
    assert not legacy["risk_breaches"] and legacy["trades"][0]["exit_reason"] != "WALLET_RISK_HALT"
    assert legacy["trades"][0]["net_pnl_usdt"] > 0
    assert constrained["risk_breaches"][0]["period"] == "open_stop_risk"
    assert constrained["trades"][0]["exit_reason"] == "WALLET_RISK_HALT"
