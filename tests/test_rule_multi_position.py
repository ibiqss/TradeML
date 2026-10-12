"""Concurrent legs must share one wallet, not sum independent backtests."""
import copy
import json
import sqlite3

import pandas as pd
import pytest

from research.execution.economic_backtrader import (
    PORTFOLIO_PROFILE_SCHEMA, RELEASE_PROFILE_SCHEMA, validate_profile, run_economic_engine,
)
from tests.test_economic_backtrader import inputs, profile
from tests.test_observed_rule_execution import settings, facts


SYMBOLS = ["SOL", "ETH", "BTC"]


def basket(*, observed=False, cap=3, n=16):
    source, mark_source = inputs(n)
    frames = {s:source["SOL"].copy() for s in SYMBOLS}
    marks = {s:mark_source["SOL"].copy() for s in SYMBOLS}
    p = settings() if observed else profile()
    p.update(schema_version=PORTFOLIO_PROFILE_SCHEMA, symbol_priority=list(SYMBOLS), max_positions=cap,
        max_positions_per_symbol=1, max_open_stop_risk_pct=5., max_gross_exposure_pct=80., max_margin_pct=20.)
    rules = None
    if observed:
        single = facts({"SOL":frames["SOL"]})
        rules = {k:{s:copy.deepcopy(single[k]["SOL"]) for s in SYMBOLS} for k in ("filters", "maintenance")}
        rules["capture"] = dict(single["capture"], streams={s:copy.deepcopy(single["capture"]["streams"]["SOL"]) for s in SYMBOLS})
    return frames, marks, p, rules


def run(frames, marks, p, rules=None, *, events=(), side="LONG"):
    return run_economic_engine(frames, marks, list(events), p, exchange_rules=rules, side=side,
        delay=0, horizon=3, extensions=None, loss_pause=False, legacy_reservations=False,
        exit_mode="next_open", cost_bps=20.)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_three_concurrent_legs_one_wallet_and_directional_funding(observed, side):
    frames,marks,p,rules = basket(observed=observed)
    t = frames["SOL"].index[2]+pd.Timedelta(milliseconds=3)
    events = [dict(symbol=s,timestamp=t,funding_rate=.001,mark_price=100.) for s in SYMBOLS]
    r = run(frames,marks,p,rules,events=events,side=side)
    assert {row["symbol"] for row in r["trades"]} == set(SYMBOLS)
    assert max(row["positions"] for row in r["wallet_timeline"]) == 3
    assert len(r["funding_cash_events"]) == 3
    sign = -1 if side == "LONG" else 1
    assert all(sign*row["funding_pnl_usdt"] > 0 for row in r["trades"])
    assert r["final_cash_usdt"] == pytest.approx(200+sum(row["net_pnl_usdt"] for row in r["trades"]))
    assert r["broker_cash_match"] is True
    assert not any(r["unfinished"].values())


@pytest.mark.parametrize("observed", [False, True])
def test_position_cap_reserves_pending_orders_and_uses_registered_priority(observed):
    frames,marks,p,rules = basket(observed=observed,cap=2)
    # Alphabetical ordering would pick BTC; the frozen portfolio chooses SOL/ETH.
    r = run(frames,marks,p,rules)
    assert {row["symbol"] for row in r["trades"]} == {"SOL", "ETH"}
    assert next(row for row in r["decisions"] if row["symbol"] == "BTC")["reason"] == "common_wallet_position_limit"
    reversed_inputs = run(dict(reversed(list(frames.items()))),dict(reversed(list(marks.items()))),p,rules)
    # Backtrader refs are process-local counters, not public strategy identity.
    def normalized(result):
        value = copy.deepcopy(result)
        for row in value["trades"]: row.pop("entry_ref",None)
        return value
    assert normalized(reversed_inputs) == normalized(r)


@pytest.mark.parametrize("field,value", [("max_gross_exposure_pct",30.), ("max_margin_pct",6.), ("max_open_stop_risk_pct",1.2)])
@pytest.mark.parametrize("observed", [False, True])
def test_aggregate_limits_reject_extra_legs_before_cash_reuse(field,value,observed):
    frames,marks,p,rules = basket(observed=observed)
    p[field] = value
    r = run(frames,marks,p,rules)
    assert len(r["trades"]) == 1
    assert r["trades"][0]["symbol"] == "SOL"
    reason = "aggregate_open_stop_risk_limit" if field == "max_open_stop_risk_pct" else "insufficient_wallet_margin_or_exposure"
    assert sum(e.get("reason") == reason for e in r["events"]) == 2


@pytest.mark.parametrize("field,value", [("max_positions",True), ("max_positions",0), ("max_positions",4),
    ("max_positions_per_symbol",2), ("max_open_stop_risk_pct",float("nan")), ("max_open_stop_risk_pct",False)])
def test_v2_profile_rejects_unsupported_or_unbounded_concurrency(field,value):
    _,_,p,_ = basket()
    p[field] = value
    with pytest.raises(ValueError): validate_profile(p)


def test_v1_cannot_smuggle_new_position_fields():
    p = profile()
    p["max_positions"] = 3
    with pytest.raises(ValueError,match="exact versioned fields"): validate_profile(p)


def test_new_release_hash_binds_position_and_aggregate_risk_limits():
    from research.execution.rule_release import create_profile, RuleExecutionProfile
    from tests.test_rule_program_pipeline import program
    _,_,p,_ = basket()
    released = create_profile(p,program(),"three_coin_test_only_v2")
    assert released["schema_version"] == RELEASE_PROFILE_SCHEMA
    assert released["max_positions"] == 3
    assert RuleExecutionProfile(released).to_dict() == released
    changed = dict(released,max_positions=2)
    with pytest.raises(ValueError,match="hash"): validate_profile(changed)
    with pytest.raises(ValueError,match="immutable"): create_profile(released,program(),"rewrapped")


def test_aggregate_cross_wallet_liquidation_is_not_per_leg_maintenance():
    frames,marks,p,rules = basket(observed=True)
    p.update(initial_equity_usdt=100.,margin_per_trade_usdt=15.,leverage=1.,max_gross_exposure_pct=100.,
        max_margin_pct=100.,max_maintenance_utilization_pct=100.,stop_fraction=.01,max_open_stop_risk_pct=100.,
        max_total_drawdown_pct=100.,max_daily_drawdown_pct=100.,max_weekly_drawdown_pct=100.,max_funding_debit_pct=100.)
    for symbol in SYMBOLS:
        rules["maintenance"][symbol][0]["tiers"][0]["maintenance_rate"] = .5
    # Equity after debit remains above any SINGLE leg's maintenance, but
    # below the sum of all three. All legs must receive liquidation exits.
    t = frames["SOL"].index[2]
    events = [dict(symbol="SOL",timestamp=t,funding_rate=5.8,mark_price=100.)]
    r = run(frames,marks,p,rules,events=events)
    assert len(r["trades"]) == 3
    assert all(row["exit_reason"] == "LIQUIDATION" for row in r["trades"])
    assert len(r["execution_realism"]["liquidations"]) == 3
    assert not r["unfinished"]["broker_positions"]
    assert r["final_cash_usdt"] == pytest.approx(100+sum(row["net_pnl_usdt"] for row in r["trades"]))


def test_one_legs_stop_does_not_remove_other_legs_protection():
    frames,marks,p,rules = basket(observed=True)
    t = frames["SOL"].index[2]
    for row in rules["capture"]["streams"]["SOL"]:
        if pd.Timestamp(row["available_at"]) >= t:
            row.update(mark_price=97.,bids=[[96.9,10.]],asks=[[97.1,10.]])
    marks["SOL"].loc[t:,["open","high","low","close"]] = [97.,97.,97.,97.]
    r = run(frames,marks,p,rules)
    reasons = {row["symbol"]:row["exit_reason"] for row in r["trades"]}
    assert reasons == {"SOL":"PROTECTIVE_MARK_STOP","ETH":"MAX_TIME","BTC":"MAX_TIME"}
    assert not r["unfinished"]["broker_positions"]


def test_partial_fills_keep_each_legs_quantity_stop_and_funding_owner():
    frames,marks,p,rules = basket(observed=True)
    for rows in rules["capture"]["streams"].values():
        for row in rows:
            row["asks"][0][1] = row["bids"][0][1] = .125
    t = frames["SOL"].index[1]+pd.Timedelta(milliseconds=3)
    events = [dict(symbol=s,timestamp=t,funding_rate=.001,mark_price=100.) for s in SYMBOLS]
    r = run(frames,marks,p,rules,events=events)
    assert len(r["trades"]) == 3
    for row in r["trades"]:
        assert row["funding_pnl_usdt"] == pytest.approx(-.0125)
        fills = [e for e in r["execution_realism"]["fill_events"] if e["symbol"] == row["symbol"]]
        assert sum(e["quantity"] for e in fills if e["kind"] == "entry") == pytest.approx(row["quantity"])
        assert sum(e["quantity"] for e in fills if e["kind"] == "exit") == pytest.approx(row["quantity"])
    assert not any(r["unfinished"].values())
    assert r["final_cash_usdt"] == pytest.approx(200+sum(row["net_pnl_usdt"] for row in r["trades"]))


def test_shared_wallet_funding_breach_flattens_every_leg_and_blocks_new_entries():
    frames,marks,p,rules = basket(observed=True)
    t = frames["SOL"].index[2]
    for frame in frames.values(): frame.loc[frame.index[6],"setup"] = 1
    r = run(frames,marks,p,rules,events=[dict(symbol="SOL",timestamp=t,funding_rate=.3,mark_price=100.)])
    assert len(r["trades"]) == 3
    assert all(row["exit_reason"] == "WALLET_RISK_HALT" for row in r["trades"])
    assert r["risk_breaches"]
    assert all(row["reason"] == "risk_halt" for row in r["decisions"] if row["bar_open"] == frames["SOL"].index[6].isoformat())
    assert not any(r["unfinished"].values())


def test_three_symbol_observer_restart_full_forward_trace_and_snapshot(tmp_path):
    from live_trading.core.rule_observer import RuleEconomicObserver
    from research.validation.rule_forward import recompute
    from tests.test_rule_program_pipeline import program
    frames,marks,p,rules = basket(observed=True)
    raw = {s:f[["open","high","low","close","volume"]] for s,f in frames.items()}
    clocks = {s:pd.Series(f.index+pd.Timedelta(hours=1),index=f.index) for s,f in raw.items()}
    strategy = program()
    strategy["confirmation"] = dict(left=dict(op="lag",arg=dict(field="close"),bars=1),op="gt",right=dict(value=99.))
    origin = raw["SOL"].index[0]
    kwargs = dict(program=strategy,profile=p,strategy_identity_hash="c"*64,history_origin=origin.isoformat(),
        observation_start=raw["SOL"].index[2].isoformat())
    observer = RuleEconomicObserver(tmp_path/"observer",**kwargs)
    prefix_rules = copy.deepcopy(rules)
    boundary = raw["SOL"].index[10]
    prefix_rules["capture"]["end"] = boundary.isoformat()
    prefix_rules["capture"]["streams"] = {s:[r for r in rows if pd.Timestamp(r["available_at"]) < boundary]
        for s,rows in rules["capture"]["streams"].items()}
    args = tuple({s:f.iloc[:10] for s,f in source.items()} for source in (raw,clocks,marks))
    first = observer.advance(*args,[],decision_at=boundary,exchange_rules=prefix_rules)
    restarted = RuleEconomicObserver(tmp_path/"observer",**kwargs)
    duplicate = restarted.advance(*args,[],decision_at=boundary,exchange_rules=prefix_rules)
    assert duplicate["newly_published_trades"] == 0
    assert first["closed_trades"] >= 3
    result = restarted.advance(raw,clocks,marks,[],decision_at=raw["SOL"].index[-1]+pd.Timedelta(hours=1),exchange_rules=rules)
    snapshot = restarted.snapshot(tmp_path/"frozen.sqlite3")
    evidence = recompute(snapshot.read_bytes(),dict(identity="c"*64))
    assert evidence["event_counts"]["closed_position"] == result["closed_trades"]
    with sqlite3.connect(snapshot) as db:
        assert db.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == result["closed_trades"]
    assert not result["shadow_admission_granted"]


def registered_basket(root, side):
    from tests.test_rule_program_pipeline import rule_plan, program
    from data.candle_observation_store import CandleObservationStore
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from research.execution.rule_release import create_profile
    plan = rule_plan(root,side)
    plan["scope"]["symbols"] = list(SYMBOLS)
    for symbol in ("ETH","BTC"):
        for kind in ("ohlcv_1h","mark_price_1h","funding"):
            ref = next(r for r in plan["inputs"] if r.get("input_kind") == kind and r.get("symbol") == "SOL")
            table = pd.read_parquet(root/ref["path"])
            path = root/f"{symbol}_{kind}.parquet"
            table.to_parquet(path,index=False)
            new_ref = dict(ref,path=path.name,sha256=gov.file_hash(path),symbol=symbol)
            if kind == "ohlcv_1h":
                store = CandleObservationStore(root/f"receipts_{symbol}",symbol+"USDT","1h")
                store.observe_many([(row.timestamp,[float(row[k]) for k in ("open","high","low","close","volume")],row.available_at)
                    for _,row in table.iterrows()],pd.Timedelta(hours=1))
                snapshot = store.snapshot(root/f"{symbol}_receipts.sqlite3")
                receipt = dict(path=snapshot.name,sha256=gov.file_hash(snapshot))
                new_ref["receipt_artifact"] = receipt
                plan["inputs"].append(dict(receipt,role="context",input_kind="observed_closed_candle_receipts",symbol=symbol))
            plan["inputs"].append(new_ref)
    _,_,p,_ = basket()
    release = create_profile(p,program(side),"synthetic_three_symbol_v2")
    plan["execution"]["profile_id"] = release["profile_id"]
    path = root/"portfolio_release.json"
    path.write_text(json.dumps(release),encoding="utf-8")
    return bind_rule_plan(plan,root,plan["execution"]["program_artifact"],dict(path=path.name,sha256=gov.file_hash(path)))


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_registered_three_symbol_raw_trial_full_mask_and_false_pass_guards(tmp_path,side):
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_gates import publish
    plan = registered_basket(tmp_path,side)
    path = gov.register(plan,tmp_path)
    ref = dict(path=path.relative_to(tmp_path).as_posix(),sha256=gov.file_hash(path))
    outcome = runner.run_registered_trial(tmp_path,ref,"fixed_rules")
    native = gov._read_verified_json(tmp_path,outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE", native["reason"]
    engine = gov._read_verified_json(tmp_path,native["execution_artifacts"]["execution"])["economic_engine_result"]
    assert max(r["positions"] for r in engine["wallet_timeline"]) == 3
    assert len(engine["decisions"]) == 216*3
    assert runner.run_registered_trial(tmp_path,ref,"fixed_rules")["already_terminal"]
    terminal = publish_terminal_report(tmp_path,ref)
    gates = publish(tmp_path,terminal["report_artifact"])
    assert gates["validation"]["status"] == "REPORT_CONTRACT_PASS"
    risk = gates["checks"]["portfolio_risk"]
    assert risk["status"] != "PASS"  # Synthetic hourly bars lack actual book/funding provenance.
    evidence = gov._read_verified_json(tmp_path,risk["evidence"])
    assert evidence["measurements"]["maximum_concurrent_positions"] == 3


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_three_symbol_controls_keep_shared_wallet_and_joint_calendar_blocks(tmp_path,side):
    from research.validation.rule_controls import protocol,run_case
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    root = tmp_path/side
    root.mkdir()
    plan = registered_basket(root,side)
    plan["rule_gate_protocol"] = protocol(plan,random_runs=1,monte_carlo_runs=1)
    prepared = prepare(plan,verify_registered_inputs(root,plan["inputs"]))
    results = [run_case(plan,prepared,case) for case in plan["rule_gate_protocol"]["cases"]]
    assert {r["case"]["kind"] for r in results} == {"baseline","forward","timing","stress","random","monte_carlo"}
    assert all(r["scientific_status"] == "NOT_VALIDATED" for r in results)
    assert all(r["metrics"]["lifecycle_status"] == "COMPARABLE" for r in results)


def test_partial_entry_does_not_double_count_closing_reserve():
    from types import SimpleNamespace
    from research.execution.economic_backtrader import EconomicBroker
    class Data:
        _name = "SOL"
        mark_open = mark_close = [100.]
    data = Data()
    position = SimpleNamespace(size=.1,price=100.)
    order = SimpleNamespace(data=data,info=dict(kind="entry"),alive=lambda:True,
        executed=SimpleNamespace(remsize=.4),created=SimpleNamespace(price=100.))
    broker = SimpleNamespace(profile=profile(),positions={data:position},protective_orders={},live_entries={data:order},
        _maintenance=lambda *args:0.)
    usage = EconomicBroker.portfolio_usage(broker,pd.Timestamp("2026-01-01",tz="UTC"),reserve_entries=True)
    assert usage["open_stop_risk_usdt"] == pytest.approx(2.09)
    assert usage["pending_cash_usdt"] == pytest.approx(8.04)
    assert usage["closing_cost_reserve_usdt"] == pytest.approx(1.01)


def test_a_leg_exiting_at_this_open_carries_no_stop_distance_into_entry_risk():
    # SOL's timed exit and ETH's entry share one open; SOL's stop was cancelled for that exit.
    # Counting SOL at the profile's fixed stop (2.075% total) would breach 1.8%; its real
    # remaining risk is the closing cost and reserve only (1.575%), as in _wallet_limits.
    frames, marks, p, rules = basket()
    t = frames["SOL"].index
    for symbol in ("ETH", "BTC"):
        frames[symbol]["setup"] = 0
    frames["ETH"].loc[t[3], "setup"] = 1
    p["max_open_stop_risk_pct"] = 1.8
    r = run(frames, marks, p, rules)
    assert [row["symbol"] for row in r["trades"]] == ["SOL", "ETH"]
    assert r["trades"][0]["exit_time"] == r["trades"][1]["entry_time"] == t[4].isoformat()
    assert not any(e.get("reason") == "aggregate_open_stop_risk_limit" for e in r["events"])
