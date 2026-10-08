import copy
import pandas as pd
import pytest
import json
import sqlite3

from tests.test_economic_backtrader import inputs, profile, dated_rule
from research.execution.economic_backtrader import run_economic_engine
from research.execution.event_contract import MODEL, SCHEMA, validate_capture, validate_tiers, maintenance


def settings():
    p = profile("dated_rules_required")
    p.update(stop_fill_model=MODEL, event_execution=dict(latency_ms=1, entry_ttl_ms=5000, exit_ttl_ms=5000,
        max_quote_age_ms=1000, max_mark_age_ms=1000, max_observation_gap_ms=3600000, liquidation_fee_bps=10.))
    return p


def facts(frames, *, quantity=10.):
    index = frames["SOL"].index
    rows = []
    for opened in index:
        for ms in (0, 2, 100, 6000):
            when = opened+pd.Timedelta(milliseconds=ms)
            rows.append(dict(sequence=len(rows), exchange_at=when.isoformat(), available_at=when.isoformat(),
                mark_at=when.isoformat(), mark_price=100., bids=[[99.9, quantity]], asks=[[100.1, quantity]]))
    return dict(filters={"SOL":[dict(dated_rule(), quantity_step=.001)]}, maintenance={"SOL":[dict(
        valid_from="2025-01-01T00:00:00Z", valid_until="2027-01-01T00:00:00Z", tiers=[dict(
            notional_floor=0., notional_cap=1000000., maintenance_rate=.005, maintenance_deduction=0.)])]},
        capture=dict(schema_version=SCHEMA, start=index[0].isoformat(), end=(index[-1]+pd.Timedelta(hours=1)).isoformat(), streams={"SOL":rows}))


def execute(frames, marks, rules, p=None, events=(), side="LONG"):
    return run_economic_engine(frames, marks, list(events), p or settings(), exchange_rules=rules,
        side=side, delay=0, horizon=3, extensions=None, loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_observed_book_latency_cash_and_exact_event_clocks(side):
    frames, marks = inputs()
    r = execute(frames, marks, facts(frames), side=side)
    assert len(r["trades"]) == 1
    trade = r["trades"][0]
    assert pd.Timestamp(trade["entry_time"]) == frames["SOL"].index[1]+pd.Timedelta(milliseconds=2)
    assert pd.Timestamp(trade["exit_time"]) == frames["SOL"].index[4]+pd.Timedelta(milliseconds=2)
    assert trade["entry_price"] == pytest.approx(100.1 if side == "LONG" else 99.9)
    assert trade["exit_price"] == pytest.approx(99.9 if side == "LONG" else 100.1)
    assert r["final_cash_usdt"] == pytest.approx(200+trade["net_pnl_usdt"])
    assert not r["unfinished"]["broker_orders"]
    assert r["execution_realism"]["actual_exchange_fills_verified"] is False


def test_partial_entry_funding_and_immediate_stop():
    frames, marks = inputs()
    f = facts(frames, quantity=.1)
    # First partial fill at +2ms; a funding event at +3ms applies only .1,
    # then a mark crossing at +100ms protects before entry can finish.
    t = frames["SOL"].index[1]
    row = next(r for r in f["capture"]["streams"]["SOL"] if pd.Timestamp(r["available_at"]) == t+pd.Timedelta(milliseconds=100))
    row.update(mark_price=97., bids=[[96., 1.]], asks=[[97., 1.]])
    marks["SOL"].loc[t,"low"] = 97.
    event = dict(symbol="SOL", timestamp=t+pd.Timedelta(milliseconds=3), funding_rate=.001, mark_price=100.)
    r = execute(frames, marks, f, events=[event])
    assert len(r["trades"]) == 1
    assert r["trades"][0]["quantity"] == pytest.approx(.1)
    assert r["trades"][0]["funding_pnl_usdt"] == pytest.approx(-.01)
    assert r["trades"][0]["exit_reason"] == "PROTECTIVE_MARK_STOP"
    assert r["trades"][0]["exit_time"] == (t+pd.Timedelta(milliseconds=6000)).isoformat()
    assert any(e["event"] == "entry_remainder_canceled" for e in r["events"])


@pytest.mark.parametrize("change", ["future", "sequence", "crossed", "negative"])
def test_capture_rejects_invalid_facts(change):
    frames, marks = inputs()
    f = facts(frames)
    row = f["capture"]["streams"]["SOL"][2]
    if change == "future": row["exchange_at"] = "2027-01-01T00:00:00Z"
    elif change == "sequence": row["sequence"] += 10
    elif change == "crossed": row["bids"] = [[101., 1.]]
    else: row["asks"] = [[100.1, -1.]]
    with pytest.raises(ValueError): execute(frames, marks, f)


def test_tier_continuity_and_missing_dates_fail_closed():
    frames, _ = inputs()
    tiers = facts(frames)["maintenance"]
    tiers["SOL"][0]["tiers"] = [dict(notional_floor=0., notional_cap=100., maintenance_rate=.005, maintenance_deduction=0.),
        dict(notional_floor=100., notional_cap=1000., maintenance_rate=.01, maintenance_deduction=.5)]
    validate_tiers(tiers, ["SOL"])
    assert maintenance(tiers, "SOL", pd.Timestamp("2026-01-01T00:00:00Z"), 200.) == 1.5
    with pytest.raises(ValueError): maintenance(tiers, "SOL", pd.Timestamp("2028-01-01T00:00:00Z"), 200.)
    tiers["SOL"][0]["tiers"][1]["maintenance_deduction"] = 0.
    with pytest.raises(ValueError): validate_tiers(tiers, ["SOL"])


def test_liquidation_precedes_stop_and_charges_dated_tier_fee():
    frames, marks = inputs()
    f = facts(frames)
    # High dated maintenance rate makes a mark jump liquidate a tiny cross
    # wallet; no claim of Binance default tiers in a synthetic test.
    p = settings()
    p.update(initial_equity_usdt=11., margin_per_trade_usdt=2., max_gross_exposure_pct=100., max_margin_pct=100., max_maintenance_utilization_pct=100.)
    p["max_total_drawdown_pct"] = p["max_daily_drawdown_pct"] = p["max_weekly_drawdown_pct"] = 100.
    t = frames["SOL"].index[2]
    for row in f["capture"]["streams"]["SOL"]:
        if pd.Timestamp(row["available_at"]) >= t:
            row.update(mark_price=1., bids=[[.9, 10.]], asks=[[1., 10.]])
    marks["SOL"].loc[t:,["open","high","low","close"]] = [1.,1.,1.,1.]
    r = execute(frames, marks, f, p, events=[dict(symbol="SOL", timestamp=t, funding_rate=2., mark_price=100.)])
    assert r["trades"][0]["exit_reason"] == "LIQUIDATION"
    assert r["trades"][0]["liquidation_fee_usdt"] > 0
    assert r["execution_realism"]["liquidations"]


def test_contradictory_event_and_hourly_mark_sources_rejected():
    frames,marks = inputs()
    f = facts(frames)
    f["capture"]["streams"]["SOL"][5]["mark_price"] = 80.
    with pytest.raises(ValueError,match="contradicts"):
        execute(frames,marks,f)


@pytest.mark.parametrize("quantity", [.01, .05, .125, .3, 1.])
def test_partial_exit_never_reverses_and_wallet_reconciles(quantity):
    frames, marks = inputs(16)
    r = execute(frames,marks,facts(frames,quantity=quantity))
    assert len(r["trades"]) == 1
    row = r["trades"][0]
    fills = r["execution_realism"]["fill_events"]
    assert sum(e["quantity"] for e in fills if e["kind"] == "entry") == pytest.approx(row["quantity"])
    assert sum(e["quantity"] for e in fills if e["kind"] == "exit") == pytest.approx(row["quantity"])
    assert r["final_cash_usdt"] == pytest.approx(200+row["net_pnl_usdt"])
    assert r["unfinished"]["broker_positions"] == {}


def test_stale_books_and_depth_deadlines_cannot_be_comparable_controls():
    from research.validation.rule_controls import _metric
    frames, marks = inputs()
    f = facts(frames)
    for row in f["capture"]["streams"]["SOL"]:
        row["exchange_at"] = (pd.Timestamp(row["exchange_at"])-pd.Timedelta(seconds=5)).isoformat()
    r = execute(frames,marks,f)
    assert r["trades"] == []
    assert not r["execution_realism"]["coverage"]["complete"]
    assert _metric(r,200.)["lifecycle_status"] == "NON_COMPARABLE"


def test_forward_observer_snapshot_full_chain_restart_and_tamper(tmp_path):
    from tests.test_rule_program_pipeline import program
    from live_trading.core.rule_observer import RuleEconomicObserver
    from research.validation.rule_forward import recompute
    frames,marks = inputs(16)
    raw = {s:f[["open","high","low","close","volume"]] for s,f in frames.items()}
    clocks = {s:pd.Series(f.index+pd.Timedelta(hours=1),index=f.index) for s,f in raw.items()}
    p = program()
    p["confirmation"] = dict(left=dict(op="lag",arg=dict(field="close"),bars=1),op="gt",right=dict(value=99.))
    kwargs = dict(program=p,profile=settings(),strategy_identity_hash="b"*64,history_origin=raw["SOL"].index[0].isoformat(),observation_start=raw["SOL"].index[2].isoformat())
    observer = RuleEconomicObserver(tmp_path/"runtime",**kwargs)
    end = raw["SOL"].index[-1]+pd.Timedelta(hours=1)
    result = observer.advance(raw,clocks,marks,[],decision_at=end,exchange_rules=facts(frames))
    duplicate = RuleEconomicObserver(tmp_path/"runtime",**kwargs).advance(raw,clocks,marks,[],decision_at=end,exchange_rules=facts(frames))
    assert duplicate["newly_published_trades"] == 0
    snapshot = observer.snapshot(tmp_path/"frozen.sqlite3")
    proof = recompute(snapshot.read_bytes(),dict(identity="b"*64))
    assert proof["event_counts"]["decision"] > 0
    assert proof["event_counts"]["fill"] > 0
    assert proof["event_counts"]["closed_position"] == result["closed_trades"]
    assert proof["live_allowed"] is False
    db = sqlite3.connect(snapshot)
    with db: db.execute("DELETE FROM lifecycle_events WHERE event_id=(SELECT event_id FROM lifecycle_events LIMIT 1)")
    db.close()
    with pytest.raises(ValueError,match="roster"):
        recompute(snapshot.read_bytes(),dict(identity="b"*64))


def event_plan(tmp_path):
    from tests.test_rule_program_pipeline import rule_plan
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from research.execution.rule_release import create_profile
    plan = rule_plan(tmp_path)
    frames,_ = inputs(216)
    f = facts(frames)
    capture_path = tmp_path/"book_capture.json"
    capture_path.write_text(json.dumps(f["capture"]),encoding="utf-8")
    for name,kind,value in (("filters","historical_exchange_rules",f["filters"]),("tiers","historical_maintenance_tiers",f["maintenance"]),
                            ("book_capture","observed_execution_events",f["capture"])):
        path = tmp_path/(name+".json")
        path.write_text(json.dumps(value),encoding="utf-8")
        plan["inputs"].append(dict(path=path.name,sha256=gov.file_hash(path),role="context",input_kind=kind))
    from live_trading.core.reference_market_store import ReferenceMarketStore
    market = ReferenceMarketStore(tmp_path/"market.sqlite3")
    with market.connect() as db:
        for row in f["capture"]["streams"]["SOL"]:
            db.execute("INSERT INTO market_evidence VALUES (?,?,?,?,?)",("rule_book","SOLUSDT",row["available_at"],row["available_at"],json.dumps(row)))
    snapshot = market.snapshot(tmp_path/"market_snapshot.sqlite3")
    plan["inputs"].append(dict(path=snapshot.name,sha256=gov.file_hash(snapshot),role="context",input_kind="observed_market_capture"))
    from tests.test_rule_program_pipeline import program
    release = create_profile(settings(),program(),plan["execution"]["profile_id"])
    path = tmp_path/"event_release.json"
    path.write_text(json.dumps(release),encoding="utf-8")
    plan["execution"]["study_window"] = dict(schema_version="closed_lifecycle_study_v1",signal_end="2026-01-09T00:00:00Z")
    plan["execution"]["forward_observation_policy"] = dict(schema_version="registered_rule_forward_window_v1",duration_hours=168,minimum_closed_trades=80)
    return bind_rule_plan(plan,tmp_path,plan["execution"]["program_artifact"],dict(path=path.name,sha256=gov.file_hash(path)))


def test_registered_observed_raw_chain_controls_and_content_validation(tmp_path):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory import registered_trial_runner as runner
    from research.execution.rule_release import runtime_safety
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution.rule_execution import prepare
    from research.validation.rule_controls import protocol,run_case
    plan = event_plan(tmp_path)
    assert runtime_safety(plan["trial_specs"][0]["parameters"],plan["trial_specs"][0]["parameters"]["economic_profile"])["status"] == "PASS"
    plan["rule_gate_protocol"] = protocol(plan,random_runs=2,monte_carlo_runs=2)
    prepared = prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))
    for case in plan["rule_gate_protocol"]["cases"]:
        out = run_case(plan,prepared,case)
        assert out["metrics"]["input_hash"]
    # Do not register a hand-appended controls protocol without source pins.
    plan.pop("rule_gate_protocol")
    path = gov.register(plan,tmp_path)
    ref = dict(path=path.relative_to(tmp_path).as_posix(),sha256=gov.file_hash(path))
    out = runner.run_registered_trial(tmp_path,ref,"fixed_rules")
    result = gov._read_verified_json(tmp_path,out["result_artifact"])
    assert out["status"] == "RESEARCH_MORE",result.get("reason")
    gov.validate_registered_trial_result(tmp_path,result,out["receipt"],plan)
    engine = gov._read_verified_json(tmp_path,result["execution_artifacts"]["execution"])["economic_engine_result"]
    assert engine["execution_realism"]["fill_events"]
    assert not any(engine["unfinished"].values())
    assert runner.run_registered_trial(tmp_path,ref,"fixed_rules")["already_terminal"]


@pytest.mark.parametrize("tamper", ["metadata", "book_change", "missing_row"])
def test_registered_book_metadata_or_content_mismatch_rejected(tmp_path,tamper):
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    from analysis.strategy_factory import research_governance as gov
    plan = event_plan(tmp_path)
    ref = next(r for r in plan["inputs"] if r.get("input_kind") == "observed_market_capture")
    path = tmp_path/ref["path"]
    if tamper == "metadata": path.write_text('{"status":"PASS"}',encoding="utf-8")
    else:
        db = sqlite3.connect(path)
        with db:
            if tamper == "missing_row": db.execute("DELETE FROM market_evidence WHERE event_time=(SELECT event_time FROM market_evidence LIMIT 1)")
            else: db.execute("UPDATE market_evidence SET payload='{}' WHERE event_time=(SELECT event_time FROM market_evidence LIMIT 1)")
        db.close()
    ref["sha256"] = gov.file_hash(path)
    with pytest.raises(ValueError,match="collector|roster|SQLite|content"):
        prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))


def test_collector_book_restart_sequence_and_consistent_worker_inputs(tmp_path):
    from live_trading.core.reference_market_store import ReferenceMarketStore
    from live_trading.rule_worker import market_snapshot
    frames,_ = inputs(3)
    market = ReferenceMarketStore(tmp_path/"market.sqlite3")
    for opened,row in frames["SOL"].iterrows():
        received = opened+pd.Timedelta(hours=1)
        market.record("candle_1h","SOLUSDT",opened.isoformat(),received.isoformat(),dict(bar_open=opened.isoformat(),bar_close=received.isoformat(),
            **{k:float(row[k]) for k in ("open","high","low","close","volume")}))
        for ms in (2,100):
            when = opened+pd.Timedelta(milliseconds=ms)
            ReferenceMarketStore(market.path).record_rule_book("SOLUSDT",exchange_at=when.isoformat(),received_at=when.isoformat(),
                mark_at=when.isoformat(),mark_price=100.,bids=[[99.9,1.]],asks=[[100.1,1.]])
    index = frames["SOL"].index
    raw,clocks,marks,events,capture = market_snapshot(market.path,symbols=["SOL"],origin=index[0],end=index[-1]+pd.Timedelta(hours=1),now=index[-1]+pd.Timedelta(hours=1))
    assert [r["sequence"] for r in capture["streams"]["SOL"]] == list(range(6))
    assert len(raw["SOL"]) == len(marks["SOL"]) == len(clocks["SOL"]) == 3
    with pytest.raises(ValueError,match="monotonically"):
        market.record_rule_book("SOLUSDT",exchange_at=index[0].isoformat(),received_at=index[0].isoformat(),mark_at=index[0].isoformat(),
            mark_price=100.,bids=[[99.9,1.]],asks=[[100.1,1.]])


def test_worker_denied_bundle_creates_no_runtime_state(tmp_path,monkeypatch):
    import live_trading.rule_worker as worker
    def blocked(*args,**kw):
        assert kw == dict(require_unfrozen=True,verify_manifest=True)
        raise ValueError("all gates/freeze required")
    monkeypatch.setattr(worker,"load_shadow_bundle",blocked)
    with pytest.raises(ValueError,match="all gates"):
        worker.RuleShadowWorker(bundle_path=tmp_path/"bundle.json",market_path=tmp_path/"market.sqlite3",runtime_dir=tmp_path/"worker")
    assert not (tmp_path/"worker").exists()


def test_forward_duration_locked_runoff_and_completed_window_is_not_quality_pass(tmp_path):
    from tests.test_rule_program_pipeline import program
    from live_trading.core.rule_observer import RuleEconomicObserver
    from research.validation.rule_forward import recompute
    from research.execution.rule_release import validate_forward_policy
    p=program()
    raw={"SOL":inputs(12)[0]["SOL"][["open","high","low","close","volume"]]}
    clocks={"SOL":pd.Series(raw["SOL"].index+pd.Timedelta(hours=1),index=raw["SOL"].index)}
    marks={"SOL":raw["SOL"][["open","high","low","close"]]}
    policy=dict(schema_version="registered_rule_forward_window_v1",duration_hours=1,minimum_closed_trades=80)
    with pytest.raises(ValueError): validate_forward_policy(dict(policy,minimum_closed_trades=1))
    observer=RuleEconomicObserver(tmp_path/"runtime",program=p,profile=profile(),strategy_identity_hash="e"*64,
        history_origin=raw["SOL"].index[0].isoformat(),observation_start=raw["SOL"].index[2].isoformat(),forward_policy=policy)
    end=raw["SOL"].index[-1]+pd.Timedelta(hours=1)
    observer.advance(raw,clocks,marks,[],decision_at=end)
    snapshot=observer.snapshot(tmp_path/"forward.sqlite3")
    result=recompute(snapshot.read_bytes(),dict(identity="e"*64,forward_policy=policy))
    assert result["status"] == "FORWARD_WINDOW_COMPLETE"
    assert not result["minimum_trade_threshold_met"] and not result["live_allowed"]
    observer.observation_end += pd.Timedelta(hours=1)
    with pytest.raises(ValueError,match="window changed"):
        observer.advance(raw,clocks,marks,[],decision_at=end)


def test_generic_worker_cycle_restart_release_guard_and_no_duplicate_publication(tmp_path,monkeypatch):
    from analysis.strategy_factory import research_governance as gov
    from tests.test_rule_program_pipeline import program
    from live_trading.core.reference_market_store import ReferenceMarketStore
    from research.execution.rule_release import create_profile
    import live_trading.rule_worker as worker_module
    import live_trading.strategies.declarative as declarative
    plan = event_plan(tmp_path)
    params = plan["trial_specs"][0]["parameters"]
    bundle = dict(candidate_id=plan["candidate_id"],candidate_version=plan["candidate_version"],blueprint_hash=plan["strategy_identity"]["blueprint_hash"],
        execution_profile=params["economic_profile"],strategy_parameters=params,side="LONG",timeframe="1h",symbols=["SOL"],component="any_generic_rule",bundle_hash="c"*64,
        _source_path=str(tmp_path/"bundle.json"))
    # The admission-loader boundary is tested separately and deliberately
    # stubbed here; no synthetic research PASS/bundle is authored.
    def verified_load(*args,**kw):
        assert kw == dict(require_unfrozen=True,verify_manifest=True)
        return copy.deepcopy(bundle)
    monkeypatch.setattr(worker_module,"load_shadow_bundle",verified_load)
    def pinned_read(root,bundle,ref):
        path=tmp_path/ref["path"]
        assert gov.file_hash(path) == ref["sha256"]
        return path.read_text(encoding="utf-8")
    monkeypatch.setattr(declarative,"_read_program",pinned_read)
    reg_path=tmp_path/"registered_fixture.json"
    reg_path.write_text(json.dumps(dict(plan=plan)),encoding="utf-8")
    (tmp_path/"artifact_manifest.json").write_text(json.dumps(dict(run=dict(artifacts=[dict(kind="research_registration",path=reg_path.name,sha256=gov.file_hash(reg_path))]))),encoding="utf-8")
    # Actual observer starts at the current clock. Seed rows are diagnostic
    # historical input and MUST NOT produce retrospective trades.
    market=ReferenceMarketStore(tmp_path/"worker_market.sqlite3")
    now=pd.Timestamp("2026-01-09T12:00:00.125Z")
    monkeypatch.setattr(worker_module,"utc_now",lambda:now)
    end=now.floor("h")
    index=pd.date_range(plan["scope"]["start"],end,inclusive="left",freq="h")
    with market.connect() as db:
        for opened in index:
            values=dict(open=100.,high=101.,low=99.,close=100.,volume=1000.)
            db.execute("INSERT INTO market_evidence VALUES (?,?,?,?,?)",("candle_1h","SOLUSDT",opened.isoformat(),(opened+pd.Timedelta(hours=1)).isoformat(),json.dumps(values)))
            when=opened+pd.Timedelta(milliseconds=2)
            row=dict(sequence=len(index),exchange_at=when.isoformat(),available_at=when.isoformat(),mark_at=when.isoformat(),mark_price=100.,bids=[[99.9,1.]],asks=[[100.1,1.]])
            row["sequence"]=int((opened-index[0])/pd.Timedelta(hours=1))
            db.execute("INSERT INTO market_evidence VALUES (?,?,?,?,?)",("rule_book","SOLUSDT",when.isoformat(),when.isoformat(),json.dumps(row)))
    obj=worker_module.RuleShadowWorker(bundle_path=tmp_path/"bundle.json",market_path=market.path,runtime_dir=tmp_path/"worker")
    first=obj.advance()
    assert first["closed_trades"] == 0
    obj.close()
    restarted=worker_module.RuleShadowWorker(bundle_path=tmp_path/"bundle.json",market_path=market.path,runtime_dir=tmp_path/"worker")
    duplicate=restarted.advance()
    assert duplicate["already_committed"]
    with restarted.owner._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM runtime_events").fetchone()[0] == 1
    bundle["bundle_hash"]="d"*64
    with pytest.raises(ValueError,match="release changed"): restarted.advance()
    restarted.close()
