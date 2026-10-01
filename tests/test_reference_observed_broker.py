import json
import pandas as pd
import pytest
from live_trading.core.config import BotConfig
from live_trading.core.risk_engine import RiskEngine
from live_trading.core.research_paper import ResearchPaperBroker
from live_trading.core.reference_exit import VERSION as EXIT_VERSION
from live_trading.core.entry_schedule import VERSION as ENTRY_VERSION
from tests.test_delayed_entry_schedule import candle,signal

# This fixture exercises LONG quote arithmetic; SHORT IDs must not label it.
CID="LONG_FROZEN_CORE_69K"


def broker(path):
    config=BotConfig()
    config.research_paper_components=["clock_test"]
    instance=ResearchPaperBroker(path,RiskEngine(config,state_file=path/"risk.json"),quote_observation=True)
    # Synthetic lineage is confined to this fixture; production still loads
    # governed hash-verified bundles in the constructor/activation path.
    instance.bundles_by_component["clock_test"]=dict(candidate_id=CID,candidate_version="v1",component="clock_test",
        strategy_parameters=dict(entry_schedule_version=ENTRY_VERSION,exit_policy=dict(reference_exit=dict(version=EXIT_VERSION))),
        execution_profile=dict(timeframe="1h",entry_latency_bars=0,horizon_bars=3))
    return instance


def decision():
    value=signal()
    value["metadata"].update(candidate_id=CID,candidate_version="v1",entry_latency_bars=0,
        decision_available_at="2026-09-01T01:00:03Z",reference_exit=dict(version=EXIT_VERSION))
    return value


def quote(at,price=100.):
    return {"SOLUSDT":dict(event_time=at,received_at=at,bids=[[price-1,10]],asks=[[price,10]])}


def test_reference_symbol_aliases_share_one_lifecycle(tmp_path):
    instance=broker(tmp_path)
    t=pd.Timestamp('2026-09-01T00:00Z')
    instance.process('SOL/USDT',t,candle(t),decision())
    instance.process('SOL/USDT:USDT',t,candle(t),decision())
    assert len(instance.state['lifecycles'])==1
    assert instance._lifecycle_key('SOL/USDT:USDT','clock_test')==instance._lifecycle_key('SOLUSDT','clock_test')


def test_wrong_reference_side_is_rejected_before_pending(tmp_path):
    instance=broker(tmp_path)
    value=decision();value['signal']='SHORT'
    t=pd.Timestamp('2026-09-01T00:00Z')
    with pytest.raises(ValueError,match='identity/side mismatch'):
        instance.process('SOL/USDT',t,candle(t),value)
    assert not instance.state['lifecycles']


@pytest.mark.parametrize('field,value',[('trades',{}),('lifecycles',[]),('reference_pauses',[]),('trades',[None])])
def test_corrupt_state_is_not_rewritten_as_empty_portfolio(tmp_path,field,value):
    instance=broker(tmp_path)
    state=instance.runtime_store.load_paper_state();state[field]=value
    instance.runtime_store.save_paper_state(state)
    with pytest.raises(RuntimeError,match='invalid persisted paper state'):
        broker(tmp_path)
    assert instance.runtime_store.load_paper_state()[field]==value


def test_actual_entry_clock_and_restart_no_duplicate(tmp_path):
    instance=broker(tmp_path)
    t=pd.Timestamp("2026-09-01T00:00Z")
    instance.process("SOL/USDT",t,candle(t),decision())
    lifecycle=next(iter(instance.state["lifecycles"].values()))
    decision_id=lifecycle["pending"]["decision_id"]
    paper_intent_id=lifecycle["pending"]["paper_intent_id"]
    assert decision_id and paper_intent_id

    # Recovery and replay of the same semantic candle must reuse the queued
    # paper intent, not enqueue a second one or manufacture another fill.
    instance=broker(tmp_path)
    instance.process("SOL/USDT",t,candle(t),decision())
    lifecycle=next(iter(instance.state["lifecycles"].values()))
    assert lifecycle["pending"]["decision_id"]==decision_id
    assert lifecycle["pending"]["paper_intent_id"]==paper_intent_id
    assert instance.process_observed_quotes(quote("2026-09-01T01:00:02Z"),now="2026-09-01T01:00:02Z")==[]
    events=instance.process_observed_quotes(quote("2026-09-01T01:00:04Z"),now="2026-09-01T01:00:04Z")
    assert len(events)==1
    assert events[0]["decision_id"]==decision_id
    assert events[0]["paper_intent_id"]==paper_intent_id
    assert events[0]["exchange_execution"] is False
    assert events[0]["entry_time"]=="2026-09-01T01:00:04+00:00"
    assert events[0]["entry_bar_open"]=="2026-09-01T01:00:00+00:00"
    assert events[0]["observed_entry_fill"]["notional"]==100.
    assert events[0]["observed_entry_fill"]["decision_id"]==decision_id
    assert events[0]["observed_entry_fill"]["paper_intent_id"]==paper_intent_id
    assert events[0]["observed_entry_fill"]["source_quote_snapshot_id"]
    assert events[0]["observed_entry_fill"]["source_quote_sha256"]
    instance=broker(tmp_path)
    instance.process("SOL/USDT",t,candle(t),decision())
    assert instance.process_observed_quotes(quote("2026-09-01T01:00:05Z"),now="2026-09-01T01:00:05Z")==[]
    assert instance.state["portfolio"]["wallet_equity_usdt"] is None
    connection=instance.runtime_store._connect()
    try:
        entry_rows=connection.execute(
            "SELECT payload_json FROM runtime_events WHERE runtime_id=? AND event_type='research_paper_entry'",
            (instance.runtime_store.runtime_id,),
        ).fetchall()
        quote_rows=connection.execute(
            "SELECT snapshot_id,payload_json FROM candle_input_snapshots WHERE runtime_id=? AND candle_time LIKE 'quote-source:%'",
            (instance.runtime_store.runtime_id,),
        ).fetchall()
    finally:
        connection.close()
    assert len(entry_rows)==1
    entry_event=json.loads(entry_rows[0][0])["event"]
    assert entry_event["decision_id"]==decision_id
    assert entry_event["paper_intent_id"]==paper_intent_id
    assert entry_event["observed_entry_fill"]["decision_id"]==decision_id
    assert len(quote_rows)==1
    assert quote_rows[0][0]==entry_event["observed_entry_fill"]["source_quote_snapshot_id"]


def test_legacy_open_without_observed_entry_fill_stays_pending(tmp_path):
    """Malformed legacy state must not crash the live quote loop."""
    instance=broker(tmp_path)
    t=pd.Timestamp("2026-09-01T00:00Z")
    instance.process("SOL/USDT",t,candle(t),decision())
    assert len(instance.process_observed_quotes(quote("2026-09-01T01:00:04Z"),now="2026-09-01T01:00:04Z"))==1
    lifecycle=next(iter(instance.state["lifecycles"].values()))
    position=lifecycle["open"]
    position["observed_entry_fill"]=None
    position["deferred_exit_reason"]="HORIZON"
    position["planned_exit_time"]="2026-09-01T02:00:00+00:00"
    position["exit_decision_available_at"]="2026-09-01T02:00:03+00:00"
    position["exit_decision_candle"]="2026-09-01T01:00:00+00:00"
    events=instance.process_observed_quotes(quote("2026-09-01T02:00:04Z"),now="2026-09-01T02:00:04Z")
    assert events==[]
    assert next(iter(instance.state["lifecycles"].values()))["open"] is not None


def test_live_mark_refreshes_open_lifecycle_without_creating_fill_event(tmp_path):
    instance=broker(tmp_path)
    t=pd.Timestamp("2026-09-01T00:00Z")
    instance.process("SOL/USDT",t,candle(t),decision())
    entry_quote=quote("2026-09-01T01:00:04Z")
    assert len(instance.process_observed_quotes(entry_quote,now="2026-09-01T01:00:04Z"))==1
    mark={"SOLUSDT":dict(event_time="2026-09-01T01:00:05Z",received_at="2026-09-01T01:00:05.100Z",price=101.)}
    assert instance.process_observed_quotes({},now="2026-09-01T01:00:05.100Z",marks=mark)==[]
    lifecycle=next(iter(instance.state["lifecycles"].values()))
    position=lifecycle["open"]
    assert position["mark_price"]==101.
    assert position["mark_time"]=="2026-09-01T01:00:05Z"
    assert position["mark_received_at"]=="2026-09-01T01:00:05.100Z"
    assert position["mark_source"]=="MARK_PRICE_STREAM"
    assert position["unrealized_gross_pnl_usdt"]==pytest.approx(1.0)
    assert position["valuation_status"]=="LIVE_MARK_GROSS_ONLY_COSTS_NOT_RECONCILED"
    restored=broker(tmp_path)
    restored_position=next(iter(restored.state["lifecycles"].values()))["open"]
    assert restored_position["mark_time"]==position["mark_time"]
    assert restored_position["mark_price"]==position["mark_price"]


def test_future_or_missing_mark_timestamps_are_not_live_valuation(tmp_path):
    instance=broker(tmp_path)
    t=pd.Timestamp("2026-09-01T00:00Z")
    instance.process("SOL/USDT",t,candle(t),decision())
    assert len(instance.process_observed_quotes(quote("2026-09-01T01:00:04Z"),now="2026-09-01T01:00:04Z"))==1
    future={"SOLUSDT":dict(event_time="2026-09-01T01:00:10Z",received_at="2026-09-01T01:00:10Z",price=101.)}
    assert instance.process_observed_quotes({},now="2026-09-01T01:00:05Z",marks=future)==[]
    position=next(iter(instance.state["lifecycles"].values()))["open"]
    assert position.get("mark_price") is None
    assert position.get("mark_time") is None
    assert position.get("unrealized_gross_pnl_usdt") is None
    assert position.get("unrealized_gross_pnl_pct") is None
    assert position.get("unrealized_pnl_pct") is None
    assert position.get("unrealized_pnl_usdt") is None
    assert position["valuation_status"]=="LIVE_MARK_UNAVAILABLE"
    missing={"SOLUSDT":dict(event_time="2026-09-01T01:00:05Z",price=101.)}
    assert instance.process_observed_quotes({},now="2026-09-01T01:00:05Z",marks=missing)==[]
    assert next(iter(instance.state["lifecycles"].values()))["open"].get("mark_price") is None


@pytest.mark.parametrize(
    "event_time,received_at,now",
    [
        ("2026-09-01T01:00:03Z", "2026-09-01T01:00:04.100Z", "2026-09-01T01:00:04.100Z"),
        ("2026-09-01T01:00:04Z", "2026-09-01T01:00:11.100Z", "2026-09-01T01:00:11.100Z"),
    ],
)
def test_pre_entry_or_event_stale_mark_is_not_live_valuation(
    tmp_path, event_time, received_at, now
):
    instance = broker(tmp_path)
    t = pd.Timestamp("2026-09-01T00:00Z")
    instance.process("SOL/USDT", t, candle(t), decision())
    assert len(instance.process_observed_quotes(quote("2026-09-01T01:00:04Z"), now="2026-09-01T01:00:04Z")) == 1

    mark = {
        "SOLUSDT": dict(event_time=event_time, received_at=received_at, price=101.0)
    }
    assert instance.process_observed_quotes({}, now=now, marks=mark) == []
    position = next(iter(instance.state["lifecycles"].values()))["open"]
    assert position["mark_price"] is None
    assert position["mark_time"] is None
    assert position["valuation_status"] == "LIVE_MARK_UNAVAILABLE"


def test_silent_mark_stream_becomes_stale_not_current(tmp_path):
    instance=broker(tmp_path)
    t=pd.Timestamp("2026-09-01T00:00Z")
    instance.process("SOL/USDT",t,candle(t),decision())
    assert len(instance.process_observed_quotes(quote("2026-09-01T01:00:04Z"),now="2026-09-01T01:00:04Z"))==1
    mark={"SOLUSDT":dict(event_time="2026-09-01T01:00:05Z",received_at="2026-09-01T01:00:05Z",price=101.)}
    instance.process_observed_quotes({},now="2026-09-01T01:00:05Z",marks=mark)
    instance.process_observed_quotes({},now="2026-09-01T01:00:11Z")
    position=next(iter(instance.state["lifecycles"].values()))["open"]
    assert position["valuation_status"]=="LIVE_MARK_STALE"
    assert position["unrealized_gross_pnl_usdt"] is None


def test_no_quote_deadline_is_missed_not_late_market_fill(tmp_path):
    instance=broker(tmp_path)
    t=pd.Timestamp("2026-09-01T00:00Z")
    instance.process("SOL/USDT",t,candle(t),decision())
    events=instance.process_observed_quotes({},now="2026-09-01T01:01:01Z")
    assert events[0]["event_type"]=="research_paper_missed_entry"
    assert not instance._all_open_positions()


def test_idle_quote_poll_does_not_rewrite_full_feature_state(tmp_path,monkeypatch):
    instance=broker(tmp_path)
    def forbidden(*args,**kwargs): raise AssertionError('idle poll wrote state')
    monkeypatch.setattr(instance,'_save',forbidden)
    monkeypatch.setattr('live_trading.core.research_paper.atomic_json_write',forbidden)
    assert instance.process_observed_quotes({},now='2026-09-01T01:00:00Z')==[]


def test_closed_bar_schedules_but_never_fills_observed_exit(tmp_path):
    instance=broker(tmp_path)
    times=pd.date_range("2026-09-01",periods=4,freq="h",tz="UTC")
    instance.process("SOL/USDT",times[0],candle(times[0]),decision())
    instance.process_observed_quotes(quote("2026-09-01T01:00:04Z"),now="2026-09-01T01:00:04Z")
    for t in times[1:]:
        frame=candle(t)
        frame.attrs["three_reference_feature_contract"]={"decision_available_at":(t+pd.Timedelta(hours=1,seconds=3)).isoformat()}
        events=instance.process("SOL/USDT",t,frame,None)
        assert not any(e["event_type"]=="research_paper_exit" for e in events)
    events=instance.process_observed_quotes(quote("2026-09-01T04:00:04Z",110),now="2026-09-01T04:00:04Z")
    assert events[0]["exit_price"]==109.
    assert events[0]["cost_status"]=="COST_INCOMPLETE"
    assert events[0]["pnl_usdt"] is None
    assert instance.state["portfolio"]["realized_pnl_usdt"] is None
    previous=instance.state["trades"][0]["exit_time"]
    kwargs=dict(now="2026-09-01T04:01:00Z",funding={},funding_coverage={"SOLUSDT":dict(
        verified=True,start="2026-09-01T00:00Z",end="2026-09-01T05:00Z")})
    reconciled=instance.reconcile_observed_costs(**kwargs)
    assert len(reconciled)==1 and reconciled[0]["cost_status"]=="COMPLETE"
    assert reconciled[0]["exit_time"]==previous
    assert instance.reconcile_observed_costs(**kwargs)==[]
    assert instance.state["trades"][0]["pnl_usdt"]==pytest.approx(8.8955)
