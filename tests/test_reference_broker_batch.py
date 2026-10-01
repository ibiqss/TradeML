import pandas as pd
import pytest
from tests.test_delayed_entry_schedule import broker,candle,signal


def batch(time, decision=None):
    return [dict(symbol=s+"/USDT",candle_time=time,analysis_df=candle(time),shadow_decision=decision)
            for s in ("BTC","ETH","SOL")]


def test_all_exits_precede_entries_and_restart(tmp_path,monkeypatch):
    instance=broker(tmp_path)
    times=pd.date_range("2026-09-01",periods=8,freq="h",tz="UTC")
    decision=signal()
    instance.process_batch(batch(times[0],decision))
    for time in times[1:6]:
        instance.process_batch(batch(time))
    instance=broker(tmp_path)
    order=[]
    close,enter=instance._close_if_due,instance._fill_pending_if_ready
    def tracked_close(*args):
        order.append("close")
        return close(*args)
    def tracked_enter(*args,**kwargs):
        order.append("entry")
        return enter(*args,**kwargs)
    monkeypatch.setattr(instance,"_close_if_due",tracked_close)
    monkeypatch.setattr(instance,"_fill_pending_if_ready",tracked_enter)
    instance.process_batch(batch(times[6]))
    # No scheduled open exit on this candle. Entry admission must happen
    # before observing the later intrabar path / closed-candle horizon.
    assert order==["entry"]*3+["close"]*3
    held=[v["open"]["bars_held"] for v in instance.state["lifecycles"].values()]
    assert held==[2,2,2]
    assert instance.process_batch(batch(times[6]))==[]
    events=instance.process_batch(batch(times[7]))
    assert len([e for e in events if e["event_type"]=="research_paper_exit"])==3


def test_partial_peer_batch_blocked_without_state_change(tmp_path):
    instance=broker(tmp_path)
    with pytest.raises(ValueError,match="complete distinct"):
        instance.process_batch(batch(pd.Timestamp("2026-09-01T00:00Z"))[:2])
    assert not instance.state.get("lifecycles")


def test_feature_checkpoint_commits_with_peer_broker_batch(tmp_path):
    instance=broker(tmp_path)
    t=pd.Timestamp("2026-09-01T00:00Z")
    checkpoint=dict(schema_version="reference_feature_state_v1",checkpoint=(t+pd.Timedelta(hours=1)).isoformat(),symbols={s:{} for s in ("BTC","ETH","SOL")})
    instance.process_batch(batch(t),feature_checkpoint=checkpoint)
    assert broker(tmp_path).state["reference_feature_state"]==checkpoint
    broken=dict(checkpoint,checkpoint=t.isoformat())
    with pytest.raises(ValueError,match="clocks disagree"):
        instance.process_batch(batch(t+pd.Timedelta(hours=1)),feature_checkpoint=broken)
    assert broker(tmp_path).state["reference_feature_state"]==checkpoint


def test_future_close_cannot_change_open_admission_equity(tmp_path,monkeypatch):
    captured=[]
    times=pd.date_range("2026-09-01",periods=7,freq="h",tz="UTC")
    for label,close_price in (("flat",100.),("future_pump",150.)):
        instance=broker(tmp_path/label)
        instance.process_batch(batch(times[0],signal()))
        for time in times[1:6]:
            instance.process_batch(batch(time))
        equities=[]
        original=instance._fill_pending_if_ready
        def enter(*args,**kwargs):
            equities.append(instance._current_equity_usdt())
            # The admission frame must not contain the later high/low/close.
            bar=args[1]
            assert bar["open"]==bar["high"]==bar["low"]==bar["close"]==100.
            return original(*args,**kwargs)
        monkeypatch.setattr(instance,"_fill_pending_if_ready",enter)
        items=batch(times[6])
        for item in items:
            item["analysis_df"].loc[:,"close"]=close_price
            item["analysis_df"].loc[:,"high"]=close_price+1
        instance.process_batch(items)
        captured.append(equities)
    assert captured[0]==captured[1]


def test_reference_version_change_never_inherits_lifecycle(tmp_path):
    instance=broker(tmp_path)
    instance.bundles_by_component={"clock_test":dict(candidate_id="LONG_FROZEN_CORE_69K",candidate_version="v1")}
    key=instance._lifecycle_key("BTC/USDT","clock_test")
    assert key=="BTCUSDT::clock_test::reference=LONG_FROZEN_CORE_69K::v1"
    instance.state["lifecycles"][key]={"symbol":"BTC/USDT","open":None,"pending":None}
    instance.bundles_by_component["clock_test"]["candidate_version"]="v2"
    with pytest.raises(RuntimeError,match="lifecycle identity/version"):
        instance.process_batch(batch(pd.Timestamp("2026-09-08T00:00Z")))
    assert key in instance.state["lifecycles"]


@pytest.mark.parametrize("bad",[float("nan"),float("inf"),-1.])
def test_nonfinite_or_negative_peer_price_blocks_whole_batch(tmp_path,bad):
    instance=broker(tmp_path)
    items=batch(pd.Timestamp("2026-09-08T00:00Z"),signal())
    items[-1]["analysis_df"].iloc[0,0]=bad
    with pytest.raises(RuntimeError,match="invalid OHLC"):
        instance.process_batch(items)
    assert not instance.state["lifecycles"]


def test_single_symbol_compatibility_path_rejects_future_candle(tmp_path):
    instance=broker(tmp_path)
    source_time=pd.Timestamp("2026-09-08T00:00Z")
    with pytest.raises(RuntimeError,match="future candle/source timestamp"):
        instance.process("BTC/USDT",source_time,candle(source_time+pd.Timedelta(hours=1)),None)
