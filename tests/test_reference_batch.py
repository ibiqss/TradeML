from types import SimpleNamespace
import pandas as pd
import pytest
from live_trading.core.reference_batch import ReferenceBatchBuffer


def test_complete_batch_only_and_missing_peer_blocks_next_hour():
    calls=[]
    buffer=ReferenceBatchBuffer(SimpleNamespace(process_batch=lambda items:calls.append(items) or ["committed"]))
    stamp=pd.Timestamp("2026-09-08T00:00Z")
    frame=pd.DataFrame({"close":[100.]},index=[stamp])
    def push(symbol,time=stamp):
        return buffer.push(symbol=symbol,candle_time=time,analysis_df=frame,shadow_decision=None)
    assert push("BTC/USDT")==[]
    assert push("BTC/USDT")==[]
    assert not calls
    with pytest.raises(RuntimeError,match="peer batch"):
        push("BTC/USDT",stamp+pd.Timedelta(hours=1))
    assert push("ETH/USDT")==[]
    assert push("SOL/USDT")==["committed"]
    assert len(calls)==1
    assert not buffer.items


def test_failed_commit_never_turns_into_silent_duplicate_success():
    def fail(items):
        raise OSError("disk full")
    buffer=ReferenceBatchBuffer(SimpleNamespace(process_batch=fail))
    stamp=pd.Timestamp("2026-09-08T00:00Z")
    frame=pd.DataFrame({"close":[100.]},index=[stamp])
    def push(symbol):
        return buffer.push(symbol=symbol,candle_time=stamp,analysis_df=frame,shadow_decision=None)
    push("BTC/USDT")
    push("ETH/USDT")
    with pytest.raises(OSError,match="disk full"):
        push("SOL/USDT")
    with pytest.raises(RuntimeError,match="failed peer batch"):
        push("SOL/USDT")


def test_buffer_owns_input_not_mutable_callers_frame():
    buffer=ReferenceBatchBuffer(SimpleNamespace(process_batch=lambda items: []))
    stamp=pd.Timestamp("2026-09-08T00:00Z")
    frame=pd.DataFrame({"close":[100.]},index=[stamp])
    buffer.push(symbol="BTC/USDT",candle_time=stamp,analysis_df=frame,shadow_decision=None)
    frame.iloc[0,0]=120.
    assert buffer.items["BTCUSDT"]["analysis_df"].iloc[0,0]==100.
