"""Synthetic external-engine clock parity, not historical economic acceptance."""
import pandas as pd
import pytest
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from live_trading.core.reference_exit import VERSION
from tests.test_delayed_entry_schedule import broker, signal


@pytest.mark.parametrize("side,delay,horizon,extend",[("LONG",4,48,True),("LONG",4,48,False),("SHORT",0,96,False)])
def test_paper_clock_matches_external_engine(tmp_path, side, delay, horizon, extend):
    times = pd.date_range("2026-01-01",periods=110,freq="h",tz="UTC")
    prices = pd.Series([100+i*.1 for i in range(110)],index=times)
    frame = pd.DataFrame(dict(open=prices,high=prices+1,low=prices-1,close=prices+.2,
        volume=1000.,setup=0.,oi6=.02,shock=1.3),index=times)
    frame.loc[times[0],"setup"] = 1
    rule = dict(horizon=96,conditions=[dict(feature="shock",operator="ge",threshold=1.)]) if extend else None
    external = run_engine({"SOL":frame},side=side,delay=delay,horizon=horizon,
        extensions={"SOL":rule} if extend else None,exit_mode="next_open")
    paper = broker(tmp_path)
    decision = signal()
    decision["signal"] = side
    decision["metadata"].update(entry_latency_bars=delay,exit_bars=horizon,
        candidate_id="LONG_FROZEN_CORE_69K" if side=="LONG" else "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
        candidate_version="synthetic_reference_v1",
        reference_exit=dict(version=VERSION,extension=rule))
    frame["oi_pct_6"],frame["shock_ratio"] = frame["oi6"],frame["shock"]
    for i,timestamp in enumerate(times):
        paper.process("SOL/USDT",timestamp,frame.iloc[i:i+1],decision if i==0 else None)
    assert len(paper.state["trades"]) == len(external["trades"]) == 1
    actual,expected = paper.state["trades"][0],external["trades"][0]
    for key in ("entry_time","exit_time"):
        assert pd.Timestamp(actual[key]) == pd.Timestamp(expected[key])
    for key in ("entry_price","exit_price","bars_held","exit_reason"):
        assert actual[key] == expected[key]
