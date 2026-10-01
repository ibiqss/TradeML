import pandas as pd
import pytest
from tests.test_delayed_entry_schedule import broker,candle,signal


def test_raw_reference_does_not_compound_previous_profit(tmp_path):
    instance=broker(tmp_path)
    instance.state["trades"]=[dict(pnl_usdt=200.,pnl_pct=200.)]
    times=pd.date_range("2026-09-01",periods=6,freq="h",tz="UTC")
    decision=signal()
    decision["metadata"].update(candidate_id="SHORT_CAUSAL_RANKER_SIDEWAYS_H96",candidate_version="v1")
    instance.process("SOL/USDT",times[0],candle(times[0]),decision)
    for t in times[1:]:
        events=instance.process("SOL/USDT",t,candle(t),None)
    opened=next(e for e in events if e["event_type"]=="research_paper_entry")
    assert opened["risk_equity_usdt"]==100.
    assert opened["fixed_reference_notional_usdt"]==100.
    assert opened["observation_mode"]=="RAW_FIXED_NOTIONAL"
    assert instance._calculate_pnl(opened,110.)["pnl_usdt"]==pytest.approx(10.)
