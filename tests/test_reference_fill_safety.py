import pandas as pd
import pytest
from tests.test_delayed_entry_schedule import broker, candle, signal


@pytest.mark.parametrize("side,stop,opening",[("LONG",95.,90.),("SHORT",105.,110.)])
def test_paper_stop_gap_uses_adverse_open_then_one_slippage(tmp_path,side,stop,opening):
    instance=broker(tmp_path)
    times=pd.date_range("2026-09-01",periods=6,freq="h",tz="UTC")
    decision=signal()
    decision["signal"]=side
    instance.process("SOL/USDT",times[0],candle(times[0]),decision)
    for t in times[1:]:
        instance.process("SOL/USDT",t,candle(t),None)
    instance._activate_lifecycle("SOL/USDT","clock_test")
    instance.state["open"].update(stop_price=stop,slippage_bps_per_side=10.)
    event=instance._intrabar_exit(dict(timestamp=(times[-1]+pd.Timedelta(hours=1)).isoformat(),
        open=opening,high=opening+1,low=opening-1,close=opening))[0]
    assert event["raw_exit_price"]==opening
    assert event["exit_price"]==pytest.approx(opening*(.999 if side=="LONG" else 1.001))
    assert event["stop_trigger_price"]==stop
    assert event["stop_gap_bps"]==pytest.approx(500.)


def test_short_excursion_uses_linear_entry_notional(tmp_path):
    instance=broker(tmp_path)
    instance.state["open"]={"side":"SHORT","entry_price":100.}
    instance._update_excursion({"high":110.,"low":80.,"close":90.})
    assert instance.state["open"]["mfe_pct"]==pytest.approx(20.)
    assert instance.state["open"]["mae_pct"]==pytest.approx(-10.)
