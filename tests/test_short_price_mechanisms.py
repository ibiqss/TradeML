import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from analysis.strategy_factory.short_price_mechanisms import signals


def frame():
    n=70
    return pd.DataFrame(dict(open=np.full(n,100.),high=np.full(n,101.),low=np.full(n,99.),close=np.full(n,100.),volume=np.ones(n),atr_14=np.ones(n)),
                        index=pd.date_range('2026-01-01',periods=n,freq='h',tz='UTC'))


def candle(f,i,o,h,l,c):
    f.loc[f.index[i],['open','high','low','close']]=[o,h,l,c]


def test_auction_needs_next_candle_confirmation():
    f=frame(); candle(f,30,101,103,100,100.5); candle(f,31,100.5,101,98,99)
    s=signals(f,'failed_auction',24)
    assert not s.signal.iloc[30] and s.signal.iloc[31]
    assert s.setup_stop.iloc[31]==103 and s.setup_index.iloc[31]==30


def test_breakdown_requires_retest_not_just_price_drop():
    f=frame(); candle(f,30,100,100,97,98); candle(f,31,98,98.5,96,97); candle(f,32,98.5,99.5,96,97)
    s=signals(f,'breakdown_retest',24)
    assert not s.signal.iloc[31] and s.signal.iloc[32]


@pytest.mark.parametrize('kind',['failed_auction','breakdown_retest'])
def test_prefix_and_gap(kind):
    f=frame(); candle(f,30,101,103,100,100.5); candle(f,31,100.5,101,98,99)
    assert_frame_equal(signals(f,kind,24).iloc[:40],signals(f.iloc[:40],kind,24))
    missing=f.drop(f.index[29]); assert not signals(missing,kind,24).signal.iloc[:40].any()


def test_expired_setup_not_confirmed():
    f=frame(); candle(f,30,101,103,99,100.5)
    candle(f,34,100,100,97,98)
    assert not signals(f,'failed_auction',24).signal.iloc[34]


def test_shared_engine_uses_setup_stop_on_entry_candle():
    from tools.research_new_short_mechanisms import profile,exit_spec
    from analysis.strategy_factory.research_experiment import replay_events
    f=frame(); f['setup_high']=103.
    candle(f,32,100,105,99,101)
    rows=replay_events(f,[31],side='SHORT',profile=profile(24),exit_spec=exit_spec(24),latency_bars=0,timeframe='1h')
    assert len(rows)==1 and rows[0]['exit_index']==32
    assert rows[0]['exit_price']==103.25


def test_window_scheduler_does_not_block_by_max_horizon():
    from tools.research_new_short_mechanisms import schedule
    t=pd.Timestamp('2026-01-01T00:00Z')
    rows=[dict(symbol='BTC',signal_available_at=(t+pd.Timedelta(hours=h)).isoformat(),outcome_available_at=(t+pd.Timedelta(hours=h+1)).isoformat()) for h in (0,1,2)]
    assert len(schedule(rows,t,t+pd.Timedelta(days=7)))==3
