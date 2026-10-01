import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from analysis.strategy_factory.context_short_mechanisms import features,peers,signals,FAMILIES,delayed_asof


def data():
    idx=pd.date_range('2026-01-01',periods=130,freq='h',tz='UTC'); c=100+np.sin(np.arange(130)/5)
    f=pd.DataFrame(dict(open=c+.1,high=c+1,low=c-1,close=c,volume=100.,taker_buy_volume=45.),index=idx)
    oi=pd.Series(1000+np.arange(130),index=idx); funding=pd.Series(.0001,index=idx[::8])
    return f,oi,funding


def test_raw_feature_prefix():
    f,oi,fund=data(); full=features(f,oi,fund)
    prefix=features(f.iloc[:90],oi.iloc[:90],fund.loc[fund.index<f.index[90]])
    assert_frame_equal(full.iloc[:90],prefix)


@pytest.mark.parametrize('family',list(FAMILIES))
def test_signal_prefix(family):
    f,oi,fund=data(); frames=peers({s:features(f,oi,fund) for s in ('BTC','ETH','SOL')}); x=frames['BTC']
    e=pd.Series(True,index=x.index)
    assert_frame_equal(signals(x,family,e).iloc[:90],signals(x.iloc[:90],family,e.iloc[:90]))


def test_stale_and_future_source_never_filled():
    idx=pd.date_range('2026-01-01',periods=6,freq='h',tz='UTC')
    s=pd.Series([10.,99.],index=idx[[0,5]])
    x=delayed_asof(s,idx)
    assert pd.isna(x.iloc[0]) and x.iloc[1]==10 and x.iloc[2]==10
    assert x.iloc[3:].isna().all()


def test_missing_peer_blocks_basket():
    f,oi,fund=data(); x=features(f,oi,fund)
    frames=peers({'BTC':x.copy(),'ETH':x.copy(),'SOL':x.iloc[:-1].copy()})
    assert pd.isna(frames['BTC'].basket24.iloc[-1])
