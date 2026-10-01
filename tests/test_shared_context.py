import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from analysis.strategy_factory.shared_context import Observation, snapshot, price_features, peer_features, FAMILIES


def bars(n=80):
    c = pd.Series([100. + i*.2 + (i%5)*.1 for i in range(n)]).to_numpy()
    return pd.DataFrame(dict(open=c, high=c+1, low=c-1, close=c, volume=10.),
                        index=pd.date_range('2026-01-01',periods=n,freq='h',tz='UTC'))


def test_prefix_invariance_and_close_labels():
    full=price_features(bars())
    assert_frame_equal(full.iloc[:45],price_features(bars().iloc[:45]))
    assert full.index[0] == bars().index[0]+pd.Timedelta(hours=1)
    assert full.return_24.iloc[:24].isna().all()


def test_missing_candle_rejected():
    with pytest.raises(ValueError,match='continuity'):
        price_features(bars().drop(bars().index[30]))


@pytest.mark.parametrize('mode', ['duplicate','naive','envelope','nan'])
def test_bad_prices_rejected(mode):
    f=bars()
    if mode=='duplicate': f=pd.concat([f,f.tail(1)])
    if mode=='naive': f.index=f.index.tz_localize(None)
    if mode=='envelope': f.iloc[3,f.columns.get_loc('high')]=1
    if mode=='nan': f.iloc[3,f.columns.get_loc('close')]=float('nan')
    with pytest.raises(ValueError): price_features(f)


def test_late_data_not_admitted_and_ingestion_does_not_refresh_it():
    t=pd.Timestamp('2026-01-01T12:00Z')
    cid='LONG_FROZEN_CORE_69K'
    late=Observation(1.,t,t+pd.Timedelta(minutes=5),'a'*64)
    result=snapshot(cid,'BTC',t,{'flow':late},{'flow':pd.Timedelta(hours=1)})
    assert result['issues']==['flow:NOT_YET_AVAILABLE']
    old=Observation(1.,t-pd.Timedelta(hours=5),t,'b'*64)
    result=snapshot(cid,'BTC',t,{'flow':old},{'flow':pd.Timedelta(hours=1)})
    assert result['issues']==['flow:STALE']


def test_missing_is_not_neutral_or_authorized():
    result=snapshot('SHORT_70K_TARGETED_CAUSAL_RANKER','ETH','2026-01-01T12:00Z',{},
                    {'oi':pd.Timedelta(hours=1)})
    assert result['status']=='NON_COMPARABLE' and result['values']=={}
    assert result['live_eligibility']=='BLOCKED'


def test_known_context_is_not_trade_permission():
    t='2026-01-01T12:00Z'
    r=snapshot('LONG_FROZEN_CORE_69K','SOL',t,{'flow':Observation(1.,t,t,'a'*64)},
               {'flow':pd.Timedelta(hours=1)})
    assert r['status']=='CONTEXT_AVAILABLE'
    assert r['observation_permission']=='NOT_EVALUATED'


def test_peer_missing_does_not_change_denominator():
    f=price_features(bars())
    peers={'BTC':f,'ETH':f,'SOL':f.drop(f.index[-1])}
    assert peer_features(peers)['BTC'].iloc[-1].isna().all()
    with pytest.raises(ValueError): peer_features({'BTC':f,'ETH':f})


def test_five_identities_three_families():
    from tools.rerun_five_registered import CONFIG
    assert set(FAMILIES)==set(CONFIG)
    assert len(set(FAMILIES.values()))==3
