import pandas as pd
from pandas.testing import assert_frame_equal
from tools.run_shared_context_experiment import context_masks, contribution


def market(n=40):
    i=pd.date_range('2026-01-01',periods=n,freq='h',tz='UTC')
    return {s:pd.DataFrame({'close':[100.-x for x in range(n)]},index=i) for s in ('BTC','ETH','SOL')}


def test_lag_prefix_and_common_veto():
    f=market(); c=context_masks(f)
    prefix=context_masks({s:v.iloc[:20] for s,v in f.items()})
    for s in f:
        assert_frame_equal(c[s].iloc[:20],prefix[s])
        assert not c[s].known.iloc[:7].any()
        assert c[s].known.iloc[7:].all()
        assert not c[s].allow.any()
    # Changing the current close cannot affect this signal's context.
    for v in f.values(): v.iloc[-1,0]=99999.
    for s,v in context_masks(f).items(): assert_frame_equal(c[s],v)


def test_peer_and_interval_gap_unknown():
    f=market(); f['SOL']=f['SOL'].drop(f['SOL'].index[20])
    c=context_masks(f)
    # Missing current peer or missing return interval must not be neutral.
    assert not c['BTC'].known.iloc[20:28].any()


def test_contribution_identity():
    b=[dict(trade_id='a',net_return_bps=100.),dict(trade_id='b',net_return_bps=-70.)]
    c=[dict(trade_id='a',net_return_bps=90.),dict(trade_id='c',net_return_bps=40.)]
    d=contribution(b,c)
    assert d['net_delta']==100.
    assert sum(d[k] for k in ('removed_loser_benefit','removed_winner_cost','added_net','common_trade_delta'))==d['net_delta']
