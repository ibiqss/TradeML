import pandas as pd
from tools.rerun_five_registered import CONFIG, normalized


def test_frozen_five_identity_and_horizons():
    assert set(CONFIG) == {'LONG_FROZEN_CORE_69K','LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER','LONG_TRANSITION_BARRIER_PATH_CLASSIFIER','SHORT_70K_SIDEWAYS_FEATURE_GUARD','SHORT_70K_TARGETED_CAUSAL_RANKER'}
    assert CONFIG['SHORT_70K_SIDEWAYS_FEATURE_GUARD']['latency'] == dict(BTC=2,ETH=5,SOL=4)
    assert CONFIG['SHORT_70K_TARGETED_CAUSAL_RANKER']['h'] == 96
    assert CONFIG['LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER']['delay'] == 6
    assert CONFIG['LONG_TRANSITION_BARRIER_PATH_CLASSIFIER']['delay'] == 0


def test_normalization_preserves_raw_costs_and_availability():
    cid='SHORT_70K_TARGETED_CAUSAL_RANKER'
    idx=pd.date_range('2026-01-01',periods=4,freq='h',tz='UTC')
    frame=pd.DataFrame(index=idx)
    frame.attrs['_contract_regime_table']=pd.DataFrame({'regime_id':'TRANSITION'},index=idx)
    raw=dict(symbol='BTC',signal_time=idx[0].isoformat(),entry_time=idx[1].isoformat(),exit_time=idx[2].isoformat(),entry_price=100.,exit_price=99.,gross_return_bps=100.,net_return_bps=80.,fees_bps=10.,slippage_bps=10.)
    got=normalized([raw],cid,CONFIG[cid],{'BTC':frame})[0]
    assert got['signal_available_at']==idx[1].isoformat()
    assert got['outcome_available_at']==idx[3].isoformat()
    assert got['net_return_bps']==80.
    assert got['candidate_id']==cid
