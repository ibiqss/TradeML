import copy
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import pytest
from analysis.strategy_factory.mechanism_pipeline import contracts as c, signals as s, store, evaluate as e


def proposal():
    condition=dict(left=dict(feature="return_3",lag=0),op="ge",right=-1.)
    return dict(schema_version="mechanism_proposal_v1",proposal_id="test_mechanism",regime="SIDEWAYS_LOWVOL",
                title="Synthetic fixture",hypothesis="Synthetic mechanism only",expected_path="Synthetic continuation",falsification="No return in evaluation",
                setup=condition,trigger=copy.deepcopy(condition),confirmation=copy.deepcopy(condition),
                invalidation=dict(left=dict(feature="return_3",lag=0),op="lt",right=-1.),horizon_bars=24)


def raw(n=1500):
    t=pd.date_range("2024-01-01",periods=n,freq="h",tz="UTC")
    x=np.arange(n);price=100+np.sin(x/7)+x*.001
    f=pd.DataFrame(dict(open=price,high=price+1,low=price-1,close=price+.1,volume=100.,flow_delta_raw=.1,open_interest=10000+x,funding_rate_raw=.0001),index=t)
    return {coin:f.copy() for coin in ("BTC","ETH","SOL")}


@pytest.mark.parametrize("field,value",[("python","import os"),("gates",{}),("side","SHORT"),("data_path","x"),("cost",0)])
def test_no_executable_or_gate_override(field,value):
    p=proposal();p[field]=value
    with pytest.raises(ValueError):c.validate(p,dict(allowed_horizons=[24]))


@pytest.mark.parametrize("lag",[-1,169,1.5,True])
def test_no_future_or_invalid_lag(lag):
    p=proposal();p["setup"]["left"]["lag"]=lag
    with pytest.raises(ValueError):c.validate(p,dict(allowed_horizons=[24]))


def test_unknown_feature_requires_maintainer():
    p=proposal();p["setup"]["left"]["feature"]="final_mfe"
    with pytest.raises(ValueError,match="CAPABILITY_REQUIRED"):c.validate(p,dict(allowed_horizons=[24]))


def test_train_quantile_no_future_and_purged():
    frames=s.build_features(raw());p=proposal()
    for f in frames.values():f["regime_id"]="SIDEWAYS_LOWVOL"
    p["setup"]["right"]=dict(feature="return_3",lag=0,quantile=.7)
    start=frames["BTC"].index[400];cut=frames["BTC"].index[900]
    a=s.fit_thresholds(p,frames,start,cut,24)
    for f in frames.values():f.loc[cut:,"return_3"]=9999
    assert a==s.fit_thresholds(p,frames,start,cut,24)
    assert all(pd.Timestamp(v["latest_possible_outcome"])<cut for v in a.values())


def test_prefix_and_nan_invalidation_fail_closed():
    r=raw();f=s.build_features(r);p=proposal();train=s.fit_thresholds(p,f,f['BTC'].index[400],f['BTC'].index[900],24)
    assert s.prefix_audit(r,p,train,[f['BTC'].index[1000]])['status']=='PASS'
    for frame in f.values():frame['regime_id']='SIDEWAYS_LOWVOL'
    p['invalidation']['left']=dict(feature='oi_change_6',lag=2)
    f['BTC'].loc[f['BTC'].index[1000],'oi_change_6']=np.nan
    assert not s.generate(p,f,train)['BTC'].iloc[1002]


def test_asof_no_future_no_stale():
    t=pd.date_range('2025-01-01',periods=3,freq='h',tz='UTC')
    events=pd.DataFrame(dict(value=[4.,9.]),index=t[[0,2]].as_unit('us'))
    t=t.as_unit('ns')
    result=s.asof_series(events,t,column='value',max_age=pd.Timedelta(minutes=10))
    assert result.iloc[0]==4 and pd.isna(result.iloc[1]) and result.iloc[2]==9


def test_gap_blocks():
    with pytest.raises(ValueError,match='gap'):s.check_grid(raw(50)['BTC'].drop(raw(50)['BTC'].index[10]))


def campaign(tmp_path,budget=2):
    value=dict(policy=dict(campaign_id='fixture_campaign',max_proposals=budget,allowed_horizons=[24]),seal_hash='fixture')
    with store.db(tmp_path) as con:con.execute('INSERT INTO campaigns VALUES (?,?)',('fixture_campaign','fixture'))
    return value


def test_failure_consumes_budget_and_renamed_duplicate_blocked(tmp_path):
    a=campaign(tmp_path,1);p=proposal();store.claim(a,p,tmp_path)
    store.finish('fixture_campaign',p['proposal_id'],'ERROR',dict(error='fixture'),tmp_path)
    p['proposal_id']='different_name'
    with pytest.raises(ValueError,match='duplicate'):store.claim(a,p,tmp_path)
    p['setup']['right']=.1
    with pytest.raises(ValueError,match='BUDGET'):store.claim(a,p,tmp_path)
    assert store.status('fixture_campaign',tmp_path)[0]['status']=='ERROR'


def test_concurrent_claim_once(tmp_path):
    a=campaign(tmp_path)
    def claim(_):
        try:store.claim(a,proposal(),tmp_path);return True
        except ValueError:return False
    with ThreadPoolExecutor(2) as pool:assert sum(pool.map(claim,range(2)))==1


def test_canonical_backtrader_dense_signals():
    f=raw(130);signals={k:pd.Series(True,index=v.index) for k,v in f.items()}
    start,end=f['BTC'].index[[0,-1]]
    rows=e.replay(f,signals,24,begin=start,end=end)
    result=e.bt_parity(f,signals,24,start,end,rows)
    assert result['status']=='PASS',result
    assert len(rows)>0
    path=e.joint_path(rows,f,start,end)
    assert path.sum()==pytest.approx(sum(r['net_return_bps'] for r in rows))


def test_bootstrap_deterministic_and_raw_units():
    series=pd.Series(np.sin(np.arange(400)/8)+.1)
    a=e.block_bootstrap(series,10000,42)
    assert a==e.block_bootstrap(series,10000,42)
    assert a['runs']==10000 and 'not wallet' in a['scope']


def test_receipt_required():
    from analysis.strategy_factory.mechanism_pipeline.runner import verify_authority
    with pytest.raises(ValueError,match='receipt'):verify_authority({})


def test_execute_synthetic_mechanism_without_registration(tmp_path):
    from analysis.strategy_factory.mechanism_pipeline import runner
    r=raw(1800);start=r['BTC'].index[400];end=r['BTC'].index[-1]
    rates={k:pd.DataFrame(dict(funding_rate=.0001,mark_price=100.),index=pd.date_range(r['BTC'].index[0]-pd.Timedelta(hours=8),end+pd.Timedelta(hours=8),freq='8h')) for k in r}
    policy=dict(campaign_id='fixture_campaign',symbols=['BTC','ETH','SOL'],start=start.isoformat(),end=end.isoformat(),allowed_horizons=[24],
                cost_scenarios=dict(S0=0,S1=20,S2=50,S3=100,S4=200),minimum_feature_coverage=.99,minimum_evaluation_trades=80,minimum_pf=1.2,
                bootstrap_runs=10000,random_runs=100,seed=42,max_proposals=2)
    a=campaign(tmp_path);a['policy']=policy
    p=proposal()
    result=runner.execute(a,p,r,rates,{},policy,lambda *args:None)
    assert result['engine_parity']['status']=='PASS'
    assert store.status('fixture_campaign',tmp_path)==[]


def test_funding_signed_settlement_mark_and_gap():
    from analysis.strategy_factory.mechanism_pipeline.data import funding_for_trade
    f=raw(50)['BTC'];idx=pd.date_range(f.index[0],periods=7,freq='8h')
    rates=pd.DataFrame(dict(funding_rate=.001,mark_price=120.),index=idx)
    row=dict(entry_time=f.index[1].isoformat(),outcome_available_at=f.index[17].isoformat(),entry_price=100.,side='LONG')
    assert funding_for_trade(row,rates,f)==pytest.approx(-24.)
    row['side']='SHORT';assert funding_for_trade(row,rates,f)==pytest.approx(24.)
    with pytest.raises(ValueError,match='gap'):funding_for_trade(row,rates.drop(idx[1]),f)


def test_funding_nominal_schedule_jitter_is_not_false_gap():
    from analysis.strategy_factory.mechanism_pipeline.data import funding_for_trade
    f=raw(50)['BTC'];idx=pd.date_range(f.index[0],periods=7,freq='8h')
    jitter=idx + pd.to_timedelta([0,1,2,3,4,5,6],unit='ms')
    rates=pd.DataFrame(dict(funding_rate=.001,mark_price=120.),index=jitter)
    row=dict(entry_time=f.index[1].isoformat(),outcome_available_at=f.index[17].isoformat(),entry_price=100.,side='LONG')
    assert np.isfinite(funding_for_trade(row,rates,f))


def test_missing_past_invalidation_is_not_permission():
    frames=s.build_features(raw());p=proposal()
    for frame in frames.values():frame['regime_id']='SIDEWAYS_LOWVOL'
    fit=s.fit_thresholds(p,frames,frames['BTC'].index[400],frames['BTC'].index[900],24)
    p['invalidation']=dict(within=8,rule=dict(left=dict(feature='oi_change_6',lag=0),op='lt',right=-1))
    frames['BTC'].loc[frames['BTC'].index[1000],'oi_change_6']=np.nan
    signal=s.generate(p,frames,fit)['BTC']
    assert not signal.iloc[1000:1008].any()


def test_run_rejects_new_v1_before_claiming_campaign_budget(tmp_path,monkeypatch):
    from analysis.strategy_factory.mechanism_pipeline import runner
    p=proposal();a=campaign(tmp_path)
    a['policy'].update(symbols=['BTC','ETH','SOL'],start='2024-01-01T00:00:00Z',end='2025-12-31T00:00:00Z',cost_scenarios=dict(S0=0,S1=20,S2=50,S3=100,S4=200),seed=1)
    monkeypatch.setattr(store,'load_campaign',lambda *args,**kwargs:a)
    proposal_path=store.write(tmp_path/'proposal.json',p)
    with pytest.raises(ValueError,match='CAPABILITY_REQUIRED'):
        runner.run('fixture_campaign',proposal_path,tmp_path)
    assert store.status('fixture_campaign',tmp_path)==[]


def test_sealed_policy_rejects_weakening_before_io(tmp_path):
    policy=json.loads((store.ROOT/'analysis/strategy_factory/mechanism_pipeline/long_gaps.policy.json').read_text())
    policy['minimum_pf']=1.0
    with pytest.raises(ValueError,match='weakened'):store.seal(policy,tmp_path)


def test_new_identity_cannot_use_legacy_packaging(tmp_path):
    from analysis.strategy_factory.research_orchestrator import build_research_run
    from analysis.pipeline_contracts import ExecutionProfile
    bp=store.write(tmp_path/'bp.json',{})
    with pytest.raises(ValueError,match='receipt'):
        build_research_run(root=tmp_path,candidate_id='MECH_LONG_TEST',candidate_version='v1',blueprint_path=bp,report_paths=[],ledger_paths=[],data_snapshot_id='x',context_snapshot_id=None,execution_profile=ExecutionProfile(),parameters={})
