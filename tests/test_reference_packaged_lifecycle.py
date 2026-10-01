"""Production parameter builder -> broker admission -> quotes -> restart.

Signals/prices and bundle-loader replacement exist only in these temporary
tests. No fabricated setup is written to any research or observation ledger.
"""
import copy
import json

import pandas as pd
import pytest

from analysis.strategy_factory.three_reference_launch_audit import bundle_parameters, IDS, PREP
from live_trading.core.reference_contract import validate_raw_bundle
from live_trading.core.config import BotConfig
from live_trading.core.risk_engine import RiskEngine
from live_trading.core.research_paper import ResearchPaperBroker
from live_trading.core.runtime_store import RuntimeStore
from tests.test_delayed_entry_schedule import candle


def bundles():
    return {cid:dict(candidate_id=cid,candidate_version='synthetic_v1',component='reference::'+cid,
        side='LONG' if cid==IDS[0] else 'SHORT',symbols=['BTCUSDT','ETHUSDT','SOLUSDT'],
        strategy_parameters=bundle_parameters(cid),execution_profile=dict(timeframe='1h',leverage=1.,
            entry_latency_bars=4 if cid==IDS[0] else 0,horizon_bars=48 if cid==IDS[0] else 96)) for cid in IDS}


@pytest.mark.parametrize('index',[0,1,2])
def test_old_release_must_fail_before_observation(index):
    from pathlib import Path
    root=Path(__file__).parents[1]
    old=json.loads((root/f'analysis/runs/reference-shadow-20260909v2_{index}/shadow_bundle.json').read_text())
    with pytest.raises(ValueError,match='checkpoint exit contract missing'):
        validate_raw_bundle(old)


@pytest.mark.parametrize('candidate',IDS)
@pytest.mark.parametrize('symbol',['BTC','ETH','SOL'])
def test_signed_parameter_shape_can_enter_exit_and_restart(tmp_path,monkeypatch,candidate,symbol):
    from live_trading.core import research_paper
    roster=bundles()
    monkeypatch.setattr(research_paper,'load_shadow_bundle',lambda path,**kwargs:copy.deepcopy(roster[path]))
    monkeypatch.setattr(research_paper,'pipeline_freeze',lambda:dict(status='TEST_ONLY',allow_new_shadow_signals=True))
    config=BotConfig();config.reference_bundle_paths=list(IDS);config.research_paper_enabled=True
    # Simulate the actual worker's shared owner, not an unowned broker DB.
    owner=RuntimeStore(tmp_path);owner.acquire_owner()
    def make():
        return ResearchPaperBroker(tmp_path,RiskEngine(config,state_file=tmp_path/'risk.json'),
                                   quote_observation=True,runtime_store=owner)
    paper=make()
    assert paper.runtime_store is owner
    assert set(config.research_paper_components)=={b['component'] for b in roster.values()}
    bundle=roster[candidate];params=bundle['strategy_parameters']
    recipe=json.loads((PREP/candidate.lower()/'recipe.json').read_text())
    validate_raw_bundle(bundle,recipe=recipe)
    t=pd.Timestamp('2026-09-08T00:00:00Z')
    signal=dict(signal=bundle['side'],metadata=dict(shadow_only=True,component=bundle['component'],
        candidate_id=candidate,candidate_version='synthetic_v1',context_fresh=True,
        decision_available_at=(t+pd.Timedelta(hours=1,seconds=3)).isoformat()))
    delay=bundle['execution_profile']['entry_latency_bars']
    expected_horizon=48 if candidate==IDS[0] and symbol=='ETH' else 96
    for index in range(delay+expected_horizon+1):
        at=t+pd.Timedelta(hours=index)
        clock=at+pd.Timedelta(hours=1,seconds=3)
        frame=candle(at);frame['oi_pct_6']=.02;frame['shock_ratio']=1.3
        frame.attrs['three_reference_feature_contract']=dict(decision_available_at=clock.isoformat())
        paper.process(symbol+'/USDT',at,frame,signal if index==0 else None)
        quoted=(clock+pd.Timedelta(seconds=1)).isoformat()
        paper.process_observed_quotes({symbol+'USDT':dict(event_time=quoted,received_at=quoted,bids=[[99.,10.]],asks=[[100.,10.]])},now=quoted)
        if index==delay+1:
            assert len(paper._all_open_positions())==1
            paper=make()  # Read the pending/open lifecycle back from SQLite.
    assert len(paper.state['trades'])==1
    trade=paper.state['trades'][0]
    assert trade['side']==bundle['side']
    assert trade['bars_held']==expected_horizon
    assert pd.Timestamp(trade['entry_time'])==t+pd.Timedelta(hours=delay+1,seconds=4)
    assert pd.Timestamp(trade['exit_time'])==t+pd.Timedelta(hours=delay+1+expected_horizon,seconds=4)
    assert trade['reference_pause']==params.get('reference_pause')
    assert trade['stop_price'] is None and trade['target_price'] is None
    assert trade['cost_status']=='COST_INCOMPLETE'
    assert not paper._all_open_positions()
    owner.release_owner()


def test_raw_recipe_drift_is_not_silently_adopted():
    bundle=bundles()[IDS[0]]
    recipe=json.loads((PREP/IDS[0].lower()/'recipe.json').read_text())
    recipe['extensions']['BTC']['conditions'][0]['threshold']+=1
    with pytest.raises(ValueError,match='recipe extension mismatch'):
        validate_raw_bundle(bundle,recipe=recipe)
