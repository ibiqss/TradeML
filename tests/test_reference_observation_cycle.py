from copy import deepcopy
from types import SimpleNamespace
import pandas as pd
import pytest
from live_trading.strategies import StrategyDecision
from live_trading.core.reference_feature_state import ReferenceFeatureState
from live_trading.core.reference_observation_cycle import ReferenceObservationCycle
from tests.test_reference_feature_state import long_sources


def setup_cycle(monkeypatch,fail=False,signal=False):
    raw=long_sources()
    at=raw['BTC'].index[790]
    seed=ReferenceFeatureState.bootstrap({s:f.iloc[:790] for s,f in raw.items()},decision_at=at,schema_hashes={}).state
    ids=('LONG_FROZEN_CORE_69K','SHORT_CAUSAL_RANKER_SIDEWAYS_H96','SHORT_CAUSAL_RANKER_TRANSITION_H96')
    bundles={c:dict(candidate_id=c,candidate_version='synthetic',bundle_id=c,component=c) for c in ids}
    broker=SimpleNamespace(quote_observation=True,state={},bundles_by_component=bundles)
    calls=[]
    def commit(items,feature_checkpoint):
        calls.append(items)
        if fail: raise OSError('simulated persistence failure')
        broker.state['reference_feature_state']=deepcopy(feature_checkpoint)
        return ['committed']
    broker.process_batch=commit
    def decisions(frame,symbol):
        return {c:StrategyDecision(signal='LONG' if signal else None,
            reason='frozen_reference_setup' if signal else 'setup_false',metadata=dict(component=c)) for c in ids}
    strategy=SimpleNamespace(bundles={c:(None,b) for c,b in bundles.items()},analyze_candidates_for_symbol=decisions)
    monkeypatch.setattr('live_trading.core.reference_observation_cycle.synchronous_hour',
        lambda *args,**kwargs:{s:f.iloc[790:791] for s,f in raw.items()})
    return ReferenceObservationCycle(None,broker,strategy,seed),calls,at


def test_three_peer_nine_decisions_and_checkpoint_share_commit(monkeypatch):
    cycle,calls,at=setup_cycle(monkeypatch)
    assert cycle.advance(now=at+pd.Timedelta(hours=1))==['committed']
    assert len(calls)==1 and len(calls[0])==3
    assert all(len(item['shadow_decision'])==3 for item in calls[0])
    assert cycle.features.state==cycle.broker.state['reference_feature_state']


def test_commit_failure_latches_until_durable_restart(monkeypatch):
    cycle,calls,at=setup_cycle(monkeypatch,fail=True)
    previous=deepcopy(cycle.features.state)
    with pytest.raises(OSError): cycle.advance(now=at+pd.Timedelta(hours=1))
    assert cycle.features.state==previous
    with pytest.raises(RuntimeError,match='RECONCILIATION'):
        cycle.advance(now=at+pd.Timedelta(hours=1))
    assert len(calls)==1


def test_semantic_decision_and_paper_intent_ids_are_replay_stable(monkeypatch):
    first,first_calls,at=setup_cycle(monkeypatch,signal=True)
    second,second_calls,_=setup_cycle(monkeypatch,signal=True)
    first.advance(now=at+pd.Timedelta(hours=1))
    second.advance(now=at+pd.Timedelta(hours=1))
    def identities(calls):
        return {(item['symbol'],decision['metadata']['component']):(
            decision['metadata']['decision_id'],decision['metadata']['paper_intent_id'])
            for item in calls[0] for decision in item['shadow_decision']}
    assert identities(first_calls)==identities(second_calls)
    assert len(set(identities(first_calls).values()))==9
