from types import SimpleNamespace
import pandas as pd
import pytest
from live_trading.core.reference_feature_state import ReferenceFeatureState
from live_trading.core.reference_observation_cycle import ReferenceObservationCycle
from live_trading.core.runtime_store import RuntimeStore
from live_trading.strategies import StrategyDecision
from tests.test_reference_feature_state import long_sources


def test_missed_setups_are_audited_but_not_queued(tmp_path):
    raw=long_sources();opened=raw['BTC'].index[790]
    seed=ReferenceFeatureState.bootstrap({s:f.iloc[:790] for s,f in raw.items()},decision_at=opened,schema_hashes={}).state
    ids=('LONG_FROZEN_CORE_69K','SHORT_CAUSAL_RANKER_SIDEWAYS_H96','SHORT_CAUSAL_RANKER_TRANSITION_H96')
    bundles={c:dict(candidate_id=c,candidate_version='test',component=c,bundle_id=c) for c in ids}
    store=RuntimeStore(tmp_path)
    broker=SimpleNamespace(quote_observation=True,state=dict(lifecycles={}),bundles_by_component=bundles,
        runtime_store=store,path=tmp_path/'paper.json')
    broker._save=lambda:store.save_paper_state(broker.state)
    strategy=SimpleNamespace(bundles={c:(None,b) for c,b in bundles.items()},
        analyze_candidates_for_symbol=lambda f,s:{c:StrategyDecision(signal='LONG',reason='synthetic',metadata=dict(component=c)) for c in ids})
    cycle=ReferenceObservationCycle(None,broker,strategy,seed)
    rows={s:f.iloc[790:791] for s,f in raw.items()}
    events=cycle.recover_flat_hour(rows,recovered_at='2026-09-09T00:00Z')
    assert len(events)==9 and len(store.recent_events())==9
    assert all(e['mode']=='RECOVERED_HYPOTHETICAL' and not e['live_entry_created'] for e in events)
    assert broker.state['lifecycles']=={}
    assert store.load_paper_state()['reference_feature_state']['checkpoint']==(opened+pd.Timedelta(hours=1)).isoformat()
    broker.state['lifecycles']['open']=dict(open=dict(price=100))
    with pytest.raises(RuntimeError,match='OPEN_LIFECYCLE'):
        cycle.recover_flat_hour(rows,recovered_at='2026-09-09T00:00Z')
