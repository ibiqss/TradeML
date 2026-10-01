import json
import numpy as np
import pandas as pd
import pytest
from tests.test_reference_features import sources
from live_trading.core.reference_feature_state import ReferenceFeatureState,unpack
from live_trading.core.reference_features import build_closed_features
from live_trading.strategies.three_reference import short_features


def long_sources():
    raw=sources()
    for symbol,frame in raw.items():
        second=frame.copy()
        second.index+=pd.Timedelta(hours=400)
        for name in second:
            if name.endswith("_available_at"):
                second[name]+=pd.Timedelta(hours=400)
        raw[symbol]=pd.concat([frame,second])
    return raw


def test_bounded_state_and_restart_match_full_history():
    raw=long_sources()
    start=790
    at=raw["BTC"].index[start]
    runtime=ReferenceFeatureState.bootstrap({s:f.iloc[:start] for s,f in raw.items()},decision_at=at,schema_hashes={})
    for i in range(start,800):
        at=raw["BTC"].index[i]+pd.Timedelta(hours=1)
        runtime=ReferenceFeatureState(json.loads(json.dumps(runtime.state)))
        actual=runtime.append({s:f.iloc[i:i+1] for s,f in raw.items()},decision_at=at)
        expected=build_closed_features(raw,decision_at=at,schema_hashes={})
        for symbol in raw:
            assert len(actual[symbol])==512
            np.testing.assert_allclose(short_features(actual[symbol]).tail(100),short_features(expected[symbol]).tail(100),
                                       rtol=1e-9,atol=1e-9,equal_nan=True)
            assert actual[symbol].regime_id.iloc[-1]==expected[symbol].regime_id.iloc[-1]


def test_gap_does_not_advance_state():
    raw=long_sources()
    at=raw["BTC"].index[790]
    runtime=ReferenceFeatureState.bootstrap({s:f.iloc[:790] for s,f in raw.items()},decision_at=at,schema_hashes={})
    before=json.dumps(runtime.state,sort_keys=True)
    with pytest.raises(RuntimeError,match="checkpoint"):
        runtime.append({s:f.iloc[791:792] for s,f in raw.items()},decision_at=at+pd.Timedelta(hours=2))
    assert json.dumps(runtime.state,sort_keys=True)==before


def test_full_price_seed_matches_without_full_old_context():
    raw=long_sources()
    at=raw["BTC"].index[-1]+pd.Timedelta(hours=1)
    compact=ReferenceFeatureState.bootstrap_from_price_history(raw,{s:f.tail(512) for s,f in raw.items()},
        decision_at=at,schema_hashes={})
    expected=build_closed_features(raw,decision_at=at,schema_hashes={})
    for symbol in raw:
        actual=unpack(compact.state["symbols"][symbol]["features"])
        np.testing.assert_allclose(short_features(actual).tail(100),short_features(expected[symbol]).tail(100),
            rtol=1e-9,atol=1e-9,equal_nan=True)
        assert compact.state["price_seed_lineage"][symbol]["rows"]==800
