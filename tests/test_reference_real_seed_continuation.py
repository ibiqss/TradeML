"""Engineering regression on the pinned launch seed, not strategy acceptance.

No trade/PnL, model selection or observation permission is produced. Optional
on hosts without the local retrospective launch data; skips are not PASS.
"""
import json
from pathlib import Path
import pandas as pd
import pytest
from deploy.reference_bootstrap import build,ROOT
from live_trading.core.reference_feature_state import ReferenceFeatureState,unpack


def test_actual_seed_last_hour_and_json_restart_match_batch():
    folder=ROOT/'data/reference_launch_tail'
    seed=folder/'feature_seed_20260908_17.json'
    if not seed.exists():
        pytest.skip('pinned retrospective launch data absent')
    expected=json.loads(seed.read_text(encoding='utf-8'))
    previous=build(ROOT,end='2026-09-08T16:00Z',rest_dir=folder/'rest_20260908_1946',
        flow_dir=folder/'microstructure',intraday_dir=folder/'intraday_flow_20260908_17')
    state=ReferenceFeatureState(json.loads(json.dumps(previous,allow_nan=False)))
    rows={symbol:unpack(values['raw']).iloc[-1:] for symbol,values in expected['symbols'].items()}
    result=state.append(rows,decision_at='2026-09-08T17:00Z')
    for symbol in ('BTC','ETH','SOL'):
        want=unpack(expected['symbols'][symbol]['features'])
        pd.testing.assert_frame_equal(result[symbol],want,check_freq=False,check_dtype=False,
            check_exact=False,rtol=1e-10,atol=1e-10)
        assert state.state['symbols'][symbol]['regime']==expected['symbols'][symbol]['regime']
    assert state.state['checkpoint']==expected['checkpoint']
