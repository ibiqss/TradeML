import json
import pandas as pd
import pytest
from live_trading.core.reference_decision_evidence import encode,decode


def test_exact_decision_inputs_are_recoverable_not_just_hashes():
    frame=pd.DataFrame(dict(close=[100.,101.],oi_pct_6=[float('nan'),.02]),index=pd.date_range('2026-09-09',periods=2,freq='h',tz='UTC'))
    frame.attrs['three_reference_feature_contract']=dict(schema_version='three_reference_features_v1')
    packed=encode(frame)
    assert decode(packed)==json.loads(frame.to_json(orient='split',date_format='iso'))
    assert packed['feature_contract']==frame.attrs['three_reference_feature_contract']
    with pytest.raises(ValueError,match='hash mismatch'):
        decode(dict(packed,sha256='0'*64))
    with pytest.raises(ValueError,match='length mismatch'):
        decode(dict(packed,uncompressed_bytes=1))
