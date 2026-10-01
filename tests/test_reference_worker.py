import json
from pathlib import Path
import pytest
from live_trading.reference_worker import ReferenceWorker,load_seed,event_message


def test_disabled_activation_cannot_construct_broker_or_state(tmp_path):
    activation=tmp_path/'activation.json'
    activation.write_text(json.dumps(dict(schema_version='shadow_activation_v1',enabled=False)))
    runtime=tmp_path/'runtime'
    with pytest.raises(ValueError,match='activation disabled'):
        ReferenceWorker(directory=runtime,activation=activation,manifest=tmp_path/'missing',seed=tmp_path/'missing',seed_hash='wrong')
    assert not runtime.exists()


def test_corrupt_seed_is_rejected(tmp_path):
    path=tmp_path/'seed.json';path.write_text('{}')
    with pytest.raises(ValueError,match='hash mismatch'):load_seed(path,'0'*64)


def test_notifications_ignore_arbitrary_errors_and_metadata():
    assert event_message(dict(event_type='error',payload_json=json.dumps(dict(error='secret')))) is None
    row=dict(event_type='research_paper_entry',payload_json=json.dumps(dict(candidate_id='LONG_FROZEN_CORE_69K',symbol='BTCUSDT',side='LONG',entry_price=100.,secret='hidden')))
    category,text=event_message(row)
    assert category=='ENTRY' and 'hidden' not in text and 'gerçek emir değil' in text


def test_notifications_unwrap_durable_lifecycle_event_envelope():
    # RuntimeStore persists lifecycle events as {pending, open, event}.
    # Notification parsing must support that canonical shape as well as the
    # legacy direct payload without changing the event contract.
    payload={
        'pending': None,
        'open': {
            'candidate_id': 'SHORT_CAUSAL_RANKER_TRANSITION_H96',
            'symbol': 'ETH/USDT',
            'side': 'SHORT',
            'entry_price': 2460.99,
        },
        'event': {
            'event_type': 'research_paper_entry',
            'candidate_id': 'SHORT_CAUSAL_RANKER_TRANSITION_H96',
            'symbol': 'ETH/USDT',
            'side': 'SHORT',
            'entry_price': 2460.99,
        },
    }
    row=dict(event_type='research_paper_entry',payload_json=json.dumps(payload))
    category,text=event_message(row)
    assert category=='ENTRY'
    assert 'SHORT_CAUSAL_RANKER_TRANSITION_H96' in text
    assert 'ETH/USDT SHORT @ 2460.9900' in text
