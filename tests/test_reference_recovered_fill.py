import asyncio
from types import SimpleNamespace
import pandas as pd
import pytest
from live_trading.core.reference_recovered_fill import estimate
from tests.test_reference_observed_broker import broker,decision
from tests.test_delayed_entry_schedule import candle


def test_recovery_entry_is_estimated_and_keeps_receipt_clock(tmp_path):
    instance=broker(tmp_path)
    when=pd.Timestamp('2026-09-01T00:00Z')
    instance.process('SOL/USDT',when,candle(when),decision())
    key=next(iter(instance.state['lifecycles']))
    pending=instance.state['lifecycles'][key]['pending']
    async def get(*args,**kwargs):
        return [dict(a=9,T=int(pd.Timestamp('2026-09-01T01:00:04Z').timestamp()*1000),p='100')]
    fill=asyncio.run(estimate(SimpleNamespace(get=get),pending,action='ENTRY',recovered_at='2026-09-01T03:00Z'))
    assert fill['fill_type']=='RECOVERED_ESTIMATED_FILL'
    assert fill['vwap']==pytest.approx(100.05 if pending['side']=='LONG' else 99.95)
    events=instance.process_observed_quotes({},now=fill['fill_time'],recovered_fills={(key,'ENTRY'):fill})
    assert events[0]['observed_entry_fill']['recovered_at']=='2026-09-01T03:00:00+00:00'
    assert events[0]['fill_quality']=='RECOVERED_ESTIMATED_FILL'
    restored=broker(tmp_path)
    assert restored.process_observed_quotes({},now=fill['fill_time'],recovered_fills={(key,'ENTRY'):fill})==[]


def test_empty_history_never_means_a_filled_order():
    async def get(*args,**kwargs): return []
    subject=dict(symbol='BTCUSDT',side='LONG',entry_due_at='2026-09-01T01:00Z',decision_available_at='2026-09-01T01:00:03Z')
    result=asyncio.run(estimate(SimpleNamespace(get=get),subject,action='ENTRY',recovered_at='2026-09-01T03:00Z'))
    assert result['status']=='UNRESOLVED'
