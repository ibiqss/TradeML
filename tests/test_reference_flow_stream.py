from copy import deepcopy
import pytest
from live_trading.core.reference_flow_stream import ReferenceFlowStream, AggregateGap


def event(i, t, **changes):
    value=dict(a=i,T=t,p="100",q="100",m=False)
    value.update(changes)
    return value


def test_partial_hour_then_complete_hour_and_restart():
    flow=ReferenceFlowStream()
    assert flow.accept(event(100,500))==[]
    first=flow.accept(event(101,3600000))
    assert first[0]["coverage_verified"] is False
    flow=ReferenceFlowStream(flow.state)
    assert flow.accept(event(101,3600000))==[]
    full=flow.accept(event(102,7200000))
    assert full[0]["coverage_verified"] is True
    assert full[0]["agg_trade_quote_volume"]==10000
    assert full[0]["agg_large_buy_quote_10k"]==10000


def test_gap_blocks_without_mutation_then_repair():
    flow=ReferenceFlowStream()
    flow.accept(event(10,1))
    before=deepcopy(flow.state)
    with pytest.raises(AggregateGap) as error: flow.accept(event(13,7200000))
    assert (error.value.first,error.value.last)==(11,12)
    assert flow.state==before
    flow.accept(event(11,2))
    flow.accept(event(12,3600000))
    assert flow.accept(event(13,7200000))[0]["coverage_verified"] is True


def test_time_regression_is_not_silently_bucketed():
    flow=ReferenceFlowStream()
    flow.accept(event(1,100))
    with pytest.raises(ValueError): flow.accept(event(2,99))


def test_duplicate_id_payload_mutation_requires_reconciliation():
    flow=ReferenceFlowStream()
    flow.accept(event(1,100))
    assert flow.accept(event(1,100))==[]
    with pytest.raises(RuntimeError,match="DUPLICATE_CONFLICT"):
        flow.accept(event(1,100,p="101"))


def test_aggregate_quote_overflow_is_rejected_without_state_mutation():
    flow=ReferenceFlowStream()
    before=deepcopy(flow.state)
    with pytest.raises(ValueError,match="INVALID_AGGREGATE_TRADE"):
        flow.accept(event(1,100,p="1e308",q="2"))
    assert flow.state==before


def test_aggregate_total_overflow_is_rejected_without_state_mutation():
    flow=ReferenceFlowStream()
    flow.accept(event(1,100,p="9e307",q="1"))
    before=deepcopy(flow.state)
    with pytest.raises(RuntimeError,match="AGGREGATE_OVERFLOW"):
        flow.accept(event(2,101,p="9e307",q="1"))
    assert flow.state==before
