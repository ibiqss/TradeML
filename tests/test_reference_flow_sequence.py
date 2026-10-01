import pandas as pd
from live_trading.core.market_context import ClosedBarFlowAggregator


def event(identifier):
    return dict(a=identifier,T=int(pd.Timestamp("2026-09-08T00:10Z").timestamp()*1000),
                p="100",q="200",m=False)


def test_reconnect_duplicate_not_double_counted():
    flow=ClosedBarFlowAggregator()
    for identifier in (10,10,11):
        flow.handle_agg_trade(event(identifier))
    row=flow.completed_frame(as_of=pd.Timestamp("2026-09-08T01:00Z")).iloc[0]
    assert row.agg_trade_count==2
    assert row.agg_trade_quote_volume==40000
    status=flow.reference_source_status()
    assert status["duplicate_count"]==1
    assert not status["sequence_invalid"]
    assert not status["reference_ready"]  # Started partway through a bar.


def test_gap_and_late_event_never_claim_complete_feed():
    flow=ClosedBarFlowAggregator()
    for identifier in (10,12,11):
        flow.handle_agg_trade(event(identifier))
    assert flow.reference_source_status()["sequence_invalid"]
    assert not flow.reference_source_status()["coverage_verified"]
