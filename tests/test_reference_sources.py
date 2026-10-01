import pandas as pd
import pytest
from live_trading.core.reference_sources import align_reference_sources


def inputs():
    index=pd.date_range("2026-09-08",periods=3,freq="h",tz="UTC")
    bars=pd.DataFrame(dict(open=100.,high=101.,low=99.,close=100.,volume=10.,
                           delta_ratio=.2,available_at=index+pd.Timedelta(hours=1)),index=index)
    flow=pd.DataFrame(dict(agg_trade_quote_volume=1000.,agg_large_sell_quote_50k=30.,
        agg_large_buy_quote_50k=50.,agg_large_sell_quote_10k=40.,agg_large_buy_quote_10k=80.,
        coverage_verified=True,available_at=index+pd.Timedelta(hours=1)),index=index)
    oi=pd.DataFrame(dict(open_interest=[100.,101.,102.],available_at=index),index=index)
    funding=pd.DataFrame(dict(funding_rate=[.0001],available_at=index[:1]),index=index[:1])
    return bars,flow,oi,funding


def test_source_join_preserves_native_delta_and_never_uses_future_oi():
    values=inputs()
    result=align_reference_sources(*values,decision_at="2026-09-08T03:00Z")
    assert list(result.open_interest)==[101.,102.,102.]
    assert list(result.delta_ratio)==[.2]*3
    assert list(result.agg_large_delta_quote_50k)==[20.]*3


@pytest.mark.parametrize("issue",["coverage","late_flow","late_oi","stale_oi"])
def test_incomplete_sources_block(issue):
    bars,flow,oi,funding=inputs()
    if issue=="coverage": flow.iloc[0,flow.columns.get_loc("coverage_verified")]=False
    if issue=="late_flow": flow["available_at"]+=pd.Timedelta(seconds=1)
    if issue=="late_oi": oi["available_at"]+=pd.Timedelta(days=1)
    if issue=="stale_oi": oi=oi.iloc[:1]
    with pytest.raises(RuntimeError):
        align_reference_sources(bars,flow,oi,funding,decision_at="2026-09-08T03:00Z")


def test_completion_window_records_late_receipt_not_future_event():
    bars,flow,oi,funding=inputs()
    flow.loc[flow.index[-1],"available_at"]+=pd.Timedelta(seconds=5)
    newer=pd.Timestamp("2026-09-08T03:00:02Z")
    oi.loc[newer]=dict(open_interest=999.,available_at=newer)
    result=align_reference_sources(bars,flow,oi,funding,
        decision_at="2026-09-08T03:00Z",ready_at="2026-09-08T03:00:06Z")
    assert result.open_interest.iloc[-1]==102.
    assert result.decision_available_at.iloc[-1]==pd.Timestamp("2026-09-08T03:00:06Z")
    with pytest.raises(RuntimeError,match="completion window"):
        align_reference_sources(bars,flow,oi,funding,
            decision_at="2026-09-08T03:00Z",ready_at="2026-09-08T03:06:01Z")


def test_ohlcv_and_flow_receipt_before_bar_close_is_rejected():
    bars,flow,oi,funding=inputs()
    bars["available_at"]-=pd.Timedelta(seconds=1)
    flow["available_at"]-=pd.Timedelta(seconds=1)
    with pytest.raises(RuntimeError,match="delayed/invalid"):
        align_reference_sources(bars,flow,oi,funding,decision_at="2026-09-08T03:00Z")


def test_optional_bar_identity_must_match_row_key():
    bars,flow,oi,funding=inputs()
    bars["bar_open"]=(bars.index-pd.Timedelta(hours=1)).astype(str)
    with pytest.raises(RuntimeError,match="identity mismatch"):
        align_reference_sources(bars,flow,oi,funding,decision_at="2026-09-08T03:00Z")


def test_partial_historical_bar_identity_is_allowed_but_known_rows_are_checked():
    bars,flow,oi,funding=inputs()
    flow["bar_close"]=pd.NaT
    flow.loc[flow.index[0],"bar_close"]=(flow.index[0]+pd.Timedelta(hours=1)).isoformat()
    result=align_reference_sources(bars,flow,oi,funding,decision_at="2026-09-08T03:00Z")
    assert len(result)==3


def test_frozen_bucket_matches_oi_hour_last_and_funding_open():
    bars,flow,oi,funding=inputs()
    settlement=pd.Timestamp("2026-09-08T00:30Z")
    funding.loc[settlement]=dict(funding_rate=.001,available_at=settlement)
    result=align_reference_sources(bars,flow,oi,funding,decision_at="2026-09-08T03:00Z",
                                   context_policy="frozen_bucket_v1")
    assert list(result.open_interest)==[100.,101.,102.]
    assert list(result.funding_rate)==[.0001,.001,.001]
    assert result.source_context_policy.eq("frozen_bucket_v1").all()
