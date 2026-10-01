import pytest
from datetime import datetime,timezone
from deploy.reference_exchange_snapshot import snapshot as make_snapshot
from tests.test_reference_exchange_snapshot import FakeExchange
from live_trading.core.reference_observation_costs import observed_costs,taker_fee


def fill(price,time):
    return dict(status="FILLED",fill_type="OBSERVED_QUOTE_PAPER",quantity=1.,vwap=price,fill_time=time)


def test_fees_are_on_both_actual_notionals_not_fixed_roundtrip_return():
    result=observed_costs(symbol="BTCUSDT",side="LONG",entry=fill(100,"2026-09-08T01:00Z"),
        exit=fill(110,"2026-09-08T02:00Z"),funding_coverage=dict(verified=True,start="2026-09-08T00:00Z",end="2026-09-08T03:00Z"))
    assert result["gross_pnl_usdt"]==10
    assert result["taker_fee_usdt"]==pytest.approx(.105)
    assert result["net_pnl_usdt"]==pytest.approx(9.895)
    assert result["spread_additional_charge_usdt"]==0
    assert result["wallet_return"] is None


@pytest.mark.parametrize("side,expected",[("LONG",-.1),("SHORT",.1)])
def test_funding_cash_direction_and_settlement_time(side,expected):
    result=observed_costs(symbol="BTCUSDT",side=side,entry=fill(100,"2026-09-08T07:00Z"),
        exit=fill(100,"2026-09-08T09:00Z"),funding=[dict(event_time="2026-09-08T08:00:00.001Z",rate=.001,mark_price=100),
        dict(event_time="2026-09-08T16:00Z",rate=1.,mark_price=100)])
    assert result["funding_pnl_usdt"]==pytest.approx(expected)
    assert result["cost_status"]=="COST_INCOMPLETE"
    assert result["net_pnl_usdt"] is None


def test_snapshot_expiry_and_future_never_become_zero_fee():
    snapshot=make_snapshot(FakeExchange(),now=datetime(2026,9,8,tzinfo=timezone.utc))
    assert taker_fee(snapshot,"BTCUSDT","2026-09-08T01:00Z")== (5.,"ACCOUNT_SNAPSHOT")
    assert taker_fee(snapshot,"BTCUSDT","2026-09-09T00:00:01Z")== (5.,"FALLBACK_CONSERVATIVE")
    assert taker_fee(snapshot,"BTCUSDT","2026-09-07T23:00Z")[0]==5
    snapshot["fees"]["BTC"]["taker_bps"]=0.
    with pytest.raises(ValueError,match="integrity"):
        taker_fee(snapshot,"BTCUSDT","2026-09-08T01:00Z")


def test_funding_precedes_same_timestamp_exit_and_entry():
    result=observed_costs(symbol="BTCUSDT",side="LONG",entry=fill(100,"2026-09-08T00:00Z"),
        exit=fill(100,"2026-09-08T08:00Z"),funding=[
            dict(event_time="2026-09-08T00:00Z",rate=.009,mark_price=100),
            dict(event_time="2026-09-08T08:00Z",rate=.001,mark_price=100)])
    assert result["funding_settlement_count"]==1
    assert result["funding_pnl_usdt"]==pytest.approx(-.1)
