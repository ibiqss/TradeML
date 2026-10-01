import pandas as pd
import pytest
from live_trading.core.reference_market_store import ReferenceMarketStore
from live_trading.core.reference_live_sources import synchronous_hour


def seeded(tmp_path):
    store=ReferenceMarketStore(tmp_path/"market.sqlite3")
    for symbol in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        store.record("candle_1h",symbol,"2026-09-08T08:00:00+00:00","2026-09-08T09:00:02+00:00",dict(
            bar_open="2026-09-08T08:00Z",bar_close="2026-09-08T09:00Z",
            open=100.,high=102.,low=99.,close=101.,volume=10.,delta_ratio=.1))
        store.record("flow_1h",symbol,"2026-09-08T08:00:00+00:00","2026-09-08T09:00:03+00:00",dict(
            bar_open="2026-09-08T08:00Z",bar_close="2026-09-08T09:00Z",coverage_verified=True,agg_trade_quote_volume=1000.,
            agg_large_sell_quote_50k=0.,agg_large_delta_quote_50k=0.,agg_large_delta_quote_10k=0.))
        store.record("oi",symbol,"2026-09-08T09:00:00+00:00","2026-09-08T09:00:03+00:00",dict(
            open_interest=10.,unit="BASE_QUANTITY",notional=100000.))
        store.record("funding",symbol,"2026-09-08T08:00:00+00:00","2026-09-08T08:00:20+00:00",dict(funding_rate=.0001))
    return store


def test_actual_receipts_and_oi_units_preserved(tmp_path):
    rows=synchronous_hour(seeded(tmp_path),bar_open="2026-09-08T08:00Z",now="2026-09-08T09:00:04Z")
    assert set(rows)=={"BTC","ETH","SOL"}
    assert rows["BTC"].open_interest.iloc[0]==10.
    assert rows["BTC"].flow_available_at.iloc[0]==pd.Timestamp("2026-09-08T09:00:03Z")


def test_live_oi_snapshot_is_used_asof_close(tmp_path):
    store=seeded(tmp_path)
    with store.connect() as connection:
        connection.execute("DELETE FROM market_evidence WHERE kind='oi'")
    for symbol in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        store.record("oi_live",symbol,"2026-09-08T08:59:45Z","2026-09-08T09:00:04Z",
                     dict(open_interest=11.,unit="BASE_QUANTITY",source="LIVE_SNAPSHOT"))
    rows=synchronous_hour(store,bar_open="2026-09-08T08:00Z",now="2026-09-08T09:00:10Z")
    assert rows["BTC"].open_interest.iloc[0]==11.


def test_live_oi_wins_same_timestamp_without_duplicate_source_failure(tmp_path):
    store=seeded(tmp_path)
    for symbol in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        store.record("oi_live",symbol,"2026-09-08T09:00:00Z","2026-09-08T09:00:04Z",
                     dict(open_interest=12.,unit="BASE_QUANTITY",source="LIVE_SNAPSHOT"))
    rows=synchronous_hour(store,bar_open="2026-09-08T08:00Z",now="2026-09-08T09:00:10Z")
    assert rows["BTC"].open_interest.iloc[0]==12.


def test_late_receipt_cannot_be_used_before_arrival(tmp_path):
    with pytest.raises(RuntimeError):
        synchronous_hour(seeded(tmp_path),bar_open="2026-09-08T08:00Z",now="2026-09-08T09:00:02Z")


def test_miskeyed_candle_payload_is_rejected_before_feature_join(tmp_path):
    store=seeded(tmp_path)
    with pytest.raises(ValueError,match="SOURCE_BAR_OPEN_MISMATCH"):
        store.record("candle_1h","BTCUSDT","2026-09-08T08:00:00+00:00",
                     "2026-09-08T09:00:02+00:00",dict(
                         bar_open="2026-09-08T07:00Z",bar_close="2026-09-08T09:00Z",
                         open=100.,high=102.,low=99.,close=101.,volume=10.,delta_ratio=.1))


def test_preclose_candle_receipt_is_rejected_at_store_boundary(tmp_path):
    store=ReferenceMarketStore(tmp_path/"market.sqlite3")
    with pytest.raises(ValueError,match="SOURCE_PRE_CLOSE_RECEIPT"):
        store.record("candle_1h","BTCUSDT","2026-09-08T08:00:00+00:00",
                     "2026-09-08T08:59:59+00:00",dict(
                         bar_open="2026-09-08T08:00Z",bar_close="2026-09-08T09:00Z",
                         open=100.,high=102.,low=99.,close=101.,volume=10.,delta_ratio=.1))


def test_missing_peer_does_not_return_partial_batch(tmp_path):
    store=seeded(tmp_path)
    with store.connect() as connection:
        connection.execute("DELETE FROM market_evidence WHERE symbol='SOLUSDT'")
    with pytest.raises(RuntimeError):
        synchronous_hour(store,bar_open="2026-09-08T08:00Z",now="2026-09-08T09:00:04Z")
