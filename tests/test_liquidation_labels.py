from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from data.liquidation_labels import (
    aggregate_liquidation_zip,
    aggregate_liquidations,
    normalize_liquidation_frame,
    validate_liquidation_frame,
)


def _rows():
    row = {
        "time": 1704067210000,
        "side": "SELL",
        "order_type": "LIMIT",
        "time_in_force": "IOC",
        "original_quantity": 12,
        "price": 95.0,
        "average_price": 100.0,
        "order_status": "FILLED",
        "last_fill_quantity": 12,
        "accumulated_fill_quantity": 12,
    }
    short = dict(row)
    short["time"] = 1704067270000
    short["side"] = "BUY"
    short["accumulated_fill_quantity"] = 3
    return pd.DataFrame([row, row, short])


def _zip_bytes(frame):
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("liquidations.csv", frame.to_csv(index=False))
    return buffer.getvalue()


def test_liquidation_normalization_deduplicates_and_uses_contract_size():
    events, quality = normalize_liquidation_frame(_rows(), symbol="SOL")
    assert quality == {"raw_rows": 3, "duplicate_rows_removed": 1}
    assert len(events) == 2
    assert events.loc[events["side"].eq("SELL"), "event_notional_usd"].iloc[0] == 120.0


def test_liquidation_aggregation_maps_sell_to_long_liquidation():
    frame, quality = aggregate_liquidations(_rows(), symbol="SOL")
    assert quality["duplicate_rows_removed"] == 1
    assert frame.iloc[0]["long_liquidation_usd"] == 120.0
    assert frame.iloc[0]["short_liquidation_usd"] == 30.0
    assert frame.iloc[0]["liquidation_net_usd"] == -90.0
    assert validate_liquidation_frame(frame) == []


def test_liquidation_zip_roundtrip():
    frame, quality = aggregate_liquidation_zip(_zip_bytes(_rows()), symbol="ETH")
    assert len(frame) == 1
    assert quality["duplicate_rows_removed"] == 1
    assert frame.iloc[0]["symbol"] == "ETHUSD_PERP"
