# -*- coding: utf-8 -*-
from io import BytesIO
from zipfile import ZipFile

import pandas as pd

from data.backfill_binance_vision_futures import _gap_preview, _parse_archive, monthly_archive_url


def _archive(rows: list[list[object]]) -> bytes:
    payload = "\n".join(",".join(str(value) for value in row) for row in rows).encode("utf-8")
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("fixture.csv", payload)
    return stream.getvalue()


def test_monthly_archive_url_uses_usdm_klines_layout():
    assert monthly_archive_url("SOL", pd.Period("2020-09", freq="M")) == (
        "https://data.binance.vision/data/futures/um/monthly/klines/"
        "SOLUSDT/1h/SOLUSDT-1h-2020-09.zip"
    )


def test_parse_archive_normalizes_canonical_taker_columns():
    frame = _parse_archive(
        _archive(
            [
                [
                    1_600_000_000_000,
                    10,
                    12,
                    9,
                    11,
                    100,
                    1_600_000_003_599,
                    1_100,
                    20,
                    60,
                    660,
                    0,
                ]
            ]
        )
    )
    assert len(frame) == 1
    assert frame.loc[0, "taker_sell_volume"] == 40
    assert frame.loc[0, "taker_sell_quote_volume"] == 440
    assert frame.loc[0, "delta_ratio"] == 0.2


def test_gap_preview_reports_missing_hour_range():
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 04:00"])
        }
    )
    preview = _gap_preview(frame)
    assert preview == [
        {
            "previous_timestamp": pd.Timestamp("2024-01-01 01:00"),
            "next_timestamp": pd.Timestamp("2024-01-01 04:00"),
            "gap_hours": 3.0,
        }
    ]
