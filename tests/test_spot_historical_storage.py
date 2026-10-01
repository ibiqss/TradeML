# -*- coding: utf-8 -*-

from data.update_spot_historical import normalize_klines


def test_normalize_spot_klines():
    raw = [
        [
            1_700_000_000_000,
            "100",
            "110",
            "90",
            "105",
            "12",
            1_700_003_599_999,
            "1234",
            42,
            "7",
            "700",
            "0",
        ]
    ]

    frame = normalize_klines(raw)

    assert len(frame) == 1
    assert frame.iloc[0]["close"] == 105.0
    assert frame.iloc[0]["quote_volume"] == 1234.0
