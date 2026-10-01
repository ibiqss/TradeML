# -*- coding: utf-8 -*-

import pandas as pd

from data.update_delivery_futures import (
    _months_for_symbol,
    completed_btc_quarterly_symbols,
)


def test_completed_quarterly_symbols_are_last_fridays():
    symbols = completed_btc_quarterly_symbols(
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-12-31"),
    )

    assert symbols == [
        "BTCUSD_240329",
        "BTCUSD_240628",
        "BTCUSD_240927",
        "BTCUSD_241227",
    ]


def test_contract_month_window_includes_expiry_month():
    months = _months_for_symbol("BTCUSD_240628")

    assert str(months[0]) == "2023-12"
    assert str(months[-1]) == "2024-06"
    assert len(months) == 7
