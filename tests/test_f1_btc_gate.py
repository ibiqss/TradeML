import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_btc_gate as fg  # noqa: E402


def test_gate_keeps_only_same_side_btc_days():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    W = {"BTC": pd.Series([1 / 3, 0.0, -1 / 3, -1 / 6], index=idx),
         "ETH": pd.Series([1 / 3, 1 / 3, 1 / 3, -1 / 3], index=idx),
         "SOL": pd.Series([-1 / 6, -1 / 3, -1 / 3, 0.0], index=idx)}
    g = fg.gate(W)
    assert g["BTC"].equals(W["BTC"])
    assert list(g["ETH"]) == [1 / 3, 0.0, 0.0, -1 / 3]
    assert list(g["SOL"]) == [0.0, 0.0, -1 / 3, 0.0]
