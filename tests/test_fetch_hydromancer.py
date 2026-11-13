"""Hydromancer snapshot fetcher: key parsing and row filtering (no network)."""
import sys
from pathlib import Path

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fetch_hydromancer as fh  # noqa: E402


def test_parse_key():
    assert fh.parse_key("global/snapshots/perp/all/date=2026-11-12/1217930000_1794441915209.parquet") == ("2026-11-12", 1217930000, 1794441915209)
    assert fh.parse_key("global/snapshots/perp/all/") is None and fh.parse_key("global/snapshots/perp/all/date=2026-11-12/readme.txt") is None


def test_keep_filters_markets_and_columns():
    t = pa.table(dict(user=["a", "b", "c", "d"], market=["BTC", "xyz:MSFT", "SOL", "DOGE"], size=[1.0, 2.0, -3.0, 4.0], notional=[10.0, 20.0, 30.0, 40.0],
                      entry_price=[1.0] * 4, liquidation_price=[None, 1.0, 2.0, 3.0], leverage_type=["cross"] * 4, leverage=pa.array([5, 5, 10, 3], pa.uint32()),
                      funding_pnl=[0.0] * 4, account_value=[100.0, 5.0, 1e6, 7.0]))
    k = fh.keep(t)
    assert k["user"].to_pylist() == ["a", "c"] and k["size"].to_pylist() == [1.0, -3.0] and k["liquidation_price"].to_pylist() == [None, 2.0]
    assert "funding_pnl" not in k.column_names and "account_mode" not in k.column_names  # dropped column, missing optional column
    assert k.column_names == [c for c in fh.COLUMNS if c in t.column_names]
