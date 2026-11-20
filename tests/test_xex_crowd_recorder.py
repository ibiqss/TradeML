import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import xex_crowd_recorder as xr  # noqa: E402


def test_binance_series_cover_more_than_one_hourly_run():
    for c in xr.COINS:
        rows = [e for e in xr.endpoints(c) if e[0] == "binance"]
        assert {n for _, n, _ in rows} == {f"{n}_5m" for n, _ in xr.BINANCE_5M}
        for _, _, url in rows:
            u = urlparse(url)
            q = parse_qs(u.query)
            assert u.netloc == "fapi.binance.com" and u.path.startswith("/futures/data/")
            assert q["symbol"] == [f"{c}USDT"] and q["period"] == ["5m"]
            assert int(q["limit"][0]) * 5 > 60  # hourly runs overlap, no gap if one run is late


def test_existing_endpoints_unchanged():
    names = [(e, n) for e, n, _ in xr.endpoints("BTC") if e != "binance"]
    assert len(names) == 11 and ("bybit", "account_ratio_1h") in names
