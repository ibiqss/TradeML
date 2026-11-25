import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import announce_events as ae  # noqa: E402


def frame(start, prices):
    idx = pd.date_range(start, periods=len(prices), freq="h", tz="UTC")
    p = np.asarray(prices, float)
    return pd.DataFrame(dict(open=p, high=p, low=p, close=p, volume=1.0, quote_volume=1.0), index=idx)


def test_title_parsing():
    assert ae.paren_tickers("생텀(SANC) 신규 거래지원 안내 (KRW, BTC, USDT 마켓)") == ["SANC"]
    assert ae.paren_tickers("KRW, BTC 마켓 디지털 자산 추가 (SOL, MATIC, NU)") == ["SOL", "MATIC", "NU"]
    assert ae.is_krw_list("닐리온(NIL) KRW 마켓 디지털 자산 추가")
    assert not ae.is_krw_list("로켓풀(RPL) 신규 거래지원 안내 (RPL 거래지원 개시")
    assert ae.is_caution("카바(KAVA) 거래 유의 종목 지정 안내")
    assert not ae.is_caution("카바(KAVA) 거래 유의 종목 지정 해제 안내")
    assert ae.delist_tickers("Binance Will Delist GRS, NAS and GO on 2022-07-08") == ["GRS", "NAS", "GO"]
    assert ae.delist_tickers("Binance Will Delist ICX, SCRT, STORJ on 2026-09-03") == ["ICX", "SCRT", "STORJ"]
    assert ae.delist_tickers("Binance Will Delist Margin Pairs XYZ on 2026-01-01") == []


def test_entry_is_after_one_hour():
    t = pd.Timestamp("2025-01-01 10:20", tz="UTC")
    assert ae.entry_hour(t) == pd.Timestamp("2025-01-01 12:00", tz="UTC")
    t = pd.Timestamp("2025-01-01 10:00", tz="UTC")
    assert ae.entry_hour(t) == pd.Timestamp("2025-01-01 11:00", tz="UTC")


def test_trade_short_coin_long_btc_with_costs_and_funding():
    c = frame("2025-01-01", [100.0] * 5 + [90.0] * 10)
    b = frame("2025-01-01", [50.0] * 5 + [55.0] * 10)
    cf = pd.Series([0.001, 0.002], index=pd.DatetimeIndex(["2025-01-01 02:00", "2025-01-01 20:00"], tz="UTC"))
    bf = pd.Series([0.0005], index=pd.DatetimeIndex(["2025-01-01 03:00"], tz="UTC"))
    tr = ae.trade(c, b, cf, bf, c.index[1], 6, 8e-4)
    assert abs(tr["coin"] - 0.10) < 1e-12 and abs(tr["btc"] - 0.10) < 1e-12
    assert abs(tr["fund"] - (0.001 - 0.0005)) < 1e-12
    assert abs(tr["net"] - (0.20 + 0.0005 - 2 * 8e-4 - 2 * 5e-4)) < 1e-12


def test_delist_exit_before_last_bar_and_penalty_otherwise():
    c = frame("2025-01-01", [100.0] * 3 + [80.0] * 2)  # last bar open 04:00
    b = frame("2025-01-01", [50.0] * 20)
    tr = ae.trade(c, b, None, pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")), c.index[0], 168, 8e-4, delist=True)
    assert tr["exit"] == c.index[-2] and abs(tr["coin"] - 0.20) < 1e-12 and tr["pen"] == 0.0
    tr = ae.trade(c, b, None, pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")), c.index[0], 168, 8e-4)
    assert tr["pen"] == ae.DELIST_PENALTY and abs(tr["coin"] - 0.20) < 1e-12


def test_dedupe_and_costs_and_bh():
    t = pd.Timestamp("2025-01-01", tz="UTC")
    rows = [dict(src="KRW_LIST", ticker="A", t=t), dict(src="KRW_LIST", ticker="A", t=t + pd.Timedelta(days=10)),
            dict(src="KRW_LIST", ticker="A", t=t + pd.Timedelta(days=40))]
    assert len(ae.dedupe(rows)) == 2
    assert ae.coin_cost(5e6) == 11.3e-4 and ae.coin_cost(20e6) == 8.5e-4 and ae.coin_cost(50e6) == 8.0e-4 and ae.coin_cost(2e8) == 6.7e-4
    q = ae.bh([0.01, 0.04, 0.5])
    assert abs(q[0] - 0.03) < 1e-12 and abs(q[1] - 0.06) < 1e-12 and abs(q[2] - 0.5) < 1e-12
