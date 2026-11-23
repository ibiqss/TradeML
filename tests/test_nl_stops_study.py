import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nl_stops_study as ns  # noqa: E402

E = pd.Timestamp("2024-01-01", tz="UTC")


def daily(opens, highs, closes):
    idx = pd.date_range(E, periods=len(opens), freq="D")
    return pd.DataFrame(dict(open=opens, high=highs, low=closes, close=closes), index=idx)


def minutes(day, prices_by_minute):
    idx = pd.date_range(day, periods=1440, freq="min")
    p = pd.Series(prices_by_minute, index=idx[:len(prices_by_minute)]).reindex(idx).ffill()
    return pd.DataFrame(dict(open=p, high=p, low=p, close=p))


def setup(tmp_path, monkeypatch, coin_minute_day1):
    monkeypatch.setattr(ns, "DATA", tmp_path)
    ns.load.__defaults__[0].clear()
    for sub in ("m1_last", "m1_mark", "h1_last", "h1_mark"):
        (tmp_path / sub).mkdir()
    d1 = E + ns.DAY
    m = coin_minute_day1
    m.to_parquet(tmp_path / "m1_last" / f"X_{d1.date()}.parquet")
    m.to_parquet(tmp_path / "m1_mark" / f"X_{d1.date()}.parquet")
    minutes(d1, [100.0]).to_parquet(tmp_path / "m1_last" / f"BTCUSDT_{d1.date()}.parquet")
    h = m.resample("1h").agg(dict(open="first", high="max", low="min", close="last"))
    h.to_parquet(tmp_path / "h1_last" / "X.parquet")
    h.to_parquet(tmp_path / "h1_mark" / "X.parquet")


def test_ref_and_staged_and_nostop(tmp_path, monkeypatch):
    m = minutes(E + ns.DAY, [10.0] * 600 + [16.0] * 300 + [21.0] * 540)  # 1.6x at minute 600, 2.1x at minute 900
    setup(tmp_path, monkeypatch, m)
    coin = daily([10.0] * 30, [10.0, 21.0] + [21.0] * 28, [10.0, 21.0] + [21.0] * 28)
    btc = daily([100.0] * 30, [100.0] * 30, [100.0] * 30)
    ref = ns.simulate("REF_LAST_150", "X", E, coin, btc, {}, {}, "mid")
    assert ref["how"] == "stop" and len(ref["pnl"]) == 2
    assert abs(ref["pnl"].sum() - (-(16.0 - 10.0) / 10.0)) < 1e-12  # minute open 16 beyond the 15 stop: fill at 16 (high = open)
    st = ns.simulate("S4_STAGED", "X", E, coin, btc, {}, {}, "mid")
    assert st["how"] == "stop" and abs(st["pnl"].sum() - (0.5 * -0.6 + 0.5 * -1.1)) < 1e-12
    s1 = ns.simulate("S1_NO_STOP", "X", E, coin, btc, {}, {}, "mid")
    assert len(s1["pnl"]) == 28 and abs(s1["pnl"].sum() - (-(21.0 - 10.0) / 10.0)) < 1e-12


def test_close_twap_exits_next_hour(tmp_path, monkeypatch):
    m = minutes(E + ns.DAY, [10.0] * 600 + [16.0] * 60 + [14.0] * 780)  # hour 10 closes at 16 -> exit in hour 11 at 14
    setup(tmp_path, monkeypatch, m)
    coin = daily([10.0] * 30, [10.0, 16.0] + [14.0] * 28, [10.0, 14.0] + [14.0] * 28)
    btc = daily([100.0] * 30, [100.0] * 30, [100.0] * 30)
    s3 = ns.simulate("S3_CLOSE_TWAP", "X", E, coin, btc, {}, {}, "mid")
    assert s3["how"] == "stop" and abs(s3["pnl"].sum() - (-(14.0 - 10.0) / 10.0)) < 1e-12
