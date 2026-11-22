import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import xsm_full_universe as xf  # noqa: E402


def test_daily_close_is_known_at_next_midnight(tmp_path):
    t = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")  # kline open times
    pd.DataFrame(dict(close=[1.0, 2, 3, 4, 5], quote_volume=[10.0, 20, 30, 40, 50]), index=pd.Index(t, name="time")).to_parquet(tmp_path / "AAAUSDT_1d.parquet")
    f = pd.DataFrame(dict(rate=[0.001, 0.002, 0.003]), index=pd.DatetimeIndex(["2024-01-02 08:00", "2024-01-02 16:00", "2024-01-03 00:00"], tz="UTC"))
    f.to_parquet(tmp_path / "AAAUSDT_funding.parquet")
    days = pd.date_range("2024-01-01", periods=7, freq="D", tz="UTC")
    p = xf.load_panel(tmp_path, days)
    c = p["close"]["AAA"]
    assert pd.isna(c[days[0]]) and c[days[1]] == 1.0 and c[days[5]] == 5.0  # the 2024-01-01 candle closes at 01-02 00:00
    assert p["qvol"]["AAA"][days[1]] == 10.0
    fs = p["fund_sum"]["AAA"]
    assert abs(fs[pd.Timestamp("2024-01-03", tz="UTC")] - 0.006) < 1e-12 and fs[pd.Timestamp("2024-01-02", tz="UTC")] == 0.0


def test_hold_day_shift():
    s = pd.Series([1.0, 2.0], index=pd.date_range("2024-01-02", periods=2, freq="D", tz="UTC"))
    assert xf.to_hold_day(s).index[0] == pd.Timestamp("2024-01-01", tz="UTC")
