import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import forced_flow_screen as ff  # noqa: E402


def test_family_rules():
    assert ff.family_of("Binance Will Support the Cosmos (ATOM) and Kadena (KDA) Network Upgrades & Hard Forks") == "NETUPG"
    assert ff.family_of("Binance Futures Will Update the Leverage & Margin Tiers of USDⓈ-M ABCUSDT Perpetual Contract") == "LEVTIER"
    assert ff.family_of("Binance Futures Will Delist and Update the Leverage & Margin Tiers of USDⓈ-M REEFUSDT") is None
    assert ff.family_of("Binance Futures Will Launch USDⓈ-M XYZUSDT Perpetual Contract With Up to 50x Leverage") is None


def test_tickers():
    assert ff.tickers("Binance Will Support the Cosmos (ATOM) and Kadena (KDA) Network Upgrades", "NETUPG") == ["ATOM", "KDA"]
    assert ff.tickers("Updates on Leverage & Margin Tiers of USDⓈ-M 1000XYZUSDT Perpetual Contract", "LEVTIER") == ["1000XYZ"]
    assert ff.tickers("Binance Margin Will Add ACX, ORCA on Cross Margin", "MARGINADD") == ["ACX", "ORCA"]


def test_last_fridays_and_ar():
    lf = ff.last_fridays(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-03-31"))
    assert [d.day for d in lf] == [31, 28, 28] and all(d.hour == 8 for d in lf)
    idx = pd.date_range("2025-01-01", periods=200, freq="h", tz="UTC")
    c = pd.DataFrame(dict(open=np.linspace(100, 120, 200)), index=idx)
    b = pd.DataFrame(dict(open=100.0), index=idx)
    r = ff.ar(c, b, idx[0], 24)
    assert abs(r - (c["open"].iloc[24] / 100 - 1)) < 1e-12
    assert ff.ar(c, b, idx[0], 500) is None
