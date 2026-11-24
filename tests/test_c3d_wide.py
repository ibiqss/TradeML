import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import c3d_wide as cw  # noqa: E402
import c3d_wide_data as cd  # noqa: E402


def test_base_symbol():
    assert cd.base("1000SHIBUSDT") == "SHIB" and cd.base("DOGEUSDT") == "DOGE" and cd.base("1000000MOGUSDT") == "MOG"


def test_flow_is_known_next_day():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    k = pd.DataFrame(dict(quote_volume=[100.0, 100.0, 100.0], taker_buy_quote=[75.0, 50.0, 25.0]), index=idx)
    f = cw.flow(k)
    assert f[idx[1]] == 0.5 and f[idx[2]] == 0.0 and np.isnan(f[idx[0]])


def test_rule_divergence_only():
    zs = pd.Series([1.2, 1.2, -1.5, 0.5])
    zp = pd.Series([-1.0, 0.0, 1.1, -2.0])
    assert cw.rule(zs, zp).tolist() == [1.0, 0.0, -1.0, 0.0]


def test_coin_net_costs_and_funding():
    g = cw.GRID[:4]
    close = pd.Series([100.0, 90.0, 99.0, 99.0], index=g).reindex(cw.GRID)  # kline opened g[1] closes at 90: -10 %
    pos = pd.Series([0.0, 1.0, 0.0, 0.0], index=g)
    fund = pd.Series(0.0, index=cw.GRID)
    fund[g[1]] = 0.001
    n = cw.coin_net(pos, close, fund)
    assert abs(n[g[1]] - (-0.1 - 0.0005 - 0.001)) < 1e-12  # long through a -10 % kline, entry cost, pays funding
    assert abs(n[g[2]] - (-0.0005)) < 1e-12  # exit cost next day
