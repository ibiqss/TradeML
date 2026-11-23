import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import binance_alts_study as bas  # noqa: E402
import xsm_robust as xr  # noqa: E402


def test_weights_match_original():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")
    close = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.05, (120, 20)), axis=0)), index=idx, columns=[f"C{i}" for i in range(20)])
    close.iloc[70:, 3] = np.nan  # a coin vanishes mid-week
    qvol = pd.DataFrame(1e9, index=idx, columns=close.columns)
    elig = bas.eligible_mask(close, qvol)
    sc = xr.scores(close, elig)
    for m in ("7D", "7_21"):
        for wd in (0, 6):
            ref = bas.build_xs_momentum_weights(close, elig, m, k=3, rebal_weekday=wd)
            assert np.allclose(ref.to_numpy(), xr.weights(sc[m], close, 3, wd).to_numpy())


def test_path_stats_drawdown():
    R = np.array([[0.1, -0.5, 0.0]])
    s = xr.path_stats(R)
    assert s["dd_p50"] == -50.0 and s["ret_p50"] == -45.0 and s["p_neg"] == 1.0
