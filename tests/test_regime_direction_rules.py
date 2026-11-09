import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import regime_direction_rules as r  # noqa: E402
import research_eval as e  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=200, freq="D", tz="UTC")


def frame(c, pos30=0.5):
    return pd.DataFrame(dict(c=c, pos30=pos30), index=DAYS)


def up():
    return pd.Series(100.0 * 1.01 ** np.arange(200), index=DAYS)


def down():
    return pd.Series(100.0 * 0.99 ** np.arange(200), index=DAYS)


def test_tsmom_hand_values():
    assert r.tsmom(frame(up())).iloc[100] == 1.0
    assert r.tsmom(frame(down())).iloc[100] == -1.0
    assert r.tsmom(frame(up())).iloc[:56].isna().all()


def test_trend_rules():
    assert r.trend_both(frame(up())).iloc[100] == 1.0
    assert r.trend_both(frame(down())).iloc[100] == -1.0
    assert r.trend_short(frame(up())).iloc[100] == 0.0
    assert r.trend_short(frame(down())).iloc[100] == -1.0


def flat_series():
    """7-day return down, 14-day up, 28-day down, 56-day up at the last rows gives tsmom 0."""
    x = 100 + 5 * np.sin(np.arange(200) * 2 * np.pi / 21)
    return pd.Series(x, index=DAYS)


def test_range_fade_only_without_a_trend():
    c = flat_series()
    t = r.tsmom(frame(c))
    k = int(np.flatnonzero((t > -0.5) & (t < 0.5))[0])
    assert r.range_fade(frame(c, pos30=0.9)).iloc[k] == -1.0
    assert r.range_fade(frame(c, pos30=0.1)).iloc[k] == 1.0
    assert r.range_fade(frame(c, pos30=0.5)).iloc[k] == 0.0
    assert r.range_fade(frame(up(), pos30=0.9)).iloc[100] == 0.0


def test_regime_flip_fires_only_on_the_change():
    c = pd.concat([down().iloc[:100], down().iloc[99] * 1.02 ** pd.Series(np.arange(1, 101), index=DAYS[100:])])
    s = r.regime_flip(frame(c))
    assert (s == 1.0).sum() == 1
    k = int(np.flatnonzero(s == 1.0)[0])
    t = r.tsmom(frame(c))
    assert t.iloc[k] >= 0.5 and t.iloc[k - 1] < 0.5


def test_rules_are_causal():
    rng = np.random.default_rng(1)
    d = pd.DataFrame(dict(c=100 * np.exp(rng.normal(0, 0.03, 200).cumsum()), pos30=rng.uniform(0, 1, 200)), index=DAYS)
    for fn in (r.trend_both, r.trend_short, r.range_fade, r.regime_flip):
        assert e.causal_ok(fn, {"X": d}, [60, 90, 120, 150, 199])[0]


def test_rules_use_prices_only():
    src = Path(r.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    for name in ('"z"', "crowd", "top", "funding", '"oi"', "taker"):
        assert name not in src


def test_portfolio_candidate_requires_all_three():
    assert e.portfolio_candidate("PAPER-IZLEME", 0.5, 0.05)
    assert not e.portfolio_candidate("RED", 0.5, 0.05)
    assert not e.portfolio_candidate("VARYANT", 0.5, 0.05)
    assert not e.portfolio_candidate("PAPER-IZLEME", 0.61, 0.05)
    assert not e.portfolio_candidate("PAPER-IZLEME", 0.5, 0.11)
