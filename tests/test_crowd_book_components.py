import numpy as np
import pandas as pd
import pytest

from tools import crowd_economics as ce


def legacy_coin_book(f, w_daily, coef_daily, cost_mode, win=None):
    """Frozen pre-components accounting, to detect changes to the default."""
    pos_d = (w_daily * coef_daily.reindex(w_daily.index).fillna(0.0)).fillna(0.0)
    pos = pos_d.reindex(f.index).ffill().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    r = held * f["close"].pct_change(fill_method=None).fillna(0.0) - held * f["fund_hourly"]
    dlt = pos_d.diff().fillna(pos_d)
    if cost_mode == "taker":
        c = dlt.abs() * ce.TAKER
    elif cost_mode == "mixed":
        c = dlt.abs() * ce.MIXED
    else:
        p = f["close"].reindex(dlt.index).to_numpy()
        ent = win.reindex(dlt.index)
        d = dlt.to_numpy()
        filled = np.where(d > 0, ent["fmin"].to_numpy() < p * (1 - ce.THROUGH), ent["fmax"].to_numpy() > p * (1 + ce.THROUGH))
        slip = np.where(np.isfinite(ent["c60"].to_numpy()), d * (ent["c60"].to_numpy() / p - 1), 0.0)
        c = pd.Series(np.where(d == 0, 0.0, np.where(filled, np.abs(d) * ce.MAKER, np.abs(d) * ce.FALLBACK + slip)), index=dlt.index)
    cost = c.copy()
    cost.index = cost.index + pd.Timedelta(hours=1)
    r = r - cost.reindex(f.index).fillna(0.0)
    g = held.abs()
    return r.groupby(r.index.floor("D")).sum(), g.groupby(g.index.floor("D")).mean(), dlt.abs()


@pytest.mark.parametrize("mode", ["taker", "mixed", "maker"])
def test_components_reconstruct_and_preserve_legacy(mode):
    hours = pd.date_range("2024-01-01", periods=97, freq="h", tz="UTC")
    close = pd.Series(100.0 + np.arange(len(hours)) * 0.1, index=hours)
    f = pd.DataFrame({"close": close, "fund_hourly": np.where(np.arange(len(hours)) % 2, 0.0001, -0.0002)})
    days = hours[::24]
    weight = pd.Series([1.0, -1.0, 0.5, 0.5, 0.0], index=days)
    coef = pd.Series([0.5, 0.5, 1.0, 1.0, 1.0], index=days)
    p = close.reindex(days)
    # First order fills; next two use fallback with opposite signed slippage;
    # the unchanged target has no cost, and the last order closes the position.
    win = pd.DataFrame({"fmin": p * [0.99, 1, 1, 1, 1], "fmax": p,
                        "c60": p * [1.01, 1.01, 1.01, 1.02, 1.01]}, index=days)
    legacy = legacy_coin_book(f, weight, coef, mode, win)
    default = ce.coin_book(f, weight, coef, mode, win)
    expanded = ce.coin_book(f, weight, coef, mode, win, components=True)
    for expected, actual, with_components in zip(legacy, default, expanded[:3]):
        pd.testing.assert_series_equal(actual, expected, check_exact=True)
        pd.testing.assert_series_equal(with_components, expected, check_exact=True)
    parts = expanded[3]
    assert parts.index.equals(hours)
    net = parts.gross_price_pnl + parts.funding_pnl - parts.fee - parts.slippage
    np.testing.assert_allclose(net.groupby(net.index.floor("D")).sum(), legacy[0], rtol=1e-12, atol=1e-15)
    assert parts.loc[days[0], "held_weight"] == 0
    assert parts.loc[days[0] + pd.Timedelta(hours=1), "held_weight"] == 0.5
    assert parts.loc[days[1], "held_weight"] == 0.5
    assert parts.loc[days[1] + pd.Timedelta(hours=1), "held_weight"] == -0.5
    assert parts.loc[days[1], "fee"] == 0
    if mode == "maker":
        assert parts.loc[days[0] + pd.Timedelta(hours=1), "fee"] == pytest.approx(0.5 * ce.MAKER)
        assert parts.loc[days[1] + pd.Timedelta(hours=1), "fee"] == pytest.approx(ce.FALLBACK)
        assert parts.loc[days[1] + pd.Timedelta(hours=1), "slippage"] < 0
        assert parts.loc[days[2] + pd.Timedelta(hours=1), "slippage"] > 0
    else:
        assert (parts.slippage == 0).all()
