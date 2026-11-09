"""Independent checks of the 2026-11-09 CROWD-F1 tests (crowd_critique_tests, crowd_signal_variants).

1. F1 weights and the taker book rebuilt from the raw parquet files with plain pandas (no cn / ca / ce helpers) against the engine used by the tests.
2. Leak check of the new signal functions: random changes to data after a cut must not change any value before it; a deliberately leaky version must be caught.
3. Data handling: rows that the group labels treat as a group although an input is missing.
4. How often all three coins are on the same side, and the book's BTC beta on those days.
Usage: python tools/verify_critique.py OUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_noise as cn  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import research_core as rc  # noqa: E402
from crowd_critique_tests import hysteresis, rescaled  # noqa: E402
from crowd_signal_variants import rank_signal, residual_signal, weights  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261014"
H = pd.Timedelta(hours=1)


def raw_weights(s, grid, days):
    """F1 target weights from the raw files only."""
    m = pd.read_parquet(SNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "count_long_short_ratio"]).dropna()
    m["t"] = pd.to_datetime(m["create_time"], utc=True) + pd.Timedelta(minutes=5)
    a = pd.merge_asof(pd.DataFrame(dict(t=grid)), m.sort_values("t")[["t", "count_long_short_ratio"]].astype({"count_long_short_ratio": float}), on="t", direction="backward", tolerance=2 * H)
    r = pd.Series(a["count_long_short_ratio"].to_numpy(), index=grid)
    z = (r - r.rolling(2160, min_periods=720).mean()) / r.rolling(2160, min_periods=720).std()
    z24 = z.rolling(24, min_periods=12).mean().reindex(days)
    k = pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet", columns=["timestamp", "close"])
    k.index = pd.to_datetime(k["timestamp"], utc=True) + H
    c = k[~k.index.duplicated(keep="last")]["close"].astype(float).reindex(grid)
    d = c[c.index.hour == 0]
    reg = np.sign(d - d.rolling(200, min_periods=60).mean()).reindex(days)
    side = pd.Series(np.where(z24 > .75, -1.0, np.where(z24 < -.75, 1.0, 0.0)), index=days)
    return side * np.where(side * reg > 0, 1.0, 0.5), c


def raw_taker_book(w, c, s, grid, fee):
    """Hourly net of one coin: position decided at D's row is held on rows D+1h .. D+24h; funding at the floor hour; fee on the weight change, paid at D+1h."""
    f = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet", columns=["timestamp", "funding_rate"])
    fund = pd.Series(f["funding_rate"].astype(float).to_numpy(), index=pd.to_datetime(f["timestamp"], utc=True).dt.floor("h")).groupby(level=0).sum().reindex(grid).fillna(0.0)
    pos = (w / 3).reindex(grid).ffill().fillna(0.0).shift(1).fillna(0.0)
    r = pos * c.pct_change(fill_method=None).fillna(0.0) - pos * fund
    cost = ((w / 3).diff().fillna(w / 3).abs() * fee)
    cost.index = cost.index + H
    r = r - cost.reindex(grid).fillna(0.0)
    return r.groupby(r.index.floor("D")).sum()


def unchanged(fn, x, cut, rng):
    """fn(x) before position `cut` must not move when x after `cut` is replaced by noise."""
    y = x.copy()
    y.iloc[cut:] = y.iloc[cut:] + rng.normal(0, 5, len(y) - cut)
    a, b = fn(x).iloc[:cut].to_numpy(), fn(y).iloc[:cut].to_numpy()
    return bool(np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-9)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    grid, days = lab.grid, lab.days
    Z = {s: lab.fr[s]["z24"].reindex(days) for s in ca.REF}
    REG = {s: pd.Series(cv.regime(lab.fr[s]), index=lab.fr[s].index).reindex(days) for s in ca.REF}
    wbase = {s: weights(Z[s], REG[s]) for s in ca.REF}

    # 1. independent rebuild
    ce.TAKER = 0.0005
    res["weights"], engine, raw = {}, [], []
    mask = (days >= rc.SEL0) & (days < rc.END)
    for s in ca.REF:
        w, c = raw_weights(s, grid, days)
        res["weights"][s] = dict(days=int(mask.sum()), equal_share=round(float((w[mask] == wbase[s][mask]).mean()), 5))
        n, _, _ = ce.coin_book(lab.fr[s], wbase[s], pd.Series(1 / 3, index=days), "taker")
        engine.append(s20.win(n, sr.START, sr.END))
        raw.append(s20.win(raw_taker_book(w, c, s, grid, 0.0005), sr.START, sr.END))
    e, r = [pd.concat(x, axis=1).fillna(0).sum(axis=1) for x in (engine, raw)]
    both = pd.concat([e, r], axis=1).dropna()
    both = both[(both.index >= rc.SEL0) & (both.index < rc.END)]
    res["taker_book"] = dict(engine_sharpe=round(rc.sharpe(both.iloc[:, 0]), 4), raw_rebuild_sharpe=round(rc.sharpe(both.iloc[:, 1]), 4), max_abs_daily_diff=float((both.iloc[:, 0] - both.iloc[:, 1]).abs().max()), corr=round(float(both.corr().iloc[0, 1]), 6))

    # 2. leak checks
    rng = np.random.default_rng(20261109)
    s = "BTC"
    f = lab.fr[s]
    lc = np.log(f["close"])
    X = pd.concat({h: (lc - lc.shift(h)).reindex(days) for h in (1, 4, 24, 72, 168)}, axis=1)
    cut = 1200

    def leaky(z):
        ok = z.notna() & X.notna().all(axis=1)
        A = np.column_stack([np.ones(int(ok.sum())), X[ok].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, z[ok].to_numpy(), rcond=None)
        out = z.copy()
        out[ok] = z[ok].to_numpy() - A @ beta
        return out
    ratio = cn.glob_ratio(s, grid)
    res["leak"] = dict(RESID_clean=unchanged(lambda z: residual_signal(z, X), Z[s], cut, rng), rescale_clean=unchanged(lambda z: rescaled(z, Z[s]), Z[s], cut, rng),
                       HYST_clean=unchanged(lambda z: hysteresis(z, REG[s]), Z[s], cut, rng), RANK_clean=unchanged(rank_signal, ratio, 24 * 1200, rng),
                       full_sample_version_is_caught=not unchanged(leaky, Z[s], cut, rng))

    # 3. labels on missing inputs
    res["missing_inputs"] = {}
    for s in ca.REF:
        f = lab.fr[s]
        top = f["toptrader_z"].rolling(24, min_periods=12).mean().reindex(days)
        dz = Z[s] - f["z24"].shift(24).reindex(days)
        m = (Z[s].abs() >= .75) & mask
        res["missing_inputs"][s] = dict(f1_days=int(m.sum()), toptrader_nan=int((m & top.isna()).sum()), dz_nan=int((m & dz.isna()).sum()))

    # 4. common bet
    W = pd.DataFrame(wbase)[mask]
    same = (np.sign(W).abs().sum(axis=1) == 3) & (np.sign(W).sum(axis=1).abs() == 3)
    any_pos = np.sign(W).abs().sum(axis=1) > 0
    n, _, _ = zip(*[ce.coin_book(lab.fr[s], wbase[s], pd.Series(1 / 3, index=days), "taker") for s in ca.REF])
    book = pd.concat([s20.win(x, sr.START, sr.END) for x in n], axis=1).fillna(0).sum(axis=1).reindex(W.index).fillna(0.0)
    btc = lab.fr["BTC"]["close"].reindex(days).pct_change(fill_method=None).shift(-1).reindex(W.index).fillna(0.0)
    def beta(m):
        return round(float(np.cov(book[m], btc[m])[0, 1] / btc[m].var()), 3)
    long3, short3 = same & (np.sign(W).sum(axis=1) > 0), same & (np.sign(W).sum(axis=1) < 0)
    res["common_bet"] = dict(days_with_position=int(any_pos.sum()), all_three_same_side=int(same.sum()), share_of_position_days=round(float(same.sum() / any_pos.sum()), 3), beta_all_days=beta(pd.Series(True, index=W.index)),
                             beta_all_long_days=beta(long3), beta_all_short_days=beta(short3), all_long_days=int(long3.sum()), all_short_days=int(short3.sum()), mean_book_bps_all_long=round(float(book[long3].mean() * 1e4), 1), mean_book_bps_all_short=round(float(book[short3].mean() * 1e4), 1))
    print(json.dumps(res, indent=1))
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
