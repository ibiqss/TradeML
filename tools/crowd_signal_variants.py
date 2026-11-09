"""CROWD-F1 signal definition variants: price-purged residual, percentile rank, pile-up speed (plan analysis/reports/small_capital_20261109/PLAN_signal_variants.md).
Usage: python tools/crowd_signal_variants.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_noise as cn  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import research_core as rc  # noqa: E402
from gate_reeval import paired_gain  # noqa: E402
from small_capital import real_w  # noqa: E402

TH = 0.75
EQUITY = 200.0
PAST = (1, 4, 24, 72, 168)
TRAIN, MIN_TRAIN = 365, 120
WIN, MIN_WIN = 90 * 24, 30 * 24


def residual_signal(z, X):
    """z (daily) minus its fit on X, fitted per day on the previous TRAIN days only and rescaled to z's own training dispersion; raw z during the warm-up."""
    out = z.copy()
    Z, A = z.to_numpy(), np.column_stack([np.ones(len(X)), X.to_numpy()])
    ok = np.isfinite(Z) & np.isfinite(A).all(axis=1)
    for i in range(len(Z)):
        tr = np.flatnonzero(ok[max(0, i - TRAIN):i]) + max(0, i - TRAIN)
        if not ok[i] or len(tr) < MIN_TRAIN:
            continue
        beta, *_ = np.linalg.lstsq(A[tr], Z[tr], rcond=None)
        res = Z[tr] - A[tr] @ beta
        out.iloc[i] = (Z[i] - A[i] @ beta) * Z[tr].std(ddof=1) / res.std(ddof=1)
    return out


def rank_signal(ratio):
    """24 h mean of the normal score of the ratio's rolling 90-day percentile rank."""
    p = ratio.rolling(WIN, min_periods=MIN_WIN).rank(pct=True).clip(0.0005, 0.9995)
    return pd.Series(norm.ppf(p), index=ratio.index).rolling(24, min_periods=12).mean()


def weights(x, reg):
    """F1 weight from any signal on the z24 scale (crowd_noise.crowd_w rule)."""
    v = x.to_numpy()
    side = np.where(v > TH, -1.0, np.where(v < -TH, 1.0, 0.0))
    side[np.isnan(v)] = 0.0
    return pd.Series(side * np.where(side * reg.to_numpy() > 0, 1.0, 0.5), index=x.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days, grid = lab.days, lab.grid
    Z, REG, SIG, DZ, FWD = {}, {}, {}, {}, {}
    for s in ca.REF:
        f = lab.fr[s]
        z24 = f["z24"]
        Z[s] = z24.reindex(days)
        REG[s] = pd.Series(cv.regime(f), index=f.index).reindex(days)
        lc = np.log(f["close"])
        X = pd.concat({h: (lc - lc.shift(h)).reindex(days) for h in PAST}, axis=1)
        SIG[s] = dict(RESID=residual_signal(Z[s], X), RANK=rank_signal(cn.glob_ratio(s, grid)).reindex(days))
        DZ[s] = Z[s] - z24.shift(24).reindex(days)
        FWD[s] = (f["close"].shift(-24) / f["close"] - 1).reindex(days)

    def book(w, lots=False):
        parts = []
        for s in ca.REF:
            ws = real_w(w[s], s, EQUITY) if lots else w[s]
            n, _, _ = ce.coin_book(lab.fr[s], ws, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        return x[(x.index >= rc.SEL0) & (x.index < rc.END)]

    def stats(x):
        eq = (1 + x).cumprod()
        return dict(sharpe=round(rc.sharpe(x), 2), **{k: round(rc.sharpe(x[m(x)]), 2) for k, m in MASKS.items()}, annual_pct=round(float(eq.iloc[-1] ** (365 / len(x)) - 1) * 100, 1),
                    max_dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1), by_year={str(y): round(rc.sharpe(x[x.index.year == y]), 2) for y in range(2022, 2027)})

    MASKS = dict(half1=lambda x: x.index < rc.HALF, half2=lambda x: (x.index >= rc.HALF) & (x.index < rc.SEL1), test=lambda x: x.index >= rc.SEL1)
    wbase = {s: weights(Z[s], REG[s]) for s in ca.REF}
    base = book(wbase)
    ref = rc.crowd(TH, "REAL_USDT_BNB")
    both = pd.concat([base, ref], axis=1).dropna()
    res = dict(schema_version="crowd_signal_variants_v1", sanity_max_abs_diff=float((both.iloc[:, 0] - both.iloc[:, 1]).abs().max()), base=stats(base), fact_speed={}, variants={})
    print("sanity", res["sanity_max_abs_diff"], "| F1", res["base"], flush=True)

    # speed fact: contrarian next-24h return, days with |z24| >= TH
    rows = []
    for s in ca.REF:
        m = (Z[s].abs() >= TH) & DZ[s].notna() & FWD[s].notna() & (days >= rc.SEL0) & (days < rc.END)
        side = -np.sign(Z[s][m])
        rows.append(pd.DataFrame(dict(ret=side * FWD[s][m] * 1e4, pile=np.sign(DZ[s][m]) == np.sign(Z[s][m]), s=s)))
    F = pd.concat(rows).sort_index()
    periods = dict(selection=F.index < rc.SEL1, half1=F.index < rc.HALF, half2=(F.index >= rc.HALF) & (F.index < rc.SEL1), test=F.index >= rc.SEL1, all=np.ones(len(F), bool))
    for per, m in periods.items():
        res["fact_speed"][per] = {g: dict(n=int(((F.pile == p) & m).sum()), mean_bps=round(float(F.ret[(F.pile == p) & m].mean()), 1), t=round(rc.tstat_clustered(F.ret[(F.pile == p) & m], F.index[(F.pile == p) & m]), 2))
                                  for g, p in (("piling", True), ("unwinding", False))}
        print("speed", per, res["fact_speed"][per], flush=True)
    sf = res["fact_speed"]["selection"]
    keep_pile = sf["piling"]["mean_bps"] >= sf["unwinding"]["mean_bps"]
    res["speed_group_chosen_on_selection"] = "piling" if keep_pile else "unwinding"

    W = {"RESID": {s: weights(SIG[s]["RESID"], REG[s]) for s in ca.REF}, "RANK": {s: weights(SIG[s]["RANK"], REG[s]) for s in ca.REF},
         "SPEED": {s: wbase[s].where((np.sign(DZ[s]) == np.sign(Z[s])) == keep_pile, 0.0) for s in ca.REF}}
    pvals = {}
    base200 = book(wbase, lots=True)
    res["base_200usd"] = stats(base200)
    for name, w in W.items():
        x = book(w).reindex(base.index).fillna(0.0)
        g = paired_gain(base.to_numpy(), x.to_numpy())
        pvals[name] = g["p_gain_le_0"]
        res["variants"][name] = dict(**stats(x), vs_f1=dict(**g, **{k: round(rc.sharpe(x[m(x)]) - rc.sharpe(base[m(base)]), 3) for k, m in MASKS.items()}),
                                     trade_days_share=round(float(np.mean([(w[s] != 0).reindex(base.index).mean() for s in ca.REF])), 3))
        y = book(w, lots=True).reindex(base200.index).fillna(0.0)
        res["variants"][name]["at_200usd"] = dict(**stats(y), vs_f1=paired_gain(base200.to_numpy(), y.to_numpy()))
        print(name, res["variants"][name], flush=True)
    order = sorted(pvals, key=pvals.get)
    cut = 0
    for i, n in enumerate(order, 1):
        if pvals[n] <= 0.20 * i / len(order):
            cut = i
    for i, n in enumerate(order, 1):
        v = res["variants"][n]["vs_f1"]
        res["variants"][n]["paper_watch"] = bool(i <= cut and pvals[n] <= 0.10 and min(v["half1"], v["half2"], v["test"]) >= 0)
        print(n, "PAPER_WATCH", res["variants"][n]["paper_watch"], flush=True)
    (out / "crowd_signal_variants.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
