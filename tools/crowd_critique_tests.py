"""Seven suggested CROWD-F1 changes under one fixed rule, plus F1's side / coin / funding breakdown (plan analysis/reports/critique_20261109/PLAN_critique.md).
Usage: python tools/crowd_critique_tests.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
from crowd_signal_variants import MIN_TRAIN, TRAIN, weights  # noqa: E402
from gate_reeval import paired_gain  # noqa: E402

TH, EXIT = 0.75, 0.30
MASKS = dict(half1=lambda x: x.index < rc.HALF, half2=lambda x: (x.index >= rc.HALF) & (x.index < rc.SEL1), test=lambda x: x.index >= rc.SEL1)


def rescaled(x, ref):
    """x scaled to ref's dispersion over the previous TRAIN days; ref itself during the warm-up."""
    out = ref.copy()
    X, R = x.to_numpy(), ref.to_numpy()
    ok = np.isfinite(X) & np.isfinite(R)
    for i in range(len(X)):
        tr = np.flatnonzero(ok[max(0, i - TRAIN):i]) + max(0, i - TRAIN)
        if ok[i] and len(tr) >= MIN_TRAIN:
            out.iloc[i] = X[i] * R[tr].std(ddof=1) / X[tr].std(ddof=1)
    return out


def hysteresis(z, reg):
    pos, side = np.zeros(len(z)), 0.0
    for i, v in enumerate(z.to_numpy()):
        if not np.isfinite(v):
            side = 0.0
        elif abs(v) > TH:
            side = -np.sign(v)
        elif side != 0.0 and not (-np.sign(v) == side and abs(v) > EXIT):
            side = 0.0
        pos[i] = side
    return pd.Series(pos * np.where(pos * reg.to_numpy() > 0, 1.0, 0.5), index=z.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days, grid = lab.days, lab.grid
    Z, REG, LOGZ, TOPZ, FWD, SIGMA, DZ = {}, {}, {}, {}, {}, {}, {}
    for s in ca.REF:
        f = lab.fr[s]
        Z[s] = f["z24"].reindex(days)
        REG[s] = pd.Series(cv.regime(f), index=f.index).reindex(days)
        LOGZ[s] = cc.z(np.log(cn.glob_ratio(s, grid))).rolling(24, min_periods=12).mean().reindex(days)
        TOPZ[s] = f["toptrader_z"].rolling(24, min_periods=12).mean().reindex(days)
        FWD[s] = (f["close"].shift(-24) / f["close"] - 1).reindex(days)
        SIGMA[s] = f["close"].reindex(days).pct_change(fill_method=None).rolling(30, min_periods=20).std()
        DZ[s] = Z[s] - f["z24"].shift(24).reindex(days)

    def book(w, mode="maker"):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], w[s], pd.Series(1 / 3, index=days), mode, lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        return x[(x.index >= rc.SEL0) & (x.index < rc.END)]

    def stats(x):
        eq = (1 + x).cumprod()
        return dict(sharpe=round(rc.sharpe(x), 2), **{k: round(rc.sharpe(x[m(x)]), 2) for k, m in MASKS.items()}, annual_pct=round(float(eq.iloc[-1] ** (365 / len(x)) - 1) * 100, 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1))

    wbase = {s: weights(Z[s], REG[s]) for s in ca.REF}
    base = book(wbase)
    res = dict(schema_version="crowd_critique_tests_v1", base=stats(base), facts={}, variants={}, breakdown={})

    def fact(mask_of, groups):
        rows = []
        for s in ca.REF:
            m = (Z[s].abs() >= TH) & FWD[s].notna() & (days >= rc.SEL0) & (days < rc.END)
            rows.append(pd.DataFrame(dict(ret=-np.sign(Z[s][m]) * FWD[s][m] * 1e4, g=mask_of(s)[m])))
        F = pd.concat(rows).sort_index()
        pers = dict(selection=F.index < rc.SEL1, half1=F.index < rc.HALF, half2=(F.index >= rc.HALF) & (F.index < rc.SEL1), test=F.index >= rc.SEL1, all=np.ones(len(F), bool))
        return {p: {g: dict(n=int(((F.g == g) & m).sum()), mean_bps=round(float(F.ret[(F.g == g) & m].mean()), 1), t=round(rc.tstat_clustered(F.ret[(F.g == g) & m], F.index[(F.g == g) & m]), 2)) for g in groups} for p, m in pers.items()}

    top = {s: pd.Series(np.where(TOPZ[s].isna(), "missing", np.where(np.sign(TOPZ[s]) == np.sign(Z[s]), "same", "diverge")), index=days) for s in ca.REF}  # missing input: no label, no filter
    res["facts"]["top"] = fact(lambda s: top[s], ("same", "diverge"))
    four = {s: pd.Series(np.where(Z[s] > 0, "long_", "short_"), index=days) + pd.Series(np.where(np.sign(DZ[s]) == np.sign(Z[s]), "piling", "unwinding"), index=days) for s in ca.REF}
    groups4 = ("long_piling", "long_unwinding", "short_piling", "short_unwinding")
    res["facts"]["speed4"] = fact(lambda s: four[s], groups4)
    print("facts top", res["facts"]["top"]["all"], "| test", res["facts"]["top"]["test"], flush=True)
    print("facts speed4", res["facts"]["speed4"]["all"], "| test", res["facts"]["speed4"]["test"], flush=True)
    sel4, seltop = res["facts"]["speed4"]["selection"], res["facts"]["top"]["selection"]
    keep4 = {max(("long_piling", "long_unwinding"), key=lambda g: sel4[g]["mean_bps"]), max(("short_piling", "short_unwinding"), key=lambda g: sel4[g]["mean_bps"])}
    keeptop = max(("same", "diverge"), key=lambda g: seltop[g]["mean_bps"])
    res["chosen_on_selection"] = dict(speed4=sorted(keep4), top=keeptop)

    zdf = pd.DataFrame(Z)
    rel = zdf.sub(zdf.mean(axis=1), axis=0)
    wrel = {s: weights(rescaled(rel[s], Z[s]), REG[s]) for s in ca.REF}
    mean_w = pd.DataFrame(wrel).mean(axis=1)
    sig = pd.DataFrame(SIGMA)
    iv = (1 / sig).div((1 / sig).mean(axis=1), axis=0).fillna(1.0)
    W = dict(LOG={s: weights(LOGZ[s], REG[s]) for s in ca.REF}, REL=wrel, REL_NEUTRAL={s: wrel[s] - mean_w for s in ca.REF}, HYST={s: hysteresis(Z[s], REG[s]) for s in ca.REF},
             INVVOL={s: wbase[s] * iv[s] for s in ca.REF}, TOP={s: wbase[s].where(top[s].isin((keeptop, "missing")), 0.0) for s in ca.REF}, SPEED4={s: wbase[s].where(four[s].isin(keep4), 0.0) for s in ca.REF})
    pv = {}
    for n, w in W.items():
        x = book(w).reindex(base.index).fillna(0.0)
        g = paired_gain(base.to_numpy(), x.to_numpy())
        pv[n] = g["p_gain_le_0"]
        res["variants"][n] = dict(**stats(x), vs_f1=dict(**g, **{k: round(rc.sharpe(x[m(x)]) - rc.sharpe(base[m(base)]), 3) for k, m in MASKS.items()}), trade_days_share=round(float(np.mean([(w[s] != 0).reindex(base.index).mean() for s in ca.REF])), 3))
        print(n, res["variants"][n], flush=True)
    order, cut = sorted(pv, key=pv.get), 0
    for i, n in enumerate(order, 1):
        cut = i if pv[n] <= 0.20 * i / len(order) else cut
    for i, n in enumerate(order, 1):
        v = res["variants"][n]["vs_f1"]
        res["variants"][n]["paper_watch"] = bool(i <= cut and pv[n] <= 0.10 and min(v["half1"], v["half2"], v["test"]) >= 0)
    print("paper_watch", {n: v["paper_watch"] for n, v in res["variants"].items()}, flush=True)

    # breakdown of F1
    b = res["breakdown"]
    b["long_side"] = stats(book({s: wbase[s].clip(lower=0) for s in ca.REF}))
    b["short_side"] = stats(book({s: wbase[s].clip(upper=0) for s in ca.REF}))
    b["coins"] = {c: stats(book({s: wbase[s] if s == c else wbase[s] * 0 for s in ca.REF})) for c in ca.REF}
    price, fund, net = 0.0, 0.0, float(base.sum())
    for s in ca.REF:
        f = lab.fr[s]
        held = (wbase[s] / 3).reindex(f.index).ffill().fillna(0.0).shift(1).fillna(0.0)
        m = (f.index >= rc.SEL0) & (f.index < rc.END)
        price += float((held * f["close"].pct_change(fill_method=None).fillna(0.0))[m].sum())
        fund += float((-held * f["fund_hourly"])[m].sum())
    yrs = len(base) / 365
    b["annual_arithmetic_pct"] = dict(price=round(price / yrs * 100, 1), funding=round(fund / yrs * 100, 1), costs_and_slippage=round((net - price - fund) / yrs * 100, 1), net=round(net / yrs * 100, 1))
    btc = lab.fr["BTC"]["close"].reindex(days).pct_change(fill_method=None).shift(-1).reindex(base.index).fillna(0.0)
    b["beta_to_btc"], b["corr_to_btc"] = round(float(np.cov(base, btc)[0, 1] / btc.var()), 3), round(float(base.corr(btc)), 3)
    for rt, side in ((20, 0.0010), (40, 0.0020)):
        ce.TAKER = side
        b[f"taker_round_trip_{rt}bps"] = stats(book(wbase, "taker"))
    print("breakdown", b, flush=True)
    (out / "crowd_critique_tests.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
