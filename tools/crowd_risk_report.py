"""Risk report numbers for CROWD_MA200: official (P3 taker BASE) and candidate (P3 maker + volume-spike sizing S_VOL).

Descriptive risk measurement on previously inspected history (2022-03 -> 2026-10-14); no rule is selected here.
Outputs: return distribution, VaR/ES, drawdown episodes, exposure, block-bootstrap 12-month forward distribution (as-is and with the mean
halved), and portfolio drawdown de-risk overlays (diagnostic only).
Usage: python tools/crowd_risk_report.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import combo_context_study as cc  # noqa: E402
from crowd_sizing import pct, mult  # noqa: E402

START, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC")
HOUR = pd.Timedelta(hours=1)
SEED = 20261015


def books():
    grid = pd.date_range(cc.START + HOUR, cc.END, freq="h", tz="UTC")
    days = grid[grid.hour == 0]
    frames = {s: ca.ctx_frame(s, grid) for s in ca.REF}
    base = cv.variants()["BASE"]
    import maker_execution as mx
    wins = {s: mx.windows(s) for s in ca.REF}
    out = {}
    for name, cost, sized in (("OFFICIAL_taker_base", "taker", False), ("CANDIDATE_maker_svol", "maker", True)):
        nets, gross, pos = [], [], {}
        for s, f in frames.items():
            w = pd.Series(base(f), index=grid).reindex(days)
            if sized:
                w = w * pd.Series(mult(pct(f["volume_z"].reindex(days)).fillna(0.5)), index=days)
            n, g, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), cost, wins[s])
            nets.append(n)
            gross.append(g)
            pos[s] = w / 3
        d = pd.DataFrame(dict(net=pd.concat(nets, axis=1).fillna(0).sum(axis=1), gross=pd.concat(gross, axis=1).fillna(0).sum(axis=1)))
        d = d[(d.index >= START) & (d.index < END)]
        p = pd.DataFrame(pos)
        out[name] = (d, p[(p.index >= START) & (p.index < END)])
    return out


def episodes(r, k=5):
    eq = (1 + r).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1
    eps, in_dd, start = [], False, None
    for t, v in dd.items():
        if v < 0 and not in_dd:
            in_dd, start = True, t
        if in_dd and v == 0:
            seg = dd[start:t]
            eps.append(dict(peak=str((start - pd.Timedelta(days=1)).date()), trough=str(seg.idxmin().date()), recovered=str(t.date()),
                            depth_pct=round(float(seg.min() * 100), 1), days_to_trough=int((seg.idxmin() - start).days), days_total=int((t - start).days)))
            in_dd = False
    if in_dd:
        seg = dd[start:]
        eps.append(dict(peak=str((start - pd.Timedelta(days=1)).date()), trough=str(seg.idxmin().date()), recovered=None,
                        depth_pct=round(float(seg.min() * 100), 1), days_to_trough=int((seg.idxmin() - start).days), days_total=int((dd.index[-1] - start).days)))
    eps.sort(key=lambda e: e["depth_pct"])
    under = float((dd < 0).mean())
    return eps[:k], round(under, 3)


def stats(r, gross, pos):
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    wk = (1 + r).resample("W").prod() - 1
    mo = (1 + r).resample("ME").prod() - 1
    q = r.quantile([0.01, 0.05])
    streak, cur = 0, 0
    for v in mo:
        cur = cur + 1 if v < 0 else 0
        streak = max(streak, cur)
    eps, under = episodes(r)
    net_exp = pos.sum(axis=1)
    return dict(cagr_pct=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 1), ann_vol_pct=round(float(r.std() * math.sqrt(365) * 100), 1),
                sharpe=round(float(r.mean() / r.std() * math.sqrt(365)), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                worst_day_pct=round(float(r.min() * 100), 2), best_day_pct=round(float(r.max() * 100), 2),
                worst_week_pct=round(float(wk.min() * 100), 1), worst_month_pct=round(float(mo.min() * 100), 1), best_month_pct=round(float(mo.max() * 100), 1),
                var95_day_pct=round(float(-q[0.05] * 100), 2), var99_day_pct=round(float(-q[0.01] * 100), 2),
                es95_day_pct=round(float(-r[r <= q[0.05]].mean() * 100), 2), es99_day_pct=round(float(-r[r <= q[0.01]].mean() * 100), 2),
                positive_months_share=round(float((mo > 0).mean()), 2), longest_losing_month_streak=int(streak), share_of_days_under_water=under,
                top_drawdowns=eps, mean_gross_exposure=round(float(gross.mean()), 3), max_gross_exposure=round(float(pos.abs().sum(axis=1).max()), 3),
                share_days_flat=round(float((pos.abs().sum(axis=1) == 0).mean()), 3),
                net_exposure_mean=round(float(net_exp.mean()), 3), net_long_days_share=round(float((net_exp > 0).mean()), 3),
                net_short_days_share=round(float((net_exp < 0).mean()), 3),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in r.groupby(r.index.year)})


def bootstrap(r, rng, draws=5000, horizon=365, blk=30, haircut=False):
    x = r.to_numpy()
    if haircut:
        x = x - x.mean() / 2
    n = len(x)
    tot, dds = [], []
    for _ in range(draws):
        st = rng.integers(0, n - blk, int(math.ceil(horizon / blk)))
        path = np.concatenate([x[s:s + blk] for s in st])[:horizon]
        eq = np.cumprod(1 + path)
        tot.append(eq[-1] - 1)
        dds.append((eq / np.maximum.accumulate(eq) - 1).min())
    tot, dds = np.array(tot), np.array(dds)
    return dict(median_return_pct=round(float(np.median(tot) * 100), 1), p05_return_pct=round(float(np.quantile(tot, .05) * 100), 1),
                p95_return_pct=round(float(np.quantile(tot, .95) * 100), 1), prob_loss=round(float((tot < 0).mean()), 3),
                median_max_dd_pct=round(float(np.median(dds) * 100), 1), p95_worst_dd_pct=round(float(np.quantile(dds, .05) * 100), 1),
                prob_dd_worse_than_30=round(float((dds <= -0.30).mean()), 3))


def overlay(r, rule):
    """Portfolio drawdown de-risk: size multiplier from the running drawdown known at the previous day's close."""
    eq, peak, out = 1.0, 1.0, []
    for v in r.to_numpy():
        dd = eq / peak - 1
        m = rule(dd)
        x = v * m
        out.append(x)
        eq *= 1 + v  # the strategy's own equity drives the state (shadow curve)
        peak = max(peak, eq)
    return pd.Series(out, index=r.index)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    res = dict(schema_version="crowd_risk_report_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", window=[str(START.date()), str(END.date())], configs={})
    for name, (d, p) in books().items():
        r = d["net"]
        s20 = 0.20 / (r.std() * math.sqrt(365))
        cfg = dict(natural_scale=stats(r, d["gross"], p), vol20_scale_factor=round(float(s20), 3), vol20=stats(r * s20, d["gross"] * s20, p * s20),
                   bootstrap_12m_vol20=dict(as_is=bootstrap(r * s20, rng), mean_halved=bootstrap(r * s20, rng, haircut=True)))
        overlays = dict(
            halve_below_15=lambda dd: 0.5 if dd <= -0.15 else 1.0,
            halve_below_10_flat_below_25=lambda dd: 0.0 if dd <= -0.25 else (0.5 if dd <= -0.10 else 1.0))
        ov = {}
        for k, fn in overlays.items():
            x = overlay(r * s20, fn)
            eq = (1 + x).cumprod()
            ov[k] = dict(cagr_pct=round(float((eq.iloc[-1] ** (365 / len(x)) - 1) * 100), 1), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2),
                         max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1))
        cfg["drawdown_overlays_vol20_diagnostic"] = ov
        res["configs"][name] = cfg
        ns, v = cfg["natural_scale"], cfg["vol20"]
        print(f"== {name}")
        print(" natural:", {k: ns[k] for k in ("cagr_pct", "ann_vol_pct", "sharpe", "max_dd_pct", "worst_day_pct", "worst_week_pct", "worst_month_pct", "var99_day_pct",
                                               "es99_day_pct", "positive_months_share", "longest_losing_month_streak", "share_of_days_under_water",
                                               "mean_gross_exposure", "max_gross_exposure", "share_days_flat", "net_long_days_share", "net_short_days_share")})
        print(" by year:", ns["by_year"])
        print(" top drawdowns:", ns["top_drawdowns"][:3])
        print(f" vol20 (x{cfg['vol20_scale_factor']}):", {k: v[k] for k in ("cagr_pct", "max_dd_pct", "worst_day_pct", "worst_month_pct", "var99_day_pct", "max_gross_exposure")})
        print(" bootstrap 12m @20% vol:", cfg["bootstrap_12m_vol20"])
        print(" overlays:", ov)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_risk_report.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
