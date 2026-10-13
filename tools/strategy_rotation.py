"""Monthly strategy rotation (factor momentum) over the strategy library.

Plan: analysis/strategy_factory/ideas/strategy_rotation_20261013/PLAN.md (commit 357f719a). Exploration only.

Usage: python tools/strategy_rotation.py LIBRARY_PARQUET OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EVAL_START, END = pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
LAST11 = (pd.Timestamp("2025-11-01", tz="UTC"), END)
TARGET, CAP, SWITCH = 0.15, 3.0, 0.001
SEED, DRAWS = 20261013, 1000


def sharpe(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std() > 0 else float("nan")


def summary(r):
    r = r[(r.index >= EVAL_START) & (r.index < END)]
    eq = (1 + r).cumprod()
    l11 = r[(r.index >= LAST11[0]) & (r.index < LAST11[1])]
    return dict(annual_pct=round(float(r.mean() * 365 * 100), 1), sharpe=round(sharpe(r), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), last11_total_pct=round(float(((1 + l11).prod() - 1) * 100), 1),
                last11_sharpe=round(sharpe(l11), 2), by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in r.groupby(r.index.year)})


def months():
    return list(pd.date_range(EVAL_START, END, freq="MS", tz="UTC"))


def scales(lib, t):
    vol = lib[(lib.index < t) & (lib.index >= t - pd.Timedelta(days=60))].std() * math.sqrt(365)
    return (TARGET / vol.replace(0, np.nan)).clip(upper=CAP).fillna(0.0)


def rotate(lib, N, K, pick=None):
    out, prev, log = [], {}, []
    ms = months()
    for start, stop in zip(ms, ms[1:] + [END]):
        hist = lib[(lib.index < start) & (lib.index >= start - pd.DateOffset(months=N))]
        if pick is None:
            score = hist.apply(sharpe).dropna()
            score = score[hist.count() >= N * 20]
            chosen = list(score.sort_values(ascending=False).index[:K])
        else:
            chosen = pick(start)
        sc = scales(lib, start)[chosen]
        w = {c: float(sc[c]) / K for c in chosen}
        cur = lib.loc[(lib.index >= start) & (lib.index < stop), chosen].mul(pd.Series(w)).sum(axis=1)
        turnover = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev))
        if len(cur):
            cur.iloc[0] -= turnover * SWITCH
        out.append(cur)
        prev = w
        log.append(dict(month=start.strftime("%Y-%m"), chosen=chosen))
    return pd.concat(out), log


def momentum_ic(lib, N):
    ics = []
    ms = months()
    for start, stop in zip(ms, ms[1:] + [END]):
        hist = lib[(lib.index < start) & (lib.index >= start - pd.DateOffset(months=N))]
        nxt = lib[(lib.index >= start) & (lib.index < stop)]
        a, b = hist.apply(sharpe), nxt.mean()
        ok = a.notna() & b.notna()
        if ok.sum() > 10:
            ics.append(a[ok].rank().corr(b[ok].rank()))
    ics = np.array(ics)
    return dict(mean_ic=round(float(ics.mean()), 3), t=round(float(ics.mean() / ics.std(ddof=1) * math.sqrt(len(ics))), 2), months=len(ics))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    lib = pd.read_parquet(sys.argv[1])
    lib.index = pd.DatetimeIndex(lib.index).tz_convert("UTC") if lib.index.tz is not None else pd.DatetimeIndex(lib.index).tz_localize("UTC")
    out = Path(sys.argv[2])
    grid = {}
    for N in (3, 6, 12):
        for K in (3, 5, 10):
            r, log = rotate(lib, N, K)
            grid[f"N{N}_K{K}"] = summary(r)
            if (N, K) == (6, 5):
                main_r, main_log = r, log
            print(f"N{N} K{K}", grid[f"N{N}_K{K}"], flush=True)
    ew, _ = rotate(lib, 6, lib.shape[1], pick=lambda t: list(lib.columns))
    bench = dict(all_equal_risk=summary(ew), trend_long=summary(lib["ARCH_TREND_LONG"]))
    rng = np.random.default_rng(SEED)
    cols = list(lib.columns)
    real_total = float((1 + main_r[(main_r.index >= EVAL_START)]).prod() - 1)
    null = []
    for _ in range(DRAWS):
        r, _ = rotate(lib, 6, 5, pick=lambda t: list(rng.choice(cols, size=5, replace=False)))
        null.append(float((1 + r).prod() - 1))
    null = np.array(null)
    ic = {f"N{N}": momentum_ic(lib, N) for N in (3, 6, 12)}
    verdict = bool(grid["N6_K5"]["sharpe"] > bench["all_equal_risk"]["sharpe"] and np.mean(null >= real_total) <= .10 and ic["N6"]["mean_ic"] > 0)
    res = dict(schema_version="strategy_rotation_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan_commit="357f719a", streams=lib.shape[1],
               grid=grid, benchmarks=bench, strategy_momentum_ic=ic,
               null=dict(draws=DRAWS, real_total_pct=round(real_total * 100, 1), null_median_pct=round(float(np.median(null) * 100), 1),
                         null_p90_pct=round(float(np.quantile(null, .9) * 100), 1), share_ge_real=round(float(np.mean(null >= real_total)), 3)),
               rotation_carries_information=verdict, main_rule_picks=main_log)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rotation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("bench", bench, flush=True)
    print("IC", ic, "null", res["null"], "carries info:", verdict, flush=True)
    print("last 6 months picks:", main_log[-6:], flush=True)


if __name__ == "__main__":
    main()
