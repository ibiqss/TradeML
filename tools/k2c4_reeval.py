"""Re-measure K2/C4 after the 2026-10-12 review fixes with the unified decision generator and execution model.

Plan: analysis/strategy_factory/ideas/k2c4_reeval_20261012/PLAN.md (commit c89fd0ef). Rules and parameters unchanged.
Exploration only, not evidence.

Usage: python tools/k2c4_reeval.py OUT_DIR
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
import combo_context_study as cc  # noqa: E402
import cvd_oi_wf as cv  # noqa: E402
import k2c4_core as core  # noqa: E402

START = pd.Timestamp("2022-03-01", tz="UTC")
SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
F = 0.25
SEED, DRAWS = 20261012, 1000
NORMAL = __import__("statistics").NormalDist()
HOLDS = {"K2_72": {"K2": 72, "C4": 72}, "K2_168": {"K2": 168, "C4": 72}}


def load():
    frames, _ = cc.build()
    data = {}
    for s in cc.SYMBOLS:
        a = cv.extras(frames[s], s)
        a["_index"] = frames[s].index
        data[s] = a
    return data


def stats(tr):
    if not tr:
        return dict(trades=0)
    net = np.array([t["net"] for t in tr]) * 1e4
    times = pd.DatetimeIndex([t["entry_time"] for t in tr])
    blocks = (times.tz_convert(None).astype("int64") // (7 * 86400 * 10 ** 9))
    r = pd.Series(net - net.mean(), index=blocks).groupby(level=0).sum().to_numpy()
    var = (r ** 2).sum() / len(net) ** 2 * len(r) / (len(r) - 1) if len(r) > 2 else 0.0
    return dict(trades=len(net), net_bps=round(float(net.mean()), 1), win=round(float((net > 0).mean()), 3),
                t_week_cluster=round(float(net.mean() / math.sqrt(var)), 2) if var > 0 else None,
                by_year={str(y): [int((times.year == y).sum()), round(float(net[times.year == y].mean()), 1)] for y in sorted(set(times.year))})


def daily_mtm(trades, data):
    parts = []
    for t in trades:
        a = data[t["symbol"]]
        e, k, side = t["j"], t["exit_j"], t["side"]
        c = a["close"]
        value = np.array([side * (c[i] / c[e] - 1) for i in range(e, k)] + [side * (t["exit"] / c[e] - 1)])
        held = np.arange(k - e + 1) > 0  # settlements in (e, k]; a stop inside bar k exits before the one at k (as k2c4_core.execute)
        if t["status"] == "STOP":
            held[-1] = False
        pnl = np.diff(value, prepend=0.0) - side * np.nan_to_num(a["fund_hourly"][e:k + 1]) * held
        pnl[0] -= core.COST / 2
        pnl[-1] -= core.COST / 2
        parts.append(pd.Series(F * pnl, index=a["_index"][e:k + 1]))
    s = pd.concat(parts).groupby(level=0).sum()
    return s.groupby(s.index.floor("D")).sum()


def nw_t(x, lags=14):
    x = np.asarray(x, dtype=float)
    m, e, n = x.mean(), x - x.mean(), len(x)
    s = (e @ e) / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(m / math.sqrt(s / n)) if s > 0 else None


def deflated_sharpe(r, n_trials):
    r = np.asarray(r, dtype=float)
    T, sr = len(r), r.mean() / r.std(ddof=1)
    g3 = float(((r - r.mean()) ** 3).mean() / r.std() ** 3)
    g4 = float(((r - r.mean()) ** 4).mean() / r.std() ** 4)
    gamma = 0.5772156649
    sr0 = math.sqrt(1 / T) * ((1 - gamma) * NORMAL.inv_cdf(1 - 1 / n_trials) + gamma * NORMAL.inv_cdf(1 - 1 / (n_trials * math.e)))
    dsr = NORMAL.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return dict(n_trials=n_trials, daily_sr=round(float(sr), 4), annual_sr=round(float(sr * math.sqrt(365)), 2),
                null_max_annual_sr=round(float(sr0 * math.sqrt(365)), 2), dsr=round(float(dsr), 3))


def random_null(data, real, hold, rng):
    """Same context, same count per (playbook, coin, side), executed by the same execute(); compares total net."""
    groups = {}
    for t in real:
        groups[(t["playbook"], t["symbol"], t["side"])] = groups.get((t["playbook"], t["symbol"], t["side"]), 0) + 1
    pools = {}
    for (p, s, side), k in groups.items():
        a = data[s]
        idx = a["_index"]
        tsm = np.nan_to_num(a["tsmom"])
        ctx = (tsm <= -.5) if p == "K2" else (tsm * side >= .5)
        pools[(p, s, side)] = np.flatnonzero(ctx & (idx >= SPLIT) & (np.arange(len(idx)) + hold[p] < len(idx)))
    totals = []
    for _ in range(DRAWS):
        items = []
        for (p, s, side), k in groups.items():
            pool = pools[(p, s, side)]
            if len(pool) < k:
                continue
            for j in rng.choice(pool, size=k, replace=False):
                items.append((dict(playbook=p, symbol=s, j=int(j), time=data[s]["_index"][j], side=side), data[s]))
        tr, _ = core.execute(items, hold)
        totals.append(sum(t["net"] for t in tr if t["status"] != "PENDING"))
    return np.array(totals)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    data = load()
    decs = {s: core.decisions(a, a["_index"], s) for s, a in data.items()}
    report = dict(schema_version="k2c4_reeval_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan_commit="c89fd0ef",
                  raw_decisions={s: {p: sum(d["playbook"] == p for d in v) for p in ("K2", "C4")} for s, v in decs.items()})
    rng = np.random.default_rng(SEED)
    for label, hold in HOLDS.items():
        sec = {}
        for use in (("K2",), ("C4",), ("K2", "C4")):
            items = [(d, data[s]) for s, v in decs.items() for d in v if d["playbook"] in use]
            trades, skipped = core.execute(items, hold, start=START)
            done = [t for t in trades if t["status"] != "PENDING"]
            name = "+".join(use)
            entry = dict(skipped=skipped, pending=len(trades) - len(done))
            for period, sel in (("train", lambda t: t["entry_time"] < SPLIT), ("test", lambda t: t["entry_time"] >= SPLIT)):
                tr = [t for t in done if sel(t)]
                entry[period] = stats(tr)
                entry[f"{period}_by_coin"] = {s: stats([t for t in tr if t["symbol"] == s]) for s in cc.SYMBOLS}
            test = [t for t in done if t["entry_time"] >= SPLIT]
            if test:
                daily = daily_mtm(test, data)
                daily = daily.reindex(pd.date_range(SPLIT, daily.index.max(), freq="D", tz="UTC")).fillna(0.0)
                entry["test_portfolio"] = dict(days=len(daily), annual_pct=round(float(daily.mean() * 365 * 100), 2),
                                               nw_t_lag14=round(nw_t(daily.to_numpy()), 2), dsr=[deflated_sharpe(daily.to_numpy(), n) for n in (100, 500, 2000)])
                null = random_null(data, test, hold, rng)
                real = sum(t["net"] for t in test)
                entry["wallet_random_null"] = dict(draws=DRAWS, real_total_net_pct=round(real * 100, 1), null_median_pct=round(float(np.median(null) * 100), 1),
                                                   null_p90_pct=round(float(np.quantile(null, .9) * 100), 1), share_ge_real=round(float(np.mean(null >= real)), 4))
            sec[name] = entry
            print(label, name, json.dumps({k: entry[k] for k in ("train", "test")}, ensure_ascii=False), flush=True)
            print("   by coin (test):", {s: (v.get("trades"), v.get("net_bps")) for s, v in entry["test_by_coin"].items()},
                  "| portfolio:", entry.get("test_portfolio", {}).get("nw_t_lag14"), "| null:", entry.get("wallet_random_null"), flush=True)
        report[label] = sec
    out.mkdir(parents=True, exist_ok=True)
    (out / "k2c4_reeval.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
