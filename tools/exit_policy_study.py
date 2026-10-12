"""Exit policies for the K2 and C4 entries: excursion profile (descriptive) and 17 exit rules chosen on train, tested after.

Rules fixed in analysis/strategy_factory/ideas/exit_policies_20261012/HYPOTHESES.md (commit 36033a7f) before this tool
was run. Exploration only, not evidence.

Usage: python tools/exit_policy_study.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import cvd_oi_wf as cv  # noqa: E402
import playbook2_wf as p2  # noqa: E402
import playbook_param_wf as wf  # noqa: E402
import playbook_study as ps  # noqa: E402

SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
COST, MAX_H, PATH_H = 0.002, 72, 120
POLICIES = ([("FIXED_H", h) for h in (12, 24, 48, 72)] + [("TARGET_R", r) for r in (1, 1.5, 2, 3)] + [("TRAIL", l) for l in (6, 12, 24)]
            + [("TIME_STOP", t) for t in (6, 12, 24)] + [("MECHANISM", th) for th in (-.5, -1, -1.5)])


def exit_trade(a, e, side, policy):
    kind, x = policy
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]
    entry = c[e]
    stop = a["low24"][e] if side > 0 else a["high24"][e]
    risk = abs(entry / stop - 1)
    horizon = x if kind == "FIXED_H" else MAX_H
    target = entry * (1 + side * x * risk) if kind == "TARGET_R" else None
    best = 0.0
    k, price = e + horizon, None
    for kk in range(e + 1, e + horizon + 1):
        if side > 0 and l[kk] <= stop:
            k, price = kk, min(o[kk], stop)
            break
        if side < 0 and h[kk] >= stop:
            k, price = kk, max(o[kk], stop)
            break
        if target is not None and ((side > 0 and h[kk] >= target) or (side < 0 and l[kk] <= target)):
            k, price = kk, (max(o[kk], target) if side > 0 else min(o[kk], target))
            break
        best = max(best, (h[kk] / entry - 1) if side > 0 else (1 - l[kk] / entry))
        if kind == "TIME_STOP" and kk - e == x and best < .5 * risk:
            k, price = kk, c[kk]
            break
        if kind == "MECHANISM" and a["oi_24h_z"][kk] <= x:
            k, price = kk, c[kk]
            break
        if kind == "TRAIL":
            lo = kk - x + 1
            stop = max(stop, np.nanmin(l[lo:kk + 1])) if side > 0 else min(stop, np.nanmax(h[lo:kk + 1]))
    if price is None:
        price = c[k]
    paid = float(np.nansum(a["fund_hourly"][e + 1:k + 1]))
    return side * (price / entry - 1) - COST - side * paid, k - e


def excursion(a, e, side):
    end = min(e + PATH_H, len(a["close"]) - 1)
    entry = a["close"][e]
    fav = (a["high"][e + 1:end + 1] / entry - 1) if side > 0 else (1 - a["low"][e + 1:end + 1] / entry)
    adv = (1 - a["low"][e + 1:end + 1] / entry) if side > 0 else (a["high"][e + 1:end + 1] / entry - 1)
    r72 = side * (a["close"][e + 72] / entry - 1) if e + 72 < len(a["close"]) else np.nan
    return dict(mfe=float(np.nanmax(fav)), mfe_hour=int(np.nanargmax(fav)) + 1, mae=float(np.nanmax(adv)), mae_hour=int(np.nanargmax(adv)) + 1, r72=float(r72))


def entries():
    frames, _ = cc.build()
    out = {"K2": [], "C4": []}
    for s in cc.SYMBOLS:
        f = frames[s]
        f["btc_ret_24h_z"] = frames["BTC"]["ret_24h_z"]
        a = cv.extras(f, s)
        a["_index"] = f.index
        a2 = wf.extend(ps.arrays(f), f)
        for x in ps.simulate(a2, f.index, wf.build("K2", (0.5, 0.5, 12, 72), a2, s)):
            out["K2"].append((s, a, int(f.index.get_loc(x["t"])), -1.0, x["t"]))
        sp = cv.spec("C4", (1.5, 0.5, 0, 72), a)
        for x in p2.simulate(a, f.index, sp):
            e = int(f.index.get_loc(x["t"]))
            out["C4"].append((s, a, e, float(sp[0][e]), x["t"]))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(sys.argv[1])
    ents = entries()
    report = {}
    for name, rows in ents.items():
        ex = pd.DataFrame([dict(excursion(a, e, side), test=t >= SPLIT) for s, a, e, side, t in rows])
        profile = dict(trades=len(ex), mfe_median_bps=round(float(ex["mfe"].median() * 1e4), 1), mae_median_bps=round(float(ex["mae"].median() * 1e4), 1),
                       mfe_hour_quantiles={str(q): float(ex["mfe_hour"].quantile(q)) for q in (.25, .5, .75)},
                       mfe_hour_share={b: round(float(((ex["mfe_hour"] > lo) & (ex["mfe_hour"] <= hi)).mean()), 3)
                                       for b, lo, hi in (("≤12h", 0, 12), ("12–24h", 12, 24), ("24–48h", 24, 48), ("48–72h", 48, 72), ("72–120h", 72, 120))},
                       r72_over_mfe_median=round(float((ex["r72"] / ex["mfe"]).median()), 3))
        table = {}
        for pol in POLICIES:
            res = [(exit_trade(a, e, side, pol), t >= SPLIT) for s, a, e, side, t in rows]
            net = np.array([r[0][0] for r in res])
            hours = np.array([r[0][1] for r in res])
            te = np.array([r[1] for r in res])
            table[f"{pol[0]}_{pol[1]}"] = dict(train_bps=round(float(net[~te].mean() * 1e4), 1), test_bps=round(float(net[te].mean() * 1e4), 1),
                                               train_win=round(float((net[~te] > 0).mean()), 3), test_win=round(float((net[te] > 0).mean()), 3),
                                               mean_hours=round(float(hours.mean()), 1))
        chosen = max(table, key=lambda k: table[k]["train_bps"])
        base = table["FIXED_H_72"]
        report[name] = dict(profile=profile, policies=table, chosen=chosen, chosen_result=table[chosen],
                            passed=bool(table[chosen]["test_bps"] > 0 and table[chosen]["test_bps"] > base["test_bps"]),
                            test_better_than_72h=[k for k, v in table.items() if v["test_bps"] > base["test_bps"]])
        print(name, json.dumps(profile, ensure_ascii=False), flush=True)
        for k, v in table.items():
            print(f"  {k:14s} train {v['train_bps']:7.1f}  test {v['test_bps']:7.1f}  win {v['train_win']:.2f}/{v['test_win']:.2f}  ort. süre {v['mean_hours']}h", flush=True)
        print("  seçilen", chosen, table[chosen], "GEÇTİ" if report[name]["passed"] else "kaldı", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exit_policies.json").write_text(json.dumps(dict(schema_version="exit_policy_study_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                                                                hypotheses_commit="36033a7f", report=report), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
