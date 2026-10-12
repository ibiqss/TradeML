"""Long holds (up to 168h) for the K2 and C4 entries, with a same-context random-entry null.

Rules fixed in analysis/strategy_factory/ideas/long_hold_20261012/HYPOTHESES.md (commit d13dad93) before this tool
was run. Exploration only, not evidence.

Usage: python tools/long_hold_study.py OUT_DIR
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
import exit_policy_study as ep  # noqa: E402

SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
COST, LONGEST, SEED, DRAWS = 0.002, 168, 20261012, 2000
POLICIES = [("FIXED", 72), ("FIXED", 120), ("FIXED", 168), ("MECHANISM", 120), ("MECHANISM", 168), ("TARGET_R3", 168), ("TRAIL24", 168)]


def exit_trade(a, e, side, policy):
    kind, horizon = policy
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]
    entry = c[e]
    stop = a["low24"][e] if side > 0 else a["high24"][e]
    if not (np.isfinite(stop) and np.isfinite(entry)):
        return None
    risk = abs(entry / stop - 1)
    target = entry * (1 + side * 3 * risk) if kind == "TARGET_R3" else None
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
        if kind == "MECHANISM" and a["oi_24h_z"][kk] <= -1.5:
            k, price = kk, c[kk]
            break
        if kind == "TRAIL24":
            stop = max(stop, np.nanmin(l[kk - 23:kk + 1])) if side > 0 else min(stop, np.nanmax(h[kk - 23:kk + 1]))
    if price is None:
        price = c[k]
    paid = float(np.nansum(a["fund_hourly"][e + 1:k + 1]))
    return side * (price / entry - 1) - COST - side * paid


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    ents = ep.entries()
    rng = np.random.default_rng(SEED)
    report = {}
    for name, rows in ents.items():
        rows = [r for r in rows if r[2] + LONGEST < len(r[1]["close"])]
        te_mask = np.array([t >= SPLIT for *_, t in rows])
        table = {}
        for pol in POLICIES:
            net = np.array([exit_trade(a, e, side, pol) for s, a, e, side, t in rows], dtype=float)
            table[f"{pol[0]}_{pol[1]}"] = dict(train_bps=round(float(np.nanmean(net[~te_mask]) * 1e4), 1), test_bps=round(float(np.nanmean(net[te_mask]) * 1e4), 1),
                                               train_n=int((~te_mask).sum()), test_n=int(te_mask.sum()), test_win=round(float((net[te_mask] > 0).mean()), 3), _net=net)
        chosen = max(table, key=lambda k: table[k]["train_bps"])
        # same-context random-entry null on the test period (4-hour closes)
        pools = {}
        seen = {}
        for s, a, e, side, t in rows:
            seen.setdefault(s, a)
        for key in {chosen, "FIXED_72"}:
            pol = next(p for p in POLICIES if f"{p[0]}_{p[1]}" == key)
            pool = []
            for s, a in seen.items():
                index = a["_index"]
                ts = np.nan_to_num(a["tsmom"])
                ctx = (ts <= -.5) if name == "K2" else (np.abs(ts) >= .5)
                for e in np.flatnonzero(ctx & (index >= SPLIT) & (index.hour % 4 == 0)):
                    if e + LONGEST < len(index):
                        side = -1.0 if name == "K2" else float(np.sign(ts[e]))
                        r = exit_trade(a, e, side, pol)
                        if r is not None and np.isfinite(r):
                            pool.append(r)
            pool = np.array(pool)
            k = int(te_mask.sum())
            null = np.array([rng.choice(pool, size=k, replace=False).mean() for _ in range(DRAWS)])
            real = table[key]["test_bps"] / 1e4
            pools[key] = dict(pool=len(pool), pool_mean_bps=round(float(pool.mean() * 1e4), 1), null_p90_bps=round(float(np.quantile(null, .9) * 1e4), 1),
                              share_ge_real=round(float(np.mean(null >= real)), 4))
        res = table[chosen]
        passed = bool(res["test_bps"] > 0 and res["test_bps"] > table["FIXED_72"]["test_bps"] and pools[chosen]["share_ge_real"] <= .10)
        for v in table.values():
            v.pop("_net")
        report[name] = dict(policies=table, chosen=chosen, context_null=pools, passed=passed)
        print(name, "seçilen", chosen, "GEÇTİ" if passed else "kaldı", flush=True)
        for k, v in table.items():
            print(f"  {k:12s} train {v['train_bps']:7.1f} (n {v['train_n']})  test {v['test_bps']:7.1f} (n {v['test_n']}, win {v['test_win']})", flush=True)
        print("  null", json.dumps(pools), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "long_hold.json").write_text(json.dumps(dict(schema_version="long_hold_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                                                        hypotheses_commit="d13dad93", report=report), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
