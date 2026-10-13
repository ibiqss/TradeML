"""K2/C4 context ablation: what do OI / CVD / funding / taker / Coinbase add over trend + price trigger?

Plan: analysis/strategy_factory/ideas/k2c4_ablation_20261013/PLAN.md (commit 7747f35a). Same features (review-fixed),
same execution (tools/k2c4_core.execute) for every variant. Exploration only, not evidence.

Usage: python tools/k2c4_ablation.py OUT_DIR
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
import k2c4_core as core  # noqa: E402
import k2c4_reeval as rev  # noqa: E402

START = pd.Timestamp("2022-03-01", tz="UTC")
SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
SEED, BOOT, DRAWS = 20261013, 1000, 500
K2_VARIANTS = {
    "T+TR": ("T",), "BASE": ("T", "P"), "BASE+OI": ("T", "P", "OI"), "BASE+FU": ("T", "P", "FU"), "BASE+TK": ("T", "P", "TK"),
    "BASE+CB": ("T", "P", "CB"), "FULL": ("T", "P", "OI", "FU", "TK", "CB"), "FULL-OI": ("T", "P", "FU", "TK", "CB"),
    "FULL-FU": ("T", "P", "OI", "TK", "CB"), "FULL-TK": ("T", "P", "OI", "FU", "CB"), "FULL-CB": ("T", "P", "OI", "FU", "TK"),
    "FULL_NO_TRIGGER": ("T", "P", "OI", "FU", "TK", "CB", "NO_TR"),
}
C4_VARIANTS = {"T+TR": ("T",), "BASE": ("T", "P"), "BASE+CVD": ("T", "P", "CVD"), "BASE+OI": ("T", "P", "OI"),
               "FULL": ("T", "P", "CVD", "OI"), "FULL_NO_TRIGGER": ("T", "P", "CVD", "OI", "NO_TR")}


def k2(a, comps):
    c, tsm = a["close"], np.nan_to_num(a["tsmom"])
    with np.errstate(invalid="ignore"):
        setup = tsm <= -.5
        if "P" in comps:
            setup &= a["ret_72h_z"] >= .5
        if "OI" in comps:
            setup &= a["oi_72h_z"] >= .5
        if "FU" in comps:
            setup &= a["funding_z"] >= 0
        conf = np.ones(len(c), bool)
        if "TK" in comps:
            conf &= a["taker_buy_4h"] < .5
        if "CB" in comps:
            conf &= a["cb_premium_z"] <= 0
        fire = (setup & conf) if "NO_TR" in comps else (core._recent(setup, core.WINDOW) & (c < a["p4l"]) & conf)
    return [(j, -1.0) for j in np.flatnonzero(fire)]


def c4(a, comps):
    c, tsm = a["close"], np.nan_to_num(a["tsmom"])
    out = []
    with np.errstate(invalid="ignore"):
        for d in (1.0, -1.0):
            setup = tsm * d >= .5
            if "P" in comps:
                setup &= a["r72_z"] * d <= -1.5
            if "CVD" in comps:
                setup &= a["pcvd72_z"] * d <= -.5
            if "OI" in comps:
                setup &= a["oi72_z"] >= 0
            trig = (c > a["p4h"]) if d > 0 else (c < a["p4l"])
            fire = setup if "NO_TR" in comps else (core._recent(setup, core.WINDOW) & trig)
            out += [(j, d) for j in np.flatnonzero(fire)]
    return out


def block_stats(tr):
    if not tr:
        return dict(trades=0)
    net = np.array([t["net"] for t in tr]) * 1e4
    times = pd.DatetimeIndex([t["entry_time"] for t in tr])
    blocks = (times.tz_convert(None).astype("int64") // (7 * 86400 * 10 ** 9)).to_numpy()
    r = pd.Series(net - net.mean(), index=blocks).groupby(level=0).sum().to_numpy()
    var = (r ** 2).sum() / len(net) ** 2 * len(r) / (len(r) - 1) if len(r) > 2 else 0.0
    rng = np.random.default_rng(SEED)
    ub = np.unique(blocks)
    groups = {b: net[blocks == b] for b in ub}
    boots = [np.concatenate([groups[b] for b in rng.choice(ub, size=len(ub))]).mean() for _ in range(BOOT)]
    return dict(trades=len(net), net_bps=round(float(net.mean()), 1), win=round(float((net > 0).mean()), 3),
                t_week=round(float(net.mean() / math.sqrt(var)), 2) if var > 0 else None,
                ci90=[round(float(np.quantile(boots, .05)), 1), round(float(np.quantile(boots, .95)), 1)])


def null_share(data, test, hold, playbook, rng):
    groups = {}
    for t in test:
        groups[(t["symbol"], t["side"])] = groups.get((t["symbol"], t["side"]), 0) + 1
    pools = {}
    for (s, side), k in groups.items():
        a = data[s]
        tsm = np.nan_to_num(a["tsmom"])
        ctx = (tsm <= -.5) if playbook == "K2" else (tsm * side >= .5)
        pools[(s, side)] = np.flatnonzero(ctx & (a["_index"] >= SPLIT) & (np.arange(len(tsm)) + hold[playbook] < len(tsm)))
    real = sum(t["net"] for t in test)
    totals = []
    for _ in range(DRAWS):
        items = []
        for (s, side), k in groups.items():
            pool = pools[(s, side)]
            for j in rng.choice(pool, size=min(k, len(pool)), replace=False):
                items.append((dict(playbook=playbook, symbol=s, j=int(j), time=data[s]["_index"][j], side=side), data[s]))
        tr, _ = core.execute(items, hold)
        totals.append(sum(t["net"] for t in tr if t["status"] != "PENDING"))
    return round(float(np.mean(np.array(totals) >= real)), 3)


def run_variant(data, playbook, comps, hold, rng):
    gen = k2 if playbook == "K2" else c4
    items = []
    for s, a in data.items():
        for j, side in gen(a, comps):
            items.append((dict(playbook=playbook, symbol=s, j=int(j), time=a["_index"][j], side=side), a))
    trades, skipped = core.execute(items, hold, start=START)
    done = [t for t in trades if t["status"] != "PENDING"]
    test = [t for t in done if t["entry_time"] >= SPLIT]
    out = dict(raw_decisions=len(items), skipped_coin_busy=skipped, full=block_stats(done),
               train=block_stats([t for t in done if t["entry_time"] < SPLIT]), test=block_stats(test),
               test_by_coin={s: block_stats([t for t in test if t["symbol"] == s]).get("net_bps") for s in cc.SYMBOLS},
               test_by_coin_n={s: sum(t["symbol"] == s for t in test) for s in cc.SYMBOLS})
    out["test_null_share"] = null_share(data, test, hold, playbook, rng) if test else None
    return out


def verdict(res, add_pairs, remove_pairs):
    out = {}
    for comp, (with_, without) in add_pairs.items():
        add = all(res[with_][p].get("net_bps", -1e9) > res[without][p].get("net_bps", -1e9) for p in ("full", "test"))
        rw, rwo = remove_pairs[comp]
        rem = all(res[rw][p].get("net_bps", -1e9) > res[rwo][p].get("net_bps", -1e9) for p in ("full", "test"))
        out[comp] = "bilgi ekliyor" if add and rem else "karışık" if add or rem else "eklemiyor"
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    data = rev.load()
    rng = np.random.default_rng(SEED)
    report = dict(schema_version="k2c4_ablation_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan_commit="7747f35a")
    for label, playbook, variants, hold in (("K2_72h", "K2", K2_VARIANTS, {"K2": 72, "C4": 72}), ("K2_168h", "K2", K2_VARIANTS, {"K2": 168, "C4": 72}),
                                            ("C4_72h", "C4", C4_VARIANTS, {"K2": 72, "C4": 72})):
        res = {}
        for name, comps in variants.items():
            res[name] = run_variant(data, playbook, comps, hold, rng)
            r = res[name]
            print(f"{label:8s} {name:16s} full {r['full'].get('trades'):>4} {r['full'].get('net_bps')!s:>7}  test {r['test'].get('trades')!s:>4} "
                  f"{r['test'].get('net_bps')!s:>7} t{r['test'].get('t_week')!s:>5} CI{r['test'].get('ci90')}  coins {r['test_by_coin']}  null {r['test_null_share']}", flush=True)
        if playbook == "K2":
            comps = ("OI", "FU", "TK", "CB")
            v = verdict(res, {c: (f"BASE+{c}", "BASE") for c in comps}, {c: ("FULL", f"FULL-{c}") for c in comps})
        else:
            v = verdict(res, {"CVD": ("BASE+CVD", "BASE"), "OI": ("BASE+OI", "BASE")}, {"CVD": ("FULL", "BASE+OI"), "OI": ("FULL", "BASE+CVD")})
        v["TRIGGER"] = "bilgi ekliyor" if all(res["FULL"][p].get("net_bps", -1e9) > res["FULL_NO_TRIGGER"][p].get("net_bps", -1e9) for p in ("full", "test")) else "eklemiyor/karışık"
        report[label] = dict(variants=res, verdict=v)
        print(label, "yorum:", v, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "k2c4_ablation.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
