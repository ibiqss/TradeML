"""CROWD-F1 partial take-profit ladder (plan analysis/reports/f1_partial_tp_20261117/PLAN_f1_partial_tp.md).

Variant = CROWD-F1 daily book (research_core.crowd(0.75)) + an hourly delta book per coin: resting reduce-only limit targets close part of the
position at +k sigma (or +k %) from the reference price; the rest follows F1. Episode scope keeps the closed part out until the episode ends,
day scope restores full size at the next 00:00 decision. Loaders and spans come from tools/f1_lock_add.py.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_lock_add as fl  # noqa: E402
import research_core as rc  # noqa: E402

FAMILY = "f1_partial_tp_v1"
PLAN = "analysis/reports/f1_partial_tp_20261117/PLAN_f1_partial_tp.md"
COINS = fl.COINS
# name -> (scope, unit "sigma" | "pct", [(distance, fraction of the base closed)])
VARIANTS = {
    "TP_EP_3": ("episode", "sigma", [(1.0, 1 / 3), (2.0, 1 / 3)]),
    "TP_EP_H1": ("episode", "sigma", [(1.0, 0.5)]),
    "TP_EP_H2": ("episode", "sigma", [(2.0, 0.5)]),
    "TP_EP_3_PCT": ("episode", "pct", [(0.02, 1 / 3), (0.04, 1 / 3)]),
    "TP_DAY_3": ("day", "sigma", [(1.0, 1 / 3), (2.0, 1 / 3)]),
    "TP_DAY_H1": ("day", "sigma", [(1.0, 0.5)]),
}


def apply_tp(rule, o, h, l, c, size, spans):
    """Sizes per bar: entering the bar (pre) and after its fills (post); fills {bar: [(signed qty closed, price)]}.
    Levels use only the reference close c[e] and the sigma known at e; a fill uses only that bar's open / high / low."""
    _, unit, levels = rule
    pre, post, fills, n = size.copy(), size.copy(), {}, 0
    for a, b, side, sd, e in spans:
        if not np.isfinite(c[e]) or not np.all(np.isfinite(c[a:b + 1])) or (unit == "sigma" and (not np.isfinite(sd) or sd <= 0)):
            continue
        c0 = c[e]
        px_lvl = [c0 * (1 + side * (d * sd if unit == "sigma" else d)) for d, _ in levels]
        done = [False] * len(levels)
        cum = 0.0
        for k in range(a, b + 1):
            pre[k] = size[k] * (1 - cum)
            for j, (lv, (_, frac)) in enumerate(zip(px_lvl, levels)):
                if done[j] or not (h[k] >= lv if side > 0 else l[k] <= lv):
                    continue
                done[j] = True
                cum += frac
                n += 1
                fills.setdefault(k, []).append((size[k] * frac, max(o[k], lv) if side > 0 else min(o[k], lv)))
            post[k] = size[k] * (1 - cum)
    return pre, post, fills, n


def delta_book(c, fund, base, pre, post, fills, bar_day):
    """Daily (variant - base) pnl: price, funding, extra trades (targets maker, size restores at 00:00 taker)."""
    cp = rc.COST_PROFILES[rc.DEFAULT_COSTS]
    fb, mk = cp["fallback"], cp["maker"]
    prev = np.r_[np.nan, c[:-1]]
    ret = np.nan_to_num(c / prev - 1)
    pv = post * ret
    for k, fs in fills.items():
        for q, px in fs:
            pv[k] += q * (px / prev[k] - 1)
    pnl = pv - base * ret - (post - base) * np.nan_to_num(fund)
    cost_v = np.abs(pre - np.r_[0.0, post[:-1]]) * fb + np.abs(pre - post) * mk
    cost_b = np.abs(base - np.r_[0.0, base[:-1]]) * fb
    return pd.Series(pnl - (cost_v - cost_b)).groupby(bar_day).sum()


def run(out_dir, ledger=True):
    from research_eval import _git, append_ledger, LEDGER, overlay_paired_gain

    out_dir.mkdir(parents=True, exist_ok=True)
    rc.use_costs()
    lab = rc.lab()
    F1 = rc.crowd(0.75)
    data = fl.load(lab)
    frames = {s: fl.coin_frames(lab, data[s]) for s in COINS}
    res = dict(schema_version=FAMILY, plan=PLAN, variants={})
    series = {"F1": F1}
    for name, rule in VARIANTS.items():
        delta = pd.Series(0.0, index=F1.index)
        fills, per_coin = 0, {}
        for s in COINS:
            d = data[s]
            bar_day, base, sp = frames[s]
            pre, post, fl_, n = apply_tp(rule, d["o"], d["h"], d["l"], d["c"], base, sp[rule[0]])
            dd = delta_book(d["c"], d["fund"], base, pre, post, fl_, bar_day).reindex(F1.index).fillna(0.0)
            per_coin[s] = {p: round(float(dd[(dd.index >= a) & (dd.index < b)].sum() * 100), 2) for p, a, b in rc.PERIODS}
            delta = delta.add(dd, fill_value=0.0)
            fills += n
        x = F1 + delta
        series[name] = x
        res["variants"][name] = dict(rule=dict(scope=rule[0], unit=rule[1], levels=rule[2]), fills=fills, periods=rc.periods(x),
                                     sharpe_gain=fl.gains_by_period(F1, x), paired=overlay_paired_gain(F1, x), delta_points_by_coin=per_coin)
    names = list(VARIANTS)
    q = fl.bh([res["variants"][n]["paired"]["sharpe"]["p_gain_le_0"] for n in names])
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    X = rc.sleeves()
    mask, tmask = X.index < rc.SEL1, (X.index >= rc.SEL1) & (X.index < rc.END)
    trio = rc.combine(X, tuple(X.columns), mask)
    res["F1"] = dict(periods=rc.periods(F1), trio=(round(rc.sharpe(trio[mask]), 2), round(rc.sharpe(trio[tmask]), 2)))
    for n, qq in zip(names, q):
        r = res["variants"][n]
        r["q"] = round(float(qq), 4)
        r["status"], r["gates"] = fl.decide(r["paired"]["sharpe"]["p_gain_le_0"], qq, r["sharpe_gain"])
        Y = X.assign(CROWD_F1=series[n].reindex(X.index).fillna(0.0))
        t2 = rc.combine(Y, tuple(Y.columns), mask, scale_to=trio)
        r["trio_with_variant"] = (round(rc.sharpe(t2[mask]), 2), round(rc.sharpe(t2[tmask]), 2))
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=n, family=FAMILY, source="crowd_positioning", plan=PLAN,
                                       code_sha=hashlib.sha256((inspect.getsource(apply_tp) + repr(VARIANTS[n])).encode()).hexdigest()[:16],
                                       commit=commit, tool_dirty=dirty, hold=1, posthoc=False, trades=r["fills"],
                                       sharpe=r["periods"]["selection"]["sharpe"], p=r["paired"]["sharpe"]["p_gain_le_0"], q=r["q"], dsr=None,
                                       status=r["status"], flags=["OVERLAY_OF_F1"]))
    pd.DataFrame(series).to_parquet(out_dir / "f1_partial_tp_series.parquet")
    (out_dir / "f1_partial_tp.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "analysis/reports/f1_partial_tp_20261117/raw"))
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    res = run(Path(a.out), ledger=not a.no_ledger)
    for n, r in res["variants"].items():
        print(n, r["status"], r["fills"], r["sharpe_gain"], r["paired"]["sharpe"]["p_gain_le_0"], r["q"])


if __name__ == "__main__":
    main()
