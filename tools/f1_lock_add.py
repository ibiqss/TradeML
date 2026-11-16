"""CROWD-F1 profit lock and add-while-in-profit (plan analysis/reports/f1_lock_add_20261116/PLAN_f1_lock_add.md, commit 1a65785c).

Variant = CROWD-F1 daily book (research_core.crowd(0.75)) + an hourly delta book per coin: (variant size - F1 size) x hourly return, funding on
the held size, and the extra trades as taker. Lock exits use exit_sim.exit_path with an activation threshold and an entry floor (hourly O/H/L).
Usage: python tools/f1_lock_add.py OUT_DIR [--no-ledger]
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import exit_sim as xs  # noqa: E402
import research_core as rc  # noqa: E402

FAMILY = "f1_lock_add_v1"
PLAN = "analysis/reports/f1_lock_add_20261116/PLAN_f1_lock_add.md"
COINS = ("BTC", "ETH", "SOL")
ADD = 0.5
P_MAX, Q_MAX = 0.10, 0.20
# (scope, activation sigma, trail sigma, add trigger sigma); None = not used
VARIANTS = {
    "LOCK_EP_1": ("episode", 1.0, 1.0, None),
    "LOCK_EP_2": ("episode", 2.0, 1.0, None),
    "LOCK_DAY_1": ("day", 1.0, 1.0, None),
    "ADD_EP_1": ("episode", None, None, 1.0),
    "ADD_EP_1_LOCK": ("episode", 1.0, 1.0, 1.0),
    "ADD_DAY_1": ("day", None, None, 1.0),
}


def episodes(p):
    """[(first day index, last day index, side)] of consecutive same-sign non-zero targets."""
    s = np.sign(np.nan_to_num(np.asarray(p, float)))
    out, i = [], 0
    while i < len(s):
        if s[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append((i, j, int(s[i])))
        i = j + 1
    return out


def apply_rule(rule, o, h, l, c, size, spans):
    """Variant sizes per bar and exits {bar: price} for one coin.
    size: base signed size held during each bar; spans: [(first bar, last bar, side, sigma, entry bar)] (episodes or days).
    Every decision uses bars up to the one it acts after (adds at a bar close act from the next bar; the lock level moves only after a close)."""
    scope, act, trail, add = rule
    v, exits, n_add, n_lock = size.copy(), {}, 0, 0
    for a, b, side, sd, e in spans:
        if not np.isfinite(sd) or sd <= 0 or not np.isfinite(c[e]) or not np.all(np.isfinite(c[a:b + 1])):
            continue
        c0 = c[e]
        if add is not None:
            hit = np.flatnonzero(side * (c[a:b + 1] / c0 - 1) >= add * sd)
            if len(hit) and a + hit[0] < b:
                k = a + hit[0]
                v[k + 1:b + 1] += ADD * size[k + 1:b + 1]
                n_add += 1
        if act is not None:
            k, px, why = xs.exit_path(o[a:b + 1], h[a:b + 1], l[a:b + 1], c[a:b + 1], c0, side, trail=trail * sd, activate=act * sd, floor=True)
            if why == "LOCK":
                exits[a + k] = px
                v[a + k + 1:b + 1] = 0.0
                n_lock += 1
    return v, exits, dict(adds=n_add, locks=n_lock)


def delta_book(c, fund, base, var, exits, bar_day, slip=xs.STOP_SLIP):
    """Daily (variant - base) pnl: price, funding, extra trades. Bars are indexed by their close; bar k earns c[k] / c[k-1] - 1."""
    fb = rc.COST_PROFILES[rc.DEFAULT_COSTS]["fallback"]
    prev = np.r_[np.nan, c[:-1]]
    ret = np.nan_to_num(c / prev - 1)
    pv = var * ret
    post = var.copy()
    for k, px in exits.items():
        pv[k] = var[k] * (px / prev[k] - 1) if np.isfinite(prev[k]) else 0.0
        post[k] = 0.0
    pnl = pv - base * ret - (var - base) * np.nan_to_num(fund)
    cost_v = np.abs(var - np.r_[0.0, post[:-1]]) * fb
    cost_b = np.abs(base - np.r_[0.0, base[:-1]]) * fb
    for k in exits:
        cost_v[k] += abs(var[k]) * (fb + slip)
    d = pnl - (cost_v - cost_b)
    return pd.Series(d).groupby(bar_day).sum()


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * len(p) / rank)
        q[i] = prev
    return q


def gains_by_period(base, var):
    out = {}
    for name, a, b in rc.PERIODS:
        m = (base.index >= a) & (base.index < b)
        out[name] = round(rc.sharpe(var[m]) - rc.sharpe(base[m]), 3)
    return out


def decide(paired_p, q, gains):
    ok = dict(paired=bool(paired_p <= P_MAX), bh=bool(q <= Q_MAX), periods=all(gains[k] >= 0 for k in ("half1", "half2", "test")))
    return ("PAPER-IZLEME" if all(ok.values()) else "RED"), ok


def load(lab):
    """Per coin: hourly o, h, l, c on lab.grid (indexed by bar close), funding accrual, daily F1 size W / 3 and sigma."""
    out = {}
    for s in COINS:
        k = pd.read_parquet(rc.ROOT / f"data/snapshots/refresh_20261014/historical/{s}USDT_1h.parquet", columns=["timestamp", "open", "high", "low", "close"])
        k.index = pd.to_datetime(k["timestamp"], utc=True) + pd.Timedelta(hours=1)
        k = k[~k.index.duplicated(keep="last")].sort_index().reindex(lab.grid)
        w = rc.crowd_targets(s, 0.75).reindex(lab.days).fillna(0.0) / 3
        cd = k["close"].reindex(lab.days)
        sig = cd.pct_change(fill_method=None).rolling(30, min_periods=20).std()
        out[s] = dict(o=k["open"].to_numpy(float), h=k["high"].to_numpy(float), l=k["low"].to_numpy(float), c=k["close"].to_numpy(float),
                      fund=lab.fr[s]["fund_hourly"].reindex(lab.grid).to_numpy(float), w=w, sig=sig)
    return out


def coin_frames(lab, d):
    """Bar -> decision day, base size per bar, and the day / episode spans in bar units."""
    grid, days = lab.grid, lab.days
    gpos = {t: i for i, t in enumerate(grid)}
    n = len(grid)
    bar_day = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]")
    base = np.zeros(n)
    i0s = []
    for t in days:
        i0 = gpos[t]
        i0s.append(i0)
        hi = min(i0 + 24, n - 1)
        bar_day.iloc[i0 + 1:hi + 1] = t
        base[i0 + 1:hi + 1] = float(d["w"].get(t, 0.0))
    w = d["w"].to_numpy()
    sig = d["sig"].to_numpy()
    day_spans = [(i0s[j] + 1, min(i0s[j] + 24, n - 1), int(np.sign(w[j])), sig[j], i0s[j]) for j in range(len(days)) if w[j] != 0]
    ep_spans = [(i0s[a] + 1, min(i0s[b] + 24, n - 1), side, sig[a], i0s[a]) for a, b, side in episodes(w)]
    return bar_day, base, dict(day=day_spans, episode=ep_spans)


def describe(lab, data, spans_by_coin):
    """Episodes of F1: best favourable close from entry vs where they ended."""
    rows = []
    for s in COINS:
        d = data[s]
        for a, b, side, sd, e in spans_by_coin[s]["episode"]:
            c = d["c"]
            if not np.isfinite(c[e]) or not np.all(np.isfinite(c[a:b + 1])):
                continue
            path = side * (c[a:b + 1] / c[e] - 1)
            t = lab.grid[e]
            if not (rc.SEL0 <= t < rc.END):
                continue
            rows.append(dict(coin=s, start=t, days=round((b - a + 1) / 24, 1), mfe=float(path.max()), final=float(path[-1]), sigma=float(sd)))
    E = pd.DataFrame(rows)
    out = dict(episodes=len(E))
    for lbl, mask in (("reached_1sigma", E["mfe"] >= E["sigma"]), ("reached_3pct", E["mfe"] >= 0.03)):
        R = E[mask]
        out[lbl] = dict(n=int(len(R)), share_of_episodes=round(len(R) / len(E), 3), ended_lower_than_peak_by_half=round(float(((R["mfe"] - R["final"]) >= R["mfe"] / 2).mean()), 3),
                        ended_negative=round(float((R["final"] < 0).mean()), 3), mean_peak_pct=round(float(R["mfe"].mean() * 100), 2),
                        mean_final_pct=round(float(R["final"].mean() * 100), 2), mean_giveback_pct=round(float((R["mfe"] - R["final"]).mean() * 100), 2))
    # share of the summed episode result (unit size) from episodes that went on above their 1-sigma level
    went_on = E[(E["mfe"] >= E["sigma"]) & (E["final"] >= E["sigma"])]
    out["sum_final_all_pct"] = round(float(E["final"].sum() * 100), 1)
    out["sum_final_from_episodes_ending_above_1sigma_pct"] = round(float(went_on["final"].sum() * 100), 1)
    out["never_reached_1sigma"] = dict(n=int((E["mfe"] < E["sigma"]).sum()), mean_final_pct=round(float(E.loc[E["mfe"] < E["sigma"], "final"].mean() * 100), 2))
    out["median_sigma_pct"] = {s: round(float(E.loc[E["coin"] == s, "sigma"].median() * 100), 2) for s in COINS}
    return out


def run(out_dir, ledger=True):
    from research_eval import _git, append_ledger, LEDGER, overlay_paired_gain

    out_dir.mkdir(parents=True, exist_ok=True)
    rc.use_costs()
    lab = rc.lab()
    F1 = rc.crowd(0.75)
    data = load(lab)
    frames = {s: coin_frames(lab, data[s]) for s in COINS}
    spans = {s: frames[s][2] for s in COINS}
    res = dict(schema_version="f1_lock_add_v1", plan=PLAN, describe=describe(lab, data, spans), variants={})
    series = {"F1": F1}
    for name, rule in VARIANTS.items():
        delta = pd.Series(0.0, index=F1.index)
        counts = dict(adds=0, locks=0)
        for s in COINS:
            d = data[s]
            bar_day, base, sp = frames[s]
            var, exits, cnt = apply_rule(rule, d["o"], d["h"], d["l"], d["c"], base, sp[rule[0]])
            dd = delta_book(d["c"], d["fund"], base, var, exits, bar_day)
            delta = delta.add(dd.reindex(F1.index).fillna(0.0), fill_value=0.0)
            for k in counts:
                counts[k] += cnt[k]
        x = F1 + delta
        series[name] = x
        paired = overlay_paired_gain(F1, x)
        res["variants"][name] = dict(rule=dict(zip(("scope", "activate_sigma", "trail_sigma", "add_sigma"), rule)), counts=counts, periods=rc.periods(x),
                                     sharpe_gain=gains_by_period(F1, x), paired=paired)
    names = list(VARIANTS)
    q = bh([res["variants"][n]["paired"]["sharpe"]["p_gain_le_0"] for n in names])
    commit, dirty = _git()
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    X = rc.sleeves()
    mask, tmask = X.index < rc.SEL1, (X.index >= rc.SEL1) & (X.index < rc.END)
    trio = rc.combine(X, tuple(X.columns), mask)
    res["F1"] = dict(periods=rc.periods(F1), trio=(round(rc.sharpe(trio[mask]), 2), round(rc.sharpe(trio[tmask]), 2)))
    for n, qq in zip(names, q):
        r = res["variants"][n]
        r["q"] = round(float(qq), 4)
        r["status"], r["gates"] = decide(r["paired"]["sharpe"]["p_gain_le_0"], qq, r["sharpe_gain"])
        Y = X.assign(CROWD_F1=series[n].reindex(X.index).fillna(0.0))
        t2 = rc.combine(Y, tuple(Y.columns), mask, scale_to=trio)
        r["trio_with_variant"] = (round(rc.sharpe(t2[mask]), 2), round(rc.sharpe(t2[tmask]), 2))
        if ledger:
            append_ledger(LEDGER, dict(at=at, name=n, family=FAMILY, source="crowd_positioning", plan=PLAN,
                                       code_sha=hashlib.sha256((inspect.getsource(apply_rule) + repr(VARIANTS[n])).encode()).hexdigest()[:16],
                                       commit=commit, tool_dirty=dirty, hold=1, posthoc=False, trades=r["counts"]["adds"] + r["counts"]["locks"],
                                       sharpe=r["periods"]["selection"]["sharpe"], p=r["paired"]["sharpe"]["p_gain_le_0"], q=r["q"], dsr=None,
                                       status=r["status"], flags=["OVERLAY_OF_F1"]))
    pd.DataFrame(series).to_parquet(out_dir / "f1_lock_add_series.parquet")
    (out_dir / "f1_lock_add.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = run(Path(a.out), ledger=not a.no_ledger)
    print(json.dumps(res["describe"], indent=1))
    f = res["F1"]["periods"]
    print("F1", {k: (v["sharpe"], v["total_pct"], v["max_dd_pct"]) for k, v in f.items()}, "trio", res["F1"]["trio"])
    for n, r in res["variants"].items():
        p = r["periods"]
        print(n, r["status"], r["counts"], {k: (v["sharpe"], v["total_pct"], v["max_dd_pct"]) for k, v in p.items()}, "gain", r["sharpe_gain"],
              "p", round(r["paired"]["sharpe"]["p_gain_le_0"], 3), "q", r["q"], "net pts", round(r["paired"]["net_pct_points"]["gain"], 1), "trio", r["trio_with_variant"])


if __name__ == "__main__":
    main()
