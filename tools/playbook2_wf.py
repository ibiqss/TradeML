"""Playbook batch 2 (K9, K10, K11, K12, K14): parameter walk-forward + context timing null.

Rules fixed in analysis/strategy_factory/ideas/playbooks2_20261012/HYPOTHESES.md (commit 34297952) before this tool
was run. Protocol as tools/playbook_param_wf.py. Exploration only, not evidence.

Usage: python tools/playbook2_wf.py OUT_DIR
"""
from __future__ import annotations

import itertools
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
import playbook_study as ps  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

START = pd.Timestamp("2022-03-01", tz="UTC")
SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
COST, SEED, DRAWS = 0.002, 20261012, 2000
NORMAL = __import__("statistics").NormalDist()
GRIDS = {
    "K9": ((-.5, -1, -1.5), (0, .5, 1), (6, 12, 24), (24, 48, 72)),
    "K10": ((0, .5, 1), (0, .5, 1), (12, 24, 48), (12, 24, 48)),
    "K11": ((1, 1.5, 2), (4, 8, 16), (0, 1, 2), (4, 8, 12)),
    "K12": ((.25, .5, 1), (0, .25, .5), (12, 13, 14), (4, 7, 11)),
    "K14": ((1, 1.5, 2), (1, 2, 4), (0, 1, 2), (1, 2, 4)),
}


def quarter_imbalance(symbol, grid):
    d = pd.read_parquet(cc.SNAP / f"historical/{symbol}USDT_5m.parquet", columns=["timestamp", "volume", "taker_buy_volume", "taker_sell_volume"])
    t = cc._utc(d["timestamp"])
    d.index = t
    d = d[(d.index >= cc.START) & (d.index.minute % 15 == 0)]
    imb = ((d["taker_buy_volume"] - d["taker_sell_volume"]) / d["volume"]).astype(float)
    imb.index = imb.index + pd.Timedelta(minutes=5)  # known at the 5m bar close
    out = {}
    for m in (4, 8, 16):
        s = imb.rolling(m).sum()
        z = (s - s.rolling(2880, min_periods=960).mean()) / s.rolling(2880, min_periods=960).std()
        out[m] = cc.known(z, grid).to_numpy()
    return out


def extras(f, s):
    a = ps.arrays(f)
    lr = np.log(f["close"]).diff()
    day_vol = (lr.rolling(720, min_periods=360).std() * math.sqrt(24)).to_numpy()
    c = f["close"]
    day_open = c.groupby(f.index.normalize()).transform("first")  # close known at 00:00 UTC is the first known close of the day
    a["m_day"] = np.log(c / day_open).to_numpy() / day_vol
    a["hour"] = f.index.hour.to_numpy()
    for n in (12, 24, 48):
        a[f"phi{n}"] = f["high"].rolling(n).max().shift(1).to_numpy()
        a[f"plo{n}"] = f["low"].rolling(n).min().shift(1).to_numpy()
    a["qz"] = quarter_imbalance(s, f.index)
    return a


def context_filter(mode, d, tsmom):
    st = np.sign(np.nan_to_num(tsmom))
    return np.ones_like(d, dtype=bool) if mode == 0 else (d == st) & (st != 0) if mode == 1 else (d == -st) & (st != 0)


def spec(code, p, a):
    """Returns (side array, setup, W, same_bar, trig(i, j), conf, H, ctx mask for the null)."""
    c, t, n = a["close"], a["taker_buy_4h"], len(a["close"])
    p1, p2, p3, H = p
    with np.errstate(invalid="ignore"):
        if code == "K9":
            ctx = a["tsmom"] >= .5
            setup = ctx & (a["funding_z"] <= 0) & (a["ret_72h_z"] <= p1) & (a["oi_72h_z"] >= p2)
            return np.ones(n), setup, p3, False, (lambda i, j: c[j] > a["p4h"][j]), (t > .5) & (a["cb_premium_z"] >= 0), H, ctx
        if code == "K10":
            d = np.sign(a["ret_24h"])
            ctx = (d == np.sign(a["ret_4h"])) & (d != 0)
            setup = ctx & (d * a["funding_z"] >= p1) & (d * a["oi_24h_z"] >= p2)
            hi, lo = a[f"phi{p3}"], a[f"plo{p3}"]
            return d, setup, 0, True, (lambda i, j: (d[j] > 0 and c[j] > hi[j]) or (d[j] < 0 and c[j] < lo[j])), np.ones(n, bool), H, ctx
        if code == "K11":
            z = a["qz"][p2]
            d = np.sign(np.nan_to_num(z))
            ctx = context_filter(p3, d, a["tsmom"]) & (d != 0)
            return d, ctx & (np.abs(z) >= p1), 0, True, (lambda i, j: True), np.ones(n, bool), H, ctx
        if code == "K12":
            d = np.sign(np.nan_to_num(a["m_day"]))
            ctx = (a["hour"] == p3) & (d * a["tsmom"] >= p2) & (d != 0)
            return d, ctx & (np.abs(a["m_day"]) >= p1), 0, True, (lambda i, j: True), np.ones(n, bool), H, ctx
        if code == "K14":
            d = -np.sign(np.nan_to_num(a["funding_z"]))
            ctx = ((a["hour"] + p2) % 8 == 0) & context_filter(p3, d, a["tsmom"]) & (d != 0)
            return d, ctx & (np.abs(a["funding_z"]) >= p1), 0, True, (lambda i, j: True), np.ones(n, bool), p2 + H, ctx
    raise KeyError(code)


def trade(a, e, side, H):
    o, h, l, c, fund = a["open"], a["high"], a["low"], a["close"], a["fund_hourly"]
    stop = a["low24"][e] if side > 0 else a["high24"][e]
    entry = c[e]
    if not (np.isfinite(stop) and np.isfinite(entry)):
        return None
    k = e + H
    exit_price = c[k]
    for kk in range(e + 1, e + H + 1):
        if side > 0 and l[kk] <= stop:
            k, exit_price = kk, min(o[kk], stop)
            break
        if side < 0 and h[kk] >= stop:
            k, exit_price = kk, max(o[kk], stop)
            break
    paid = float(np.nansum(fund[e + 1:k + 1]))
    return side * (exit_price / entry - 1) - COST - side * paid, k


def simulate(a, index, sp):
    side, setup, W, same_bar, trig, conf, H, _ = sp
    setup, n = np.nan_to_num(setup).astype(bool), len(a["close"])
    first, free, trades = int(np.searchsorted(index, START)), 0, []
    for i in np.flatnonzero(setup):
        if i < first or i < free:
            continue
        window = range(i, i + 1) if same_bar else range(i + 1, min(i + W + 1, n))
        j = next((j for j in window if j >= free and conf[j] and bool(trig(i, j))), None)
        if j is None or j + H >= n or side[j] == 0:
            continue
        r = trade(a, j, float(side[j]), H)
        if r is None:
            continue
        trades.append(dict(t=index[j], net=float(r[0])))
        free = r[1] + 1
    return trades


def stats(trades):
    if not trades:
        return dict(trades=0, net_bps=None, t=None)
    net = np.array([x["net"] for x in trades])
    t = ps.clustered_t(net, pd.DatetimeIndex([x["t"] for x in trades]).floor("D"))
    return dict(trades=len(net), net_bps=round(float(net.mean() * 1e4), 1), t=None if t is None else round(t, 2), win_rate=round(float((net > 0).mean()), 3))


def staged_from_trades(code, params, trades):
    """Every grid point is a registered trial (no trade-count filter): raw training trade nets, overlapping holding
    windows (entry + playbook hold) across coins form one cluster."""
    from research.validation.staged_gates import robust_event_candidate
    return robust_event_candidate(f"{code}|{params}", [x["net"] * 1e4 for x in trades], [x["t"] for x in trades],
                                  [x["t"] + pd.Timedelta(hours=int(x["hold"])) for x in trades], params=dict(code=code, params=list(params)))


def staged_candidate(code, params, train):
    """Fallback from summaries: SE derived from the rounded day-clustered t (APPROXIMATE)."""
    m, t = train.get("net_bps"), train.get("t")
    return dict(id=f"{code}|{params}", params=dict(code=code, params=list(params)), mean_net_bps=m, se_bps=abs(m / t) if m is not None and t else None,
                n_obs=train.get("trades", 0), se_method="derived_day_cluster_t")


def run(grids, spec_fn, extras_fn, out, name, commit):
    """Walk-forward selection, test and context timing null for one family of playbooks."""
    sys.stdout.reconfigure(encoding="utf-8")
    frames, _ = cc.build()
    data = {s: (extras_fn(frames[s], s), frames[s].index) for s in cc.SYMBOLS}
    print("features ready", flush=True)
    rng = np.random.default_rng(SEED)
    report = {}
    staged_trials = []
    for code, grid in grids.items():
        points = {}
        for idx in itertools.product(range(3), repeat=4):
            params = tuple(grid[k][idx[k]] for k in range(4))
            trades = []
            for s, (a, index) in data.items():
                sp = spec_fn(code, params, a)
                trades += [dict(x, symbol=s, hold=sp[6]) for x in simulate(a, index, sp)]
            points[idx] = dict(params=params, train=stats([x for x in trades if x["t"] < SPLIT]), test=stats([x for x in trades if x["t"] >= SPLIT]))
            staged_trials.append(staged_from_trades(code, params, [x for x in trades if x["t"] < SPLIT]))
        def plateau(idx):
            vals = [points[idx]["train"]["net_bps"]]
            for k in range(4):
                for step in (-1, 1):
                    nb = list(idx)
                    nb[k] += step
                    if 0 <= nb[k] <= 2 and points[tuple(nb)]["train"]["trades"] >= 10:
                        vals.append(points[tuple(nb)]["train"]["net_bps"])
            return float(np.median(vals))
        eligible = [i for i, p in points.items() if p["train"]["trades"] >= 30 and (p["train"]["net_bps"] or 0) > 0]
        test_values = [p["test"]["net_bps"] for p in points.values() if p["test"]["net_bps"] is not None]
        entry = dict(eligible_points=len(eligible), grid_test_median_bps=round(float(np.median(test_values)), 1) if test_values else None,
                     grid_test_positive_share=round(float(np.mean(np.array(test_values) > 0)), 3) if test_values else None)
        if eligible:
            chosen = max(eligible, key=plateau)
            cp = points[chosen]
            entry.update(chosen_params=cp["params"], plateau_bps=round(plateau(chosen), 1), train=cp["train"], test=cp["test"])
            # context timing null on the test period with the chosen parameters
            pool = []
            for s, (a, index) in data.items():
                side, _, _, _, _, _, H, ctx = spec_fn(code, cp["params"], a)
                for e in np.flatnonzero(np.nan_to_num(ctx).astype(bool) & (index >= SPLIT)):
                    if e + H < len(index) and side[e] != 0:
                        r = trade(a, e, float(side[e]), H)
                        if r is not None:
                            pool.append(r[0])
            k = cp["test"]["trades"]
            if k and len(pool) > k:
                pool = np.array(pool)
                null = np.array([rng.choice(pool, size=k, replace=False).mean() for _ in range(DRAWS)])
                entry["timing_null"] = dict(pool=len(pool), pool_mean_bps=round(float(pool.mean() * 1e4), 1),
                                            null_median_bps=round(float(np.median(null) * 1e4), 1),
                                            share_ge_real=round(float(np.mean(null >= cp["test"]["net_bps"] / 1e4)), 4))
        report[code] = entry
        print(code, json.dumps(entry, default=str), flush=True)
    tested = {k: float(1 - NORMAL.cdf(v["test"]["t"])) for k, v in report.items() if v.get("test", {}).get("t") is not None}
    q = adjusted_pvalues(tested, method="BH") if tested else {}
    for k, v in report.items():
        v["q_bh_one_sided"] = round(float(q[k]), 4) if k in q else None
        te, tn = v.get("test", {}), v.get("timing_null", {})
        v["passed"] = bool(te.get("trades", 0) >= 20 and (te.get("net_bps") or 0) > 0 and v["q_bh_one_sided"] is not None and v["q_bh_one_sided"] <= .10
                           and te["net_bps"] > (v["grid_test_median_bps"] or 0) and tn.get("share_ge_real", 1) <= .10)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(dict(schema_version=f"{name}_wf_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                                                         hypotheses_commit=commit, playbooks=report), indent=1, default=str), encoding="utf-8")
    from research.validation.staged_gates import staged_hook
    staged_hook(out, name, staged_trials, campaign=f"playbook2_wf:{name}", family=name, window=(START, SPLIT), cost_bps=20.0)
    for k, v in report.items():
        print(k, v.get("chosen_params"), "train", v.get("train"), "test", v.get("test"), "q", v["q_bh_one_sided"], "median", v["grid_test_median_bps"],
              "null", v.get("timing_null"), "PASS" if v["passed"] else "fail", flush=True)

    return report


def main():
    run(GRIDS, spec, extras, Path(sys.argv[1]), "playbooks2", "34297952")

if __name__ == "__main__":
    main()
