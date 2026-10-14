"""Playbook parameter walk-forward: choose on 2022-03..2024-07 by plateau score, test untouched on 2024-07..2026-10.

Rules fixed in analysis/strategy_factory/ideas/playbook_params_20261012/HYPOTHESES.md (commit 7335115a) before this
tool was run. Execution, stops and costs are tools/playbook_study.py. Exploration only, not evidence.

Usage: python tools/playbook_param_wf.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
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

SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
NORMAL = __import__("statistics").NormalDist()
GRIDS = {
    "K1": ((-.5, -1, -1.5), (0, -.5, -1), (6, 12, 24), (24, 48, 72)),
    "K2": ((.5, 1, 1.5), (0, .5, 1), (6, 12, 24), (24, 48, 72)),
    "K3": ((-1.5, -2, -2.5), (-1, -1.5, -2), (1.0, 1.25, 1.5), (24, 48, 72)),
    "K4": ((0, .5, 1), (.5, 1, 1.5), (10, 20, 40), (24, 48, 72)),
    "K5": ((0, .25, .5), (10, 20, 40), (4, 8, 16), (24, 48, 72)),
    "K6": ((0, -.25, -.5), (10, 20, 40), (4, 8, 16), (24, 48, 72)),
    "K7": ((1, 1.5, 2), (-.005, -.01, -.02), (4, 8, 16), (12, 24, 48)),
    "K8": ((-.5, -1, -1.5), (-.5, -1, -1.5), (12, 24, 48), (24, 48, 72)),
}


def extend(a, f):
    for d in (10, 20, 40):
        a[f"hi{d}p"] = f["high"].rolling(d * 24).max().shift(1).to_numpy()
        a[f"lo{d}p"] = f["low"].rolling(d * 24).min().shift(1).to_numpy()
    return a


def build(code, p, a, symbol):
    c, t = a["close"], a["taker_buy_4h"]
    p1, p2, p3, H = p
    with np.errstate(invalid="ignore"):
        if code == "K1":
            return dict(side=1, H=H, W=p3, same_bar=False, setup=(a["tsmom"] >= .5) & (a["ret_24h_z"] <= p1) & (a["oi_24h_z"] <= p2) & (a["funding_z"] <= 0),
                        trig=lambda i, j: c[j] > a["p4h"][j], conf=t > .5, stop=lambda i, j: a["low24"][j])
        if code == "K2":
            return dict(side=-1, H=H, W=p3, same_bar=False, setup=(a["tsmom"] <= -.5) & (a["ret_72h_z"] >= p1) & (a["oi_72h_z"] >= p2) & (a["funding_z"] >= 0),
                        trig=lambda i, j: c[j] < a["p4l"][j], conf=(t < .5) & (a["cb_premium_z"] <= 0), stop=lambda i, j: a["high24"][j])
        if code == "K3":
            return dict(side=1, H=H, W=12, same_bar=False,
                        setup=(a["tsmom"] <= 0) & (a["rv7_rv90"] >= p3) & (a["ret_24h_z"] <= p1) & (a["oi_24h_z"] <= p2) & (a["funding_z"] <= 0),
                        trig=lambda i, j: c[j] > a["p4h"][j], conf=t > a["taker_buy_4h_med30"], stop=lambda i, j: a["low24"][j])
        if code == "K4":
            hi = a[f"hi{p3}p"]
            return dict(side=1, H=H, W=0, same_bar=True, setup=(a["tsmom"] >= .5),
                        trig=lambda i, j: c[j] > hi[j], conf=(a["cb_premium_z"] >= p1) & (a["funding_z"] <= p2) & (a["oi_24h"] > 0),
                        stop=lambda i, j: a["low24"][j])
        if code == "K5":
            hi = a[f"hi{p2}p"]
            return dict(side=-1, H=H, W=p3, same_bar=False, setup=(a["tsmom"] <= p1) & (c > hi),
                        trig=lambda i, j: c[j] < hi[i], conf=((a["funding_z"] >= .5) | (a["premium_z"] >= 1)) & (t < .5),
                        stop=lambda i, j: np.nanmax(a["high"][i:j + 1]))
        if code == "K6":
            lo = a[f"lo{p2}p"]
            return dict(side=1, H=H, W=p3, same_bar=False, setup=(a["tsmom"] >= p1) & (c < lo),
                        trig=lambda i, j: c[j] > lo[i], conf=((a["funding_z"] <= -.5) | (a["premium_z"] <= -1)) & (t > .5),
                        stop=lambda i, j: np.nanmin(a["low"][i:j + 1]))
        if code == "K7":
            if symbol == "BTC":
                return None
            return dict(side=1, H=H, W=p3, same_bar=False,
                        setup=(a["btc_tsmom"] >= .5) & (a["btc_ret_24h_z"] >= p1) & (a["ret_24h"] - a["btc_ret_24h"] <= p2),
                        trig=lambda i, j: c[j] > a["p4h"][j], conf=(t > .5) & (a["oi_4h"] > 0), stop=lambda i, j: a["low24"][j])
        if code == "K8":
            return dict(side=1, H=H, W=p3, same_bar=False, setup=(a["tsmom"] >= 0) & (a["funding_z"] <= p1) & (a["global_ls_z"] <= p2),
                        trig=lambda i, j: c[j] > a["p24h"][j], conf=(a["oi_4h"] < 0) & (t > .55), stop=lambda i, j: a["low24"][j])
    raise KeyError(code)


def stats(trades):
    if not trades:
        return dict(trades=0, net_bps=None, t=None)
    net = np.array([x["net"] for x in trades])
    days = pd.DatetimeIndex([x["t"] for x in trades]).floor("D")
    t = ps.clustered_t(net, days)
    return dict(trades=len(net), net_bps=round(float(net.mean() * 1e4), 1), t=None if t is None else round(t, 2),
                win_rate=round(float((net > 0).mean()), 3))


def staged_from_trades(code, params, trades):
    """Every grid point is a registered trial (no trade-count filter): raw training trade nets, overlapping holding
    windows across coins form one cluster."""
    from research.validation.staged_gates import robust_event_candidate
    return robust_event_candidate(f"{code}|{params}", [x["net"] * 1e4 for x in trades], [x["t"] for x in trades],
                                  [x["t"] + pd.Timedelta(hours=x["hours"]) for x in trades], params=dict(code=code, params=list(params)))


def staged_candidate(code, params, train):
    """Fallback from summaries: SE derived from the rounded day-clustered t (APPROXIMATE)."""
    m, t = train.get("net_bps"), train.get("t")
    return dict(id=f"{code}|{params}", params=dict(code=code, params=list(params)), mean_net_bps=m, se_bps=abs(m / t) if m is not None and t else None,
                n_obs=train.get("trades", 0), se_method="derived_day_cluster_t")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    data = {}
    for s in cc.SYMBOLS:
        f = frames[s]
        f["btc_ret_24h_z"] = frames["BTC"]["ret_24h_z"]
        data[s] = (extend(ps.arrays(f), f), f.index)
    print("features ready", flush=True)
    report = {}
    staged_trials = []
    for code, grid in GRIDS.items():
        points = {}
        for idx in itertools.product(range(3), repeat=4):
            params = tuple(grid[k][idx[k]] for k in range(4))
            trades = []
            for s, (a, index) in data.items():
                pb = build(code, params, a, s)
                if pb is not None:
                    trades += [dict(x, symbol=s) for x in ps.simulate(a, index, pb)]
            train = [x for x in trades if x["t"] < SPLIT]
            test = [x for x in trades if x["t"] >= SPLIT]
            points[idx] = dict(params=params, train=stats(train), test=stats(test), test_trades=test)
            staged_trials.append(staged_from_trades(code, params, train))
        def plateau(idx):
            vals = [points[idx]["train"]["net_bps"]]
            for k in range(4):
                for step in (-1, 1):
                    n = list(idx)
                    n[k] += step
                    if 0 <= n[k] <= 2 and points[tuple(n)]["train"]["trades"] >= 10:
                        vals.append(points[tuple(n)]["train"]["net_bps"])
            return float(np.median(vals))
        eligible = [i for i, p in points.items() if p["train"]["trades"] >= 30 and (p["train"]["net_bps"] or 0) > 0]
        chosen = max(eligible, key=plateau) if eligible else None
        test_values = [p["test"]["net_bps"] for p in points.values() if p["test"]["net_bps"] is not None]
        entry = dict(eligible_points=len(eligible), grid_test_median_bps=round(float(np.median(test_values)), 1) if test_values else None,
                     grid_test_positive_share=round(float(np.mean(np.array(test_values) > 0)), 3) if test_values else None,
                     grid_train_positive_share=round(float(np.mean([(p["train"]["net_bps"] or 0) > 0 for p in points.values()])), 3))
        if chosen is not None:
            cp = points[chosen]
            entry.update(chosen_params=cp["params"], plateau_bps=round(plateau(chosen), 1), train=cp["train"], test=cp["test"],
                         test_rank_pct=round(float(np.mean(np.array(test_values) < (cp["test"]["net_bps"] if cp["test"]["net_bps"] is not None else -1e9))), 3),
                         test_by_symbol={s: int(sum(x["symbol"] == s for x in cp["test_trades"])) for s in cc.SYMBOLS})
        report[code] = entry
        print(code, json.dumps(entry), flush=True)
    tested = {k: float(1 - NORMAL.cdf(v["test"]["t"])) for k, v in report.items() if v.get("test", {}).get("t") is not None}
    q = adjusted_pvalues(tested, method="BH") if tested else {}
    for k, v in report.items():
        v["q_bh_one_sided"] = round(float(q[k]), 4) if k in q else None
        te = v.get("test", {})
        v["passed"] = bool(te.get("trades", 0) >= 20 and (te.get("net_bps") or 0) > 0 and v["q_bh_one_sided"] is not None
                           and v["q_bh_one_sided"] <= .10 and te["net_bps"] > (v["grid_test_median_bps"] or 0))
    out.mkdir(parents=True, exist_ok=True)
    (out / "playbook_params.json").write_text(json.dumps(dict(schema_version="playbook_param_wf_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                                                               hypotheses_commit="7335115a", split=str(SPLIT), playbooks=report), indent=1, default=str), encoding="utf-8")
    from research.validation.staged_gates import staged_hook
    staged_hook(out, "playbook_params", staged_trials, campaign="playbook_param_wf", family="playbooks_K", window=("2022-03-01", SPLIT), cost_bps=20.0)
    for k, v in report.items():
        print(k, v.get("chosen_params"), "train", v.get("train"), "test", v.get("test"), "q", v["q_bh_one_sided"], "grid test median", v["grid_test_median_bps"],
              "rank", v.get("test_rank_pct"), "PASS" if v["passed"] else "fail", flush=True)


if __name__ == "__main__":
    main()
