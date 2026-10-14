"""Crowd (global account long/short ratio) contrarian signal at 5-minute resolution.

Plan: analysis/strategy_factory/ideas/crowd_5m_20261014/PLAN.md (commit 18efc278). Exploration only.

Usage: python tools/crowd_5m.py OUT_DIR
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
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261011"
SYMBOLS = ("BTC", "ETH", "SOL")
SEL = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
TEST = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
GRID = dict(W=(288, 864), k=(2.0, 3.0), H=(12, 48, 144))
COSTS = dict(taker=0.002, maker=0.0004)
NORMAL = __import__("statistics").NormalDist()


def load(s):
    m = pd.read_parquet(SNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "count_long_short_ratio"])
    ratio = pd.Series(m["count_long_short_ratio"].astype(float).to_numpy(), index=pd.to_datetime(m["create_time"]).dt.tz_localize("UTC") + pd.Timedelta(minutes=5))
    p = pd.read_parquet(SNAP / f"historical/{s}USDT_5m.parquet", columns=["timestamp", "close"])
    close = pd.Series(p["close"].astype(float).to_numpy(), index=pd.to_datetime(p["timestamp"]).dt.tz_localize("UTC") + pd.Timedelta(minutes=5))
    close = close[close.index >= pd.Timestamp("2022-01-01", tz="UTC")]
    ratio = ratio[~ratio.index.duplicated(keep="last")].reindex(close.index, method="ffill", limit=2)
    return close, ratio


def events(close, ratio, W, k, H):
    z = ((ratio - ratio.rolling(W, min_periods=W // 2).mean()) / ratio.rolling(W, min_periods=W // 2).std()).to_numpy()
    c = close.to_numpy()
    idx = close.index
    side = np.where(z >= k, -1.0, np.where(z <= -k, 1.0, 0.0))
    out, nxt = [], 0
    for i in np.flatnonzero(side != 0):
        if i < nxt or i + H >= len(c):
            continue
        out.append((idx[i], side[i] * (c[i + H] / c[i] - 1)))
        nxt = i + H
    return pd.DataFrame(out, columns=["t", "gross"])


def stats(ev, window, cost):
    e = ev[(ev["t"] >= window[0]) & (ev["t"] < window[1])]
    if len(e) < 3:
        return dict(n=len(e))
    net = e["gross"].to_numpy() - cost
    days = e["t"].dt.floor("D").to_numpy()
    r = pd.Series(net - net.mean(), index=days).groupby(level=0).sum().to_numpy()
    var = (r ** 2).sum() / len(net) ** 2 * len(r) / (len(r) - 1)
    t = float(net.mean() / math.sqrt(var)) if var > 0 else 0.0
    return dict(n=len(e), gross_bps=round(float(e["gross"].mean() * 1e4), 2), net_bps=round(float(net.mean() * 1e4), 2), win=round(float((net > 0).mean()), 3),
                t=round(t, 2), p=float(2 * (1 - NORMAL.cdf(abs(t)))))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    data = {s: load(s) for s in SYMBOLS}
    rows, staged_raw = [], []
    for W, k, H in itertools.product(*GRID.values()):
        ev = pd.concat([events(*data[s], W, k, H).assign(symbol=s) for s in SYMBOLS]).sort_values("t")
        row = dict(W_bars=W, k=k, H_bars=H)
        for cname, cost in COSTS.items():
            row[cname] = dict(selection=stats(ev, SEL, cost), test=stats(ev, TEST, cost))
        row["by_coin_test_taker_net_bps"] = {s: stats(ev[ev.symbol == s], TEST, COSTS["taker"]).get("net_bps") for s in SYMBOLS}
        rows.append(row)
        staged_raw.append(staged_from_events(ev, W, k, H))
    q = adjusted_pvalues({str(i): r["taker"]["selection"]["p"] for i, r in enumerate(rows)}, method="BH")
    for i, r in enumerate(rows):
        sel, te = r["taker"]["selection"], r["taker"]["test"]
        r["q_bh_selection"] = round(float(q[str(i)]), 3)
        r["works"] = bool(sel["net_bps"] > 0 and sel["t"] >= 2 and te.get("net_bps", -1) > 0)
        print(f"W {r['W_bars']:4d} k {r['k']} H {r['H_bars']:3d} | gross sel {sel['gross_bps']:6.1f} test {te['gross_bps']:6.1f} bps | taker net sel {sel['net_bps']:7.1f} (t {sel['t']:5.2f}, n {sel['n']}) test {te['net_bps']:7.1f} (n {te['n']}) | maker net sel {r['maker']['selection']['net_bps']:6.1f} test {r['maker']['test']['net_bps']:6.1f} | {'ÇALIŞIYOR' if r['works'] else '-'}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_5m.json").write_text(json.dumps(dict(schema_version="crowd_5m_v1", plan_commit="18efc278", cells=rows), indent=1, default=str), encoding="utf-8")
    from research.validation.staged_gates import staged_hook
    staged_hook(out, "crowd_5m", staged_raw, campaign="crowd_5m", family="crowd_ratio_5m", window=SEL, cost_bps=COSTS["taker"] * 1e4)


def staged_from_events(ev, W, k, H):
    """Raw selection-window taker net per event; events whose holding windows overlap (any coin) form one cluster."""
    from research.validation.staged_gates import robust_event_candidate
    e = ev[(ev["t"] >= SEL[0]) & (ev["t"] < SEL[1])]
    return robust_event_candidate(f"W{W}_k{k}_H{H}", (e["gross"].to_numpy() - COSTS["taker"]) * 1e4, e["t"].to_numpy(),
                                  (e["t"] + pd.Timedelta(minutes=5 * H)).to_numpy(), params=dict(W=W, k=k, H=H))


def staged_candidates(rows):
    """Fallback from saved summaries: SE derived from the rounded day-clustered t (APPROXIMATE, never auto-promoted)."""
    out = []
    for r in rows:
        s = r["taker"]["selection"]
        net, t = s.get("net_bps"), s.get("t")
        out.append(dict(id=f"W{r['W_bars']}_k{r['k']}_H{r['H_bars']}", params=dict(W=r["W_bars"], k=r["k"], H=r["H_bars"]), mean_net_bps=net,
                        se_bps=abs(net / t) if net is not None and t else None, n_obs=s.get("n", 0), se_method="derived_day_cluster_t"))
    return out


if __name__ == "__main__":
    main()
