"""CROWD_MA200 with a time-decay stop vs fixed stop vs no stop (5m path, BTC/ETH/SOL, equal weight, risk-matched).

Plan: analysis/strategy_factory/ideas/liq_volclock_20261015/PLAN_C_timestop.md (commit 581615ae), written before results.
Usage: python tools/crowd_timestop.py OUT_DIR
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
import crowd_variants as cv  # noqa: E402
import crowd_multicoin as cm  # noqa: E402
import crowd_volclock as vc  # noqa: E402
import combo_context_study as cc  # noqa: E402

COST = cv.COST
CONFIGS = dict(BASE=None, FIXED=(2.0, 2.0), TD_SOFT=(2.0, 1.0), TD_HARD=(2.0, 0.0))
BARS = 288


def load(s, f):
    d = vc.coin_5m(s, f)
    p = pd.read_parquet(vc.SNAP / f"historical/{s}USDT_5m.parquet", columns=["timestamp", "open", "high", "low"])
    p.index = cc._utc(p["timestamp"]) + vc.FIVE
    p = p[~p.index.duplicated(keep="last")].sort_index().reindex(d.index)
    for c in ("open", "high", "low"):
        d[c] = p[c].astype(float)
    daily = d["close"][(d.index.hour == 0) & (d.index.minute == 0)]
    sig = daily.pct_change().rolling(30, min_periods=20).std()
    d["sigma"] = sig.reindex(d.index).ffill()
    return d


def run(d, cfg):
    close, op, hi, lo = (d[c].to_numpy() for c in ("close", "open", "high", "low"))
    fund, w_all, sigma = d["fund"].to_numpy(), d["w"].to_numpy(), d["sigma"].to_numpy()
    n = len(d)
    ret = np.zeros(n)
    dec = np.flatnonzero((d.index.hour == 0) & (d.index.minute == 0))
    prev_end_pos = 0.0
    stats = dict(trades=0, stopped=0, missed=[])
    for j, i in enumerate(dec):
        end = dec[j + 1] if j + 1 < len(dec) else n - 1
        h = w_all[i] / 3
        ret[i] -= abs(h - prev_end_pos) * COST  # rebalance at the decision close
        if h == 0:
            prev_end_pos = 0.0
            continue
        stats["trades"] += 1
        p0, side = close[i], np.sign(h)
        stopped_at = None
        if cfg is not None and np.isfinite(sigma[i]):
            k = np.arange(1, end - i + 1)
            t = np.minimum(k * 5 / 60 / 24, 1.0)
            dist = (cfg[0] + (cfg[1] - cfg[0]) * t) * sigma[i] * p0
            lvl = p0 - side * dist
            seg_lo, seg_hi = lo[i + 1:end + 1], hi[i + 1:end + 1]
            hit = np.flatnonzero(seg_lo <= lvl) if side > 0 else np.flatnonzero(seg_hi >= lvl)
            if len(hit):
                stopped_at = i + 1 + int(hit[0])
                fill_lvl = lvl[hit[0]]
        last = stopped_at if stopped_at is not None else end
        for b in range(i + 1, last + 1):
            if b == stopped_at:
                o = op[b]
                fill = min(o, fill_lvl) if side > 0 else max(o, fill_lvl)
                ret[b] += h * (fill / close[b - 1] - 1) - abs(h) * COST
            else:
                ret[b] += h * (close[b] / close[b - 1] - 1) - h * fund[b]
        if stopped_at is not None:
            stats["stopped"] += 1
            stats["missed"].append(float(h * (close[end] / fill - 1)))
            prev_end_pos = 0.0
        else:
            prev_end_pos = h
    r = pd.Series(ret, index=d.index)
    return r.groupby(r.index.floor("D")).sum(), stats


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    data = {s: load(s, frames[s]) for s in cc.SYMBOLS}
    res = dict(schema_version="crowd_timestop_v1", plan_commit="581615ae", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", configs={})
    base_vol = None
    for name, cfg in CONFIGS.items():
        nets, st = [], dict(trades=0, stopped=0, missed=[])
        for s, d in data.items():
            r, x = run(d, cfg)
            nets.append(r)
            st["trades"] += x["trades"]
            st["stopped"] += x["stopped"]
            st["missed"] += x["missed"]
        port = pd.DataFrame(dict(net=pd.concat(nets, axis=1).fillna(0).sum(axis=1)))
        port["gross"] = 0.0
        sel = port[(port.index >= cv.SEL[0]) & (port.index < cv.SEL[1])]["net"]
        if base_vol is None:
            base_vol = sel.std()
        scale = float(base_vol / sel.std())
        pm = port.copy()
        pm["net"] = port["net"] * scale
        r = {p: cm.metrics(pm, *w) for p, w in (("selection", cv.SEL), ("test", cv.TEST), ("last3m", cv.L3))}
        res["configs"][name] = dict(scale=round(scale, 3), stop_rate=round(st["stopped"] / max(st["trades"], 1), 3),
                                    missed_after_stop_mean_bps=round(float(np.mean(st["missed"])) * 1e4 * 3, 1) if st["missed"] else None,
                                    risk_matched=r)
        print(f"{name:8s} scale {scale:4.2f} stop rate {res['configs'][name]['stop_rate']} missed/stop {res['configs'][name]['missed_after_stop_mean_bps']} bps | "
              f"SEL cagr {r['selection']['cagr_pct']} sh {r['selection']['sharpe']} dd {r['selection']['max_dd_pct']} cal {r['selection']['calmar']} | "
              f"TEST {r['test']['total_pct']}% sh {r['test']['sharpe']} dd {r['test']['max_dd_pct']} -b5 {r['test']['without_best5_pct']} | L3 {r['last3m']['total_pct']}", flush=True)
    b = res["configs"]["BASE"]["risk_matched"]
    for name in ("FIXED", "TD_SOFT", "TD_HARD"):
        r = res["configs"][name]["risk_matched"]
        res["configs"][name]["works_vs_base"] = bool((r["selection"]["calmar"] or -9) > (b["selection"]["calmar"] or 9)
                                                    and r["selection"]["sharpe"] > b["selection"]["sharpe"] and r["test"]["sharpe"] >= b["test"]["sharpe"] - 0.1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_timestop.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("works", {k: v.get("works_vs_base") for k, v in res["configs"].items()})


if __name__ == "__main__":
    main()
