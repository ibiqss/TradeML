"""Decision frequency x forecast horizon matrix (1h / 4h / 12h / 1D candles; fixed-hour lookbacks; unbiased estimator).

Plan: analysis/strategy_factory/ideas/decision_frequency_20261014/PLAN.md (commit e8e66687), written before results.
Previously inspected history: descriptive / discovery only.
Usage: python tools/decision_frequency.py OUT_DIR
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
import intraday_engine as ie  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

START, HALF, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
MATRIX = {1: (4, 12, 24, 72), 4: (12, 24, 72, 168), 12: (24, 72, 168), 24: (72, 168, 336)}
FIXED = ("mom_24h", "mom_72h", "mom_168h", "flow_24h", "oi_24h", "crowd_z", "top_z", "volr", "funding")
NATIVE = ("bar_ret", "bar_flow")
NORMAL = __import__("statistics").NormalDist()
SEED = 20261014
COST = 0.002


def hourly(s):
    f = ie.load(s, crowd=False)
    f.index = f.index + ie.FIVE  # bar close time
    agg = f.resample("1h", label="right", closed="right").agg(dict(close="last", volume="sum", delta_volume="sum", oi="last", crowd_ratio="last",
                                                                    top_ratio="last", fund_rate="sum"))
    h = agg.dropna(subset=["close"])
    lr = np.log(h["close"]).diff()
    out = pd.DataFrame(index=h.index)
    out["close"] = h["close"]
    for L in (24, 72, 168):
        out[f"mom_{L}h"] = np.log(h["close"] / h["close"].shift(L))
    out["flow_24h"] = h["delta_volume"].rolling(24).sum() / h["volume"].rolling(24).sum()
    out["oi_24h"] = np.log(h["oi"] / h["oi"].shift(24))
    for col, name in (("crowd_ratio", "crowd_z"), ("top_ratio", "top_z")):
        x = h[col]
        out[name] = (x - x.rolling(2160, min_periods=720).mean()) / x.rolling(2160, min_periods=720).std()
    out["volr"] = lr.rolling(24, min_periods=12).std() / lr.rolling(720, min_periods=240).std()
    out["funding"] = h["fund_rate"].replace(0.0, np.nan).ffill()
    out["fund_hourly"] = h["fund_rate"]
    out["delta"], out["vol"] = h["delta_volume"], h["volume"]
    return out


def decisions(hf, F):
    d = hf[(hf.index.hour % F == 0)] if F < 24 else hf[hf.index.hour == 0]
    d = d.copy()
    d["bar_ret"] = np.log(d["close"] / hf["close"].shift(F).reindex(d.index))
    d["bar_flow"] = (hf["delta"].rolling(F).sum() / hf["vol"].rolling(F).sum()).reindex(d.index)
    cf = hf["close"]
    fcum = hf["fund_hourly"].cumsum()
    for h in MATRIX[F]:
        d[f"fwd_{h}"] = (np.log(cf.shift(-h) / cf)).reindex(d.index)
        d[f"fund_{h}"] = (fcum.shift(-h) - fcum).reindex(d.index)  # settlements in (t, t+h]
    return d[(d.index >= START) & (d.index < END)]


def ic_cell(per_coin, feat, F, h, rng, draws=500):
    step = h // F
    vals, samples = [], {}
    for s, d in per_coin.items():
        g = d[[feat, f"fwd_{h}"]].dropna().iloc[::step]
        if len(g) < 30:
            continue
        samples[s] = g
        vals.append(g[feat].rank().corr(g[f"fwd_{h}"].rank()))
    if not vals:
        return None
    est = float(np.mean(vals))
    blk = max(2, int(30 * 24 / h))
    boots = []
    for _ in range(draws):
        bv = []
        for g in samples.values():
            n = len(g)
            starts = rng.integers(0, n, int(math.ceil(n / blk)))
            idx = (starts[:, None] + np.arange(blk)[None, :]).ravel()[:n] % n
            x = g.iloc[idx]
            bv.append(x[feat].rank().corr(x[f"fwd_{h}"].rank()))
        boots.append(float(np.mean(bv)))
    boots = np.array(boots)
    halves = {}
    for hk, (lo, hi) in (("half1", (START, HALF)), ("half2", (HALF, END))):
        hv = [g[(g.index >= lo) & (g.index < hi)] for g in samples.values()]
        hv = [x[feat].rank().corr(x[f"fwd_{h}"].rank()) for x in hv if len(x) >= 20]
        halves[hk] = round(float(np.mean(hv)), 4) if hv else None
    se = float(boots.std(ddof=1))
    return dict(ic=round(est, 4), ci90=[round(float(np.quantile(boots, .05)), 4), round(float(np.quantile(boots, .95)), 4)],
                p=float(2 * (1 - NORMAL.cdf(abs(est / se)))) if se > 0 else 1.0, n_nonoverlap=int(sum(len(g) for g in samples.values())), **halves,
                same_sign_halves=bool(halves["half1"] is not None and halves["half2"] is not None and np.sign(halves["half1"]) == np.sign(halves["half2"])))


def econ_cell(per_coin, feat, F, h, direction):
    """Causal tercile rule on the trailing-365-day percentile of the feature; non-overlapping decisions; direction from half-1 IC."""
    step = h // F
    win = int(365 * 24 / F)
    trades = []
    for s, d in per_coin.items():
        pct = d[feat].rolling(win, min_periods=max(10, win // 4)).rank(pct=True)
        pos = np.where(pct >= 2 / 3, 1.0, np.where(pct <= 1 / 3, -1.0, 0.0)) * direction
        x = pd.DataFrame(dict(pos=pos, fwd=d[f"fwd_{h}"], fund=d[f"fund_{h}"]), index=d.index).dropna().iloc[::step]
        x = x[x["pos"] != 0]
        gross = x["pos"] * (np.exp(x["fwd"]) - 1)
        net = gross - COST - x["pos"] * x["fund"]
        trades.append(pd.DataFrame(dict(gross=gross, net=net)))
    t = pd.concat(trades)
    if len(t) < 10:
        return dict(trades=int(len(t)))
    per_year = len(t) / ((END - START).days / 365)
    h2 = t[t.index >= HALF]
    return dict(trades=int(len(t)), gross_bps=round(float(t["gross"].mean() * 1e4), 1), net_bps=round(float(t["net"].mean() * 1e4), 1),
                hit=round(float((t["net"] > 0).mean()), 3), net_sharpe_ann=round(float(t["net"].mean() / t["net"].std() * math.sqrt(per_year)), 2),
                half2_net_bps=round(float(h2["net"].mean() * 1e4), 1) if len(h2) else None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    hf = {s: hourly(s) for s in ie.SYMBOLS}
    res = dict(schema_version="decision_frequency_v1", plan_commit="e8e66687", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", cells={})
    for F, hs in MATRIX.items():
        per_coin = {s: decisions(hf[s], F) for s in ie.SYMBOLS}
        for feat in FIXED + NATIVE:
            for h in hs:
                ic = ic_cell(per_coin, feat, F, h, rng)
                if ic is None:
                    continue
                direction = np.sign(ic["half1"]) if ic.get("half1") else np.sign(ic["ic"])
                ic["economics_direction_from_half1"] = econ_cell(per_coin, feat, F, h, direction or 1.0)
                res["cells"][f"{F}h|{feat}|{h}h"] = ic
        print("frequency done", F, flush=True)
    q = adjusted_pvalues({k: v["p"] for k, v in res["cells"].items()}, method="BH")
    prom = []
    for k, v in res["cells"].items():
        v["q_bh"] = round(float(q[k]), 4)
        ec = v["economics_direction_from_half1"]
        v["promising"] = bool((v["ci90"][0] > 0 or v["ci90"][1] < 0) and v["same_sign_halves"] and (ec.get("net_bps") or -1) > 0 and v["q_bh"] <= 0.10)
        if v["promising"]:
            prom.append(k)
    res["promising"] = prom
    # same (feature, horizon) across decision frequencies
    comp = {}
    for feat in FIXED + NATIVE:
        for h in sorted({h for hs in MATRIX.values() for h in hs}):
            row = {f"{F}h": dict(ic=res["cells"][f"{F}h|{feat}|{h}h"]["ic"], net_bps=res["cells"][f"{F}h|{feat}|{h}h"]["economics_direction_from_half1"].get("net_bps"))
                   for F in MATRIX if f"{F}h|{feat}|{h}h" in res["cells"]}
            if len(row) > 1:
                comp[f"{feat}|{h}h"] = row
    res["same_horizon_across_frequencies"] = comp
    out.mkdir(parents=True, exist_ok=True)
    (out / "decision_frequency.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("promising", prom)
    for F, hs in MATRIX.items():
        print(f"== {F}h decisions")
        for feat in FIXED + NATIVE:
            cells = []
            for h in hs:
                v = res["cells"].get(f"{F}h|{feat}|{h}h")
                if not v:
                    continue
                sig = "*" if (v["ci90"][0] > 0 or v["ci90"][1] < 0) else " "
                ec = v["economics_direction_from_half1"]
                cells.append(f"{h}h:{v['ic']:+.3f}{sig}[{ec.get('gross_bps')}/{ec.get('net_bps')}bp,h2 {ec.get('half2_net_bps')}]")
            print(f"  {feat:9s}", " ".join(cells))


if __name__ == "__main__":
    main()
