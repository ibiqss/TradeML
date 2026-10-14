"""Time-scale atlas: where (which horizon, which clock) are existing features predictive? Descriptive, not a strategy search.

Plan: analysis/strategy_factory/ideas/time_scale_atlas_20261014/PLAN.md (commit 4d64bab7), written before results.
Usage: python tools/time_scale_atlas.py OUT_DIR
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

START = pd.Timestamp("2022-03-01", tz="UTC")
HALF = pd.Timestamp("2024-07-01", tz="UTC")
HORIZONS = (1, 4, 8, 24, 72, 168)
CLOCKS = ("time", "volume", "volatility")
FEATS = ("mom24", "mom_h", "flow4", "oi24", "crowd_z", "top_z", "volr", "funding")
NORMAL = __import__("statistics").NormalDist()
SEED = 20261014
DAY5 = 288
MONTH5 = 30 * DAY5


def zscore(x, win=90 * DAY5, minp=30 * DAY5):
    return (x - x.rolling(win, min_periods=minp).mean()) / x.rolling(win, min_periods=minp).std()


def boundaries(u):
    U = np.cumsum(np.nan_to_num(u))
    k = np.floor(U)
    return np.flatnonzero(np.diff(k, prepend=k[0]) > 0)


def coin_bars(s):
    f = ie.load(s, crowd=False)
    c = f["close"].to_numpy(float)
    r5 = np.log(f["close"]).diff()
    qv = f["quote_volume"]
    thr_v = qv.rolling(MONTH5, min_periods=MONTH5 // 3).mean() * 12
    thr_s = (r5 ** 2).rolling(MONTH5, min_periods=MONTH5 // 3).mean() * 12
    clocks = {
        "time": np.flatnonzero(f.index.minute == 55),
        "volume": boundaries((qv / thr_v).to_numpy()),
        "volatility": boundaries(((r5 ** 2) / thr_s).to_numpy()),
    }
    cumV, cumD, cumQ = np.cumsum(f["volume"].fillna(0).to_numpy()), np.cumsum(f["delta_volume"].fillna(0).to_numpy()), np.cumsum(qv.fillna(0).to_numpy())
    crowd_z, top_z = zscore(f["crowd_ratio"]).to_numpy(), zscore(f["top_ratio"]).to_numpy()
    fund = f["fund_rate"].replace(0.0, np.nan).ffill().to_numpy()
    oi = f["oi"].to_numpy(float)
    thr_v_arr = thr_v.to_numpy()
    t_close = f.index + ie.FIVE
    out = {}
    for name, B in clocks.items():
        cb = c[B]
        lc = np.log(cb)
        df = pd.DataFrame(index=t_close[B])
        df["coin"] = s
        df["mom24"] = lc - np.roll(lc, 24)
        V, D, Q = cumV[B], cumD[B], cumQ[B]
        df["flow4"] = (D - np.roll(D, 4)) / (V - np.roll(V, 4))
        lo = np.log(oi[B])
        df["oi24"] = lo - np.roll(lo, 24)
        df["crowd_z"], df["top_z"], df["funding"] = crowd_z[B], top_z[B], fund[B]
        br = pd.Series(np.diff(lc, prepend=np.nan))
        df["volr"] = (br.rolling(24, min_periods=12).std() / br.rolling(720, min_periods=240).std()).to_numpy()
        df["vol_regime_ratio"] = ((Q - np.roll(Q, 24)) / (thr_v_arr[B] * 24)) if name == "time" else np.nan
        for h in HORIZONS:
            df[f"mom_{h}"] = lc - np.roll(lc, h)
            fwd = np.roll(lc, -h) - lc
            fwd[-h:] = np.nan
            df[f"fwd_{h}"] = fwd
        df.iloc[:720] = np.nan  # rolled values at the start are invalid
        df["coin"] = s
        out[name] = df[df.index >= START]
        out[name + "_bars_per_day"] = len(B) / ((f.index[-1] - f.index[0]).days)
    return out


def monthly_ic(df, feat, h, mask=None):
    x = df if mask is None else df[mask]
    col = f"mom_{h}" if feat == "mom_h" else feat
    sub = x[[col, f"fwd_{h}", "coin"]].dropna()
    if len(sub) < 50:
        return pd.Series(dtype=float)
    month = sub.index.tz_convert(None).to_period("M")
    ics = sub.groupby([month, sub["coin"]]).apply(lambda g: g[col].rank().corr(g[f"fwd_{h}"].rank()) if len(g) >= 20 else np.nan).dropna()
    return ics.groupby(level=0).mean()


def quintile_spread(df, feat, h, sign):
    col = f"mom_{h}" if feat == "mom_h" else feat
    sub = df[[col, f"fwd_{h}", "coin"]].dropna()
    month = sub.index.tz_convert(None).to_period("M")
    vals = []
    for _, g in sub.groupby([month, sub["coin"]]):
        if len(g) < 50:
            continue
        q = pd.qcut(g[col].rank(method="first"), 5, labels=False)
        vals.append(g[f"fwd_{h}"][q == 4].mean() - g[f"fwd_{h}"][q == 0].mean())
    return float(np.mean(vals) * sign * 1e4) if vals else None


def summarize(ic):
    if len(ic) < 6:
        return dict(n_months=int(len(ic)))
    t = float(ic.mean() / ic.std(ddof=1) * math.sqrt(len(ic)))
    idx = ic.index.to_timestamp().tz_localize("UTC")
    h1, h2 = ic[idx < HALF], ic[idx >= HALF]
    return dict(n_months=int(len(ic)), ic=round(float(ic.mean()), 4), t=round(t, 2), p=float(2 * (1 - NORMAL.cdf(abs(t)))),
                ic_half1=round(float(h1.mean()), 4) if len(h1) else None, ic_half2=round(float(h2.mean()), 4) if len(h2) else None,
                same_sign_halves=bool(len(h1) and len(h2) and np.sign(h1.mean()) == np.sign(h2.mean())))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    per = {c: [] for c in CLOCKS}
    bpd = {}
    for s in ie.SYMBOLS:
        b = coin_bars(s)
        for c in CLOCKS:
            per[c].append(b[c])
            bpd[f"{s}_{c}"] = round(b[c + "_bars_per_day"], 1)
        print(s, "bars", {c: len(b[c]) for c in CLOCKS}, flush=True)
    data = {c: pd.concat(per[c]).sort_index() for c in CLOCKS}
    res = dict(schema_version="time_scale_atlas_v1", plan_commit="4d64bab7", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", bars_per_day=bpd, cells={})
    ics = {}
    for c in CLOCKS:
        for feat in FEATS:
            for h in HORIZONS:
                ic = monthly_ic(data[c], feat, h)
                ics[(c, feat, h)] = ic
                s = summarize(ic)
                if "ic" in s:
                    s["quintile_spread_bps"] = round(quintile_spread(data[c], feat, h, np.sign(s["ic"])) or 0.0, 1)
                res["cells"][f"{c}|{feat}|{h}"] = s
        print("clock done", c, flush=True)
    pv = {k: v["p"] for k, v in res["cells"].items() if "p" in v}
    q = adjusted_pvalues(pv, method="BH")
    cands = []
    for k, v in res["cells"].items():
        if k in q:
            v["q_bh"] = round(float(q[k]), 4)
            v["candidate_scale"] = bool(v["q_bh"] <= 0.10 and v["same_sign_halves"] and (v.get("quintile_spread_bps") or 0) > 20)
            if v["candidate_scale"]:
                cands.append(k)
    res["candidates"] = cands
    # S1: decay curves (time clock) and S3: activity clock vs calendar clock (paired monthly bootstrap of |IC| difference)
    s3 = {}
    for feat in FEATS:
        for h in HORIZONS:
            base = ics[("time", feat, h)]
            for c in ("volume", "volatility"):
                other = ics[(c, feat, h)]
                j = pd.concat([base, other], axis=1, keys=["t", "o"]).dropna()
                if len(j) < 12:
                    continue
                d = (j["o"].abs() - j["t"].abs()).to_numpy()
                boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
                s3[f"{c}|{feat}|{h}"] = dict(abs_ic_diff=round(float(d.mean()), 4), ci90=[round(float(np.quantile(boots, .05)), 4), round(float(np.quantile(boots, .95)), 4)],
                                             same_sign=bool(np.sign(j["o"].mean()) == np.sign(j["t"].mean())))
    res["S3_activity_vs_calendar"] = s3
    res["S3_summary"] = {c: dict(cells=sum(k.startswith(c) for k in s3), better_ci_above_0=sum(k.startswith(c) and v["ci90"][0] > 0 for k, v in s3.items()),
                                 worse_ci_below_0=sum(k.startswith(c) and v["ci90"][1] < 0 for k, v in s3.items()),
                                 mean_abs_ic_diff=round(float(np.mean([v["abs_ic_diff"] for k, v in s3.items() if k.startswith(c)])), 4)) for c in ("volume", "volatility")}
    # S2 regimes and lifetime (calendar clock)
    t = data["time"]
    volr_med = t.groupby("coin")["volr"].transform(lambda x: x.rolling(2160, min_periods=720).median())
    am = t["mom24"].abs()
    lo_t = t.groupby("coin")["mom24"].transform(lambda x: x.abs().rolling(2160, min_periods=720).quantile(1 / 3))
    hi_t = t.groupby("coin")["mom24"].transform(lambda x: x.abs().rolling(2160, min_periods=720).quantile(2 / 3))
    regimes = {"high_vol": t["volr"] >= volr_med, "low_vol": t["volr"] < volr_med, "strong_trend": am >= hi_t, "weak_trend": am <= lo_t,
               "high_volume": t["vol_regime_ratio"] >= 1, "low_volume": t["vol_regime_ratio"] < 1}
    s2 = {}
    for feat in FEATS:
        for h in HORIZONS:
            s2[f"{feat}|{h}"] = {rn: summarize(monthly_ic(t, feat, h, m.fillna(False).to_numpy())).get("ic") for rn, m in regimes.items()}
    res["S2_regime_ic"] = s2
    res["lifetime_ic_by_horizon"] = {feat: {rn: [s2[f"{feat}|{h}"][rn] for h in HORIZONS] for rn in ("high_vol", "low_vol")} for feat in FEATS}
    out.mkdir(parents=True, exist_ok=True)
    (out / "time_scale_atlas.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("candidates", cands)
    print("S3", res["S3_summary"])
    for c in CLOCKS:
        print("==", c)
        for feat in FEATS:
            print(f"  {feat:8s}", " ".join(f"h{h}:{res['cells'][f'{c}|{feat}|{h}'].get('ic', float('nan')):+.3f}(t{res['cells'][f'{c}|{feat}|{h}'].get('t', 0):+.1f},{res['cells'][f'{c}|{feat}|{h}'].get('quintile_spread_bps', 0):+.0f}bp)" for h in HORIZONS))


if __name__ == "__main__":
    main()
