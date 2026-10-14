"""POST-HOC robustness check of the time-scale atlas (written after seeing its results; labelled as such).

Why: the pre-registered estimator (within calendar-month Spearman IC) can be mechanically biased at long horizons — past and future
h-bar returns inside a ~720-bar month window are negatively related for a pure random walk, and persistent regressors (funding,
crowd ratio) carry a small-sample Stambaugh-type bias. Two checks:
  A. NULL: replace prices by a driftless random walk with each coin's 5m volatility (non-price features stay real); the same
     estimator must give ~0 everywhere — any systematic IC is estimator bias.
  B. FULL-SAMPLE estimator: per coin, Spearman over the whole period on NON-overlapping decision points (every h bars), averaged
     over coins; 90% CI by moving-block bootstrap (30-day blocks, 500 draws).
Usage: python tools/time_scale_atlas_check.py OUT_DIR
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
import intraday_engine as ie  # noqa: E402
import time_scale_atlas as ta  # noqa: E402

SEED = 20261014


def synthetic_loader(rng):
    real = ie.load

    def load(s, crowd=False):
        f = real(s, crowd=crowd)
        r = np.log(f["close"]).diff().fillna(0.0)
        sd = float(r.std())
        sim = np.exp(np.cumsum(rng.standard_normal(len(f)) * sd)) * float(f["close"].iloc[0])
        f = f.copy()
        f["close"] = sim
        return f
    return load


def full_sample_ic(df, feat, h, rng, draws=500):
    col = f"mom_{h}" if feat == "mom_h" else feat
    vals, per_coin = [], {}
    for s, g in df.groupby("coin"):
        g = g[[col, f"fwd_{h}"]].dropna().iloc[::h]
        if len(g) < 30:
            continue
        per_coin[s] = g
        vals.append(g[col].rank().corr(g[f"fwd_{h}"].rank()))
    if not vals:
        return None
    est = float(np.mean(vals))
    boots = []
    for _ in range(draws):
        bv = []
        for g in per_coin.values():
            n = len(g)
            blk = max(1, int(30 * 24 / h))
            starts = rng.integers(0, n, int(np.ceil(n / blk)))
            idx = (starts[:, None] + np.arange(blk)[None, :]).ravel()[:n] % n
            x = g.iloc[idx]
            bv.append(x[col].rank().corr(x[f"fwd_{h}"].rank()))
        boots.append(np.mean(bv))
    return dict(ic=round(est, 4), ci90=[round(float(np.quantile(boots, .05)), 4), round(float(np.quantile(boots, .95)), 4)],
                n_nonoverlap=int(sum(len(g) for g in per_coin.values())))


def build(loader=None):
    if loader is not None:
        ie.load = loader
    per = {c: [] for c in ta.CLOCKS}
    for s in ie.SYMBOLS:
        b = ta.coin_bars(s)
        for c in ta.CLOCKS:
            per[c].append(b[c])
    return {c: pd.concat(per[c]).sort_index() for c in ta.CLOCKS}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    real_load = ie.load
    real = build()
    null = build(synthetic_loader(np.random.default_rng(SEED)))
    ie.load = real_load
    res = dict(schema_version="time_scale_atlas_check_v1", status="POST_HOC_AFTER_RESULTS", null_monthly_ic={}, full_sample_ic={}, null_full_sample_ic={})
    for c in ta.CLOCKS:
        for feat in ta.FEATS:
            for h in ta.HORIZONS:
                k = f"{c}|{feat}|{h}"
                res["null_monthly_ic"][k] = ta.summarize(ta.monthly_ic(null[c], feat, h)).get("ic")
                res["full_sample_ic"][k] = full_sample_ic(real[c], feat, h, rng)
                if feat in ("mom24", "mom_h"):
                    res["null_full_sample_ic"][k] = full_sample_ic(null[c], feat, h, rng, draws=100)
        print("done", c, flush=True)
    atlas = json.loads((out / "time_scale_atlas.json").read_text(encoding="utf-8"))
    surv = []
    for k, cell in atlas["cells"].items():
        fs = res["full_sample_ic"].get(k)
        if not cell.get("candidate_scale") or not fs:
            continue
        lo, hi = fs["ci90"]
        if np.sign(fs["ic"]) == np.sign(cell["ic"]) and (lo > 0 or hi < 0):
            surv.append(dict(cell=k, monthly_ic=cell["ic"], null_monthly_ic=res["null_monthly_ic"][k], full_sample_ic=fs["ic"], ci90=fs["ci90"],
                             n_nonoverlap=fs["n_nonoverlap"], quintile_spread_bps=cell.get("quintile_spread_bps")))
    res["candidates_surviving_full_sample"] = surv
    (out / "time_scale_atlas_check.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for c in ta.CLOCKS:
        print("==", c)
        for feat in ta.FEATS:
            print(f"  {feat:8s}", " ".join(
                f"h{h}: null {res['null_monthly_ic'][f'{c}|{feat}|{h}'] if res['null_monthly_ic'][f'{c}|{feat}|{h}'] is not None else float('nan'):+.3f} "
                f"full {(res['full_sample_ic'][f'{c}|{feat}|{h}'] or {}).get('ic', float('nan')):+.3f}{(res['full_sample_ic'][f'{c}|{feat}|{h}'] or {}).get('ci90')}"
                for h in ta.HORIZONS))
    print("null full-sample mom:", res["null_full_sample_ic"])
    print("surviving:", json.dumps(surv, indent=0))


if __name__ == "__main__":
    main()
