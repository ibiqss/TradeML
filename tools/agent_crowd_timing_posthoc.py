"""POST-HOC diagnostics for the crowd-timing study (written after seeing the test; no re-selection).

1. Pre-registered pick scaled to P1's selection-window mean gross (risk-matched drawdown comparison).
2. Full report of P1 timing + S2 inverse-vol sizing (best-looking one-factor diagnostic), incl. 20 bps, side, coin.
3. Monthly block-bootstrap of the daily Sharpe difference (P1+S2 minus P1) on selection and test.
4. Protective-stop trigger counts.

Usage: python tools/agent_crowd_timing_posthoc.py OUT_DIR CACHE_PICKLE
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_crowd_timing_study as t  # noqa: E402


def sharpe_np(x):
    return float(x.mean() / x.std(ddof=1) * np.sqrt(365)) if x.std() > 0 else 0.0


def boot_diff(da, db, n=2000, seed=20261013):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(dict(a=da, b=db)).dropna()
    months = df.index.to_period("M")
    groups = [df[months == m].to_numpy() for m in months.unique()]
    obs = sharpe_np(df["b"]) - sharpe_np(df["a"])
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        x = np.vstack([groups[i] for i in pick])
        out.append(sharpe_np(x[:, 1]) - sharpe_np(x[:, 0]))
    out = np.array(out)
    return dict(obs=round(obs, 2), p05=round(float(np.percentile(out, 5)), 2), p95=round(float(np.percentile(out, 95)), 2),
                share_le_0=round(float((out <= 0).mean()), 3))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames = t.load(sys.argv[2])
    idx = frames["BTC"].index
    feat = t.features(frames, idx)
    res = dict(status="POST_HOC_DIAGNOSTICS_NOT_SELECTION")
    base_p = dict(D=24, L=24, a=0.5, b="a")
    pick_p = dict(D=1, L=24, a=1.0, b="a")
    base_w = t.sides(feat, idx, base_p)
    pickA = t.sides(feat, idx, pick_p)
    pick_w, _ = t.apply_sizing(pickA, feat, idx, "S2", 24)
    sel = np.asarray((idx >= t.START) & (idx < t.SPLIT))
    g = lambda w: np.mean([np.abs(w[s][sel]).mean() for s in t.SYMBOLS])  # noqa: E731
    scale = g(base_w) / g(pick_w)
    pick_scaled = {s: pick_w[s] * scale for s in t.SYMBOLS}
    rep, _ = t.full_report(frames, pick_scaled, idx)
    res["pick_scaled_to_P1_gross"] = dict(scale=round(float(scale), 3), **{k: rep[k] for k in ("selection", "test_last11", "last3m", "test_last11_20bps")})

    p1s2, _ = t.apply_sizing(base_w, feat, idx, "S2", 24)
    res["P1_plus_S2_full"], _ = t.full_report(frames, p1s2, idx)
    rb, _, _, _ = t.run(frames, base_w)
    rs, _, _, _ = t.run(frames, p1s2)
    rp, _, _, _ = t.run(frames, pick_w)
    for lab, lo, hi in (("selection", t.START, t.SPLIT), ("test_last11", t.SPLIT, t.END)):
        da, db, dp = (t.aps.daily(x[(x.index >= lo) & (x.index < hi)]) for x in (rb, rs, rp))
        res[f"boot_sharpe_diff_P1S2_minus_P1_{lab}"] = boot_diff(da, db)
        res[f"boot_sharpe_diff_PICK_minus_P1_{lab}"] = boot_diff(da, dp)

    stops = {}
    for k in (2.0, 3.0):
        for nm, p in (("P1", base_p), ("pickA", pick_p)):
            a = t.sides(feat, idx, p)
            b = t.sides(feat, idx, p, k_stop=k)
            for lab, lo, hi in (("selection", t.START, t.SPLIT), ("test_last11", t.SPLIT, t.END)):
                m = np.asarray((idx >= lo) & (idx < hi))
                n = sum(int(((a[s] != 0) & (b[s] == 0) & m).sum() > 0 and (((b[s][1:] == 0) & (b[s][:-1] != 0) & (a[s][1:] != 0) & m[1:]).sum())) for s in t.SYMBOLS)
                stops[f"{nm}_stop{k:g}atr_{lab}_stop_events"] = n
    res["stop_events"] = stops
    (out / "posthoc.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
