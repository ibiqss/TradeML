"""POST-HOC (after seeing the test) diagnostics for the crowd-sources study. No re-selection; labelled post-hoc.

Blends of P1 with C2 (top-trader position, follow; chosen point) and with C5 (levered crowd, OI; chosen point), 50/50 weights.
Usage: python tools/agent_crowd_sources_posthoc.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_crowd_sources_study as cs  # noqa: E402
import agent_positioning_study as ap  # noqa: E402
import combo_context_study as cc  # noqa: E402


def main():
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    for s in cs.SYMBOLS:
        frames[s] = cs.extras(s, frames[s][frames[s].index < cs.END].copy(), grid[grid < cs.END])
    idx = frames["BTC"].index
    W = lambda c, p: {s: ap.to_weights(cs.signal(c, frames[s], p), idx) for s in cs.SYMBOLS}  # noqa: E731
    p1 = W("P1", cs.P1_PARAMS)
    others = {"C2_follow_L24_k1.5": W("C2", dict(dir="follow", L=24, k=1.5)), "C5_oi_k0.5_t0": W("C5", dict(conf="oi", k=0.5, t=0.0))}
    res = dict(status="POST_HOC_EXPLORATION_NOT_EVIDENCE")
    for n, w in others.items():
        bw = {s: (p1[s] + w[s]) / 2 for s in cs.SYMBOLS}
        r, cp, tr = ap.run_weights(frames, bw)
        res[f"BLEND_P1_{n}"] = {lab: ap.summary(r, tr, lo, hi) for lab, lo, hi in
                                (("selection_common", cs.COMMON, cs.SPLIT), ("selection_from_2022_03", ap.START, cs.SPLIT),
                                 ("test_last11", cs.SPLIT, cs.END), ("last3m", cs.LAST3, cs.END))}
    r, cp, tr = ap.run_weights(frames, p1)
    res["P1_alone"] = {lab: ap.summary(r, tr, lo, hi) for lab, lo, hi in
                       (("selection_common", cs.COMMON, cs.SPLIT), ("selection_from_2022_03", ap.START, cs.SPLIT),
                        ("test_last11", cs.SPLIT, cs.END), ("last3m", cs.LAST3, cs.END))}
    (out / "posthoc.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for n, v in res.items():
        if isinstance(v, dict):
            print(n, {k: (x["total_pct"], x["sharpe"], x["max_dd_pct"]) for k, x in v.items()})


if __name__ == "__main__":
    main()
