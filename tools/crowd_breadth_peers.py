"""Crowd breadth from 15 peers (BTC/ETH/SOL + 13 alts) vs 2 peers (BTC/ETH/SOL only); trading stays BTC/ETH/SOL.

Plan: analysis/reports/crowd_risk_20261015/PLAN_breadth_peers.md, written before results.
Usage: python tools/crowd_breadth_peers.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
from crowd_sizing import pct  # noqa: E402

SEL1 = pd.Timestamp("2025-11-01", tz="UTC")
Y23 = pd.Timestamp("2023-01-01", tz="UTC")


def sh(x):
    return round(float(x.mean() / x.std() * math.sqrt(365)), 2)


def stats(x):
    return dict(all=sh(x), sel=sh(x[x.index < SEL1]), m11=sh(x[x.index >= SEL1]), y23=sh(x[x.index >= Y23]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    br16 = dict(lab.br_p)
    Z = pd.DataFrame({s: lab.fr[s]["z24"].reindex(lab.days) for s in ca.REF})
    br3 = {}
    for s in ca.REF:
        zo = Z[[o for o in ca.REF if o != s]]
        lp, sp = pct((zo > .5).where(zo.notna()).mean(axis=1)), pct((zo < -.5).where(zo.notna()).mean(axis=1))
        br3[s] = pd.Series(np.where(lab.w[s] < 0, lp, sp), index=lab.days)
    res = dict(schema_version="crowd_breadth_peers_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", rows={})
    for dvt in (0, 1):
        res["rows"][f"M{'+DVT' if dvt else ''}"] = stats(lab.p3(1, 0, 0, dvt))
        for name, b in (("BR16", br16), ("BR3", br3)):
            lab.br_p = b
            res["rows"][f"M+{name}{'+DVT' if dvt else ''}"] = stats(lab.p3(1, 0, 1, dvt))
    for k, v in res["rows"].items():
        print(f"{k:14s} {v}", flush=True)
    r = res["rows"]
    gain = {p: dict(br16=r["M+BR16"][p] - r["M"][p], br3=r["M+BR3"][p] - r["M"][p]) for p in ("all", "sel", "m11", "y23")}
    res["gain_over_M"] = gain
    res["br3_replaces_br16"] = bool(all(gain[p]["br16"] > 0 and gain[p]["br3"] >= 0.75 * gain[p]["br16"] for p in ("all", "sel")))
    print("gain", gain, "| BR3 replaces BR16:", res["br3_replaces_br16"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_breadth_peers.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
