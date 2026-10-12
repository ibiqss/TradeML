"""Multi-timeframe trapped-crowd playbooks F1-F3 (faster K2/C4 analogues).

Rules fixed in analysis/strategy_factory/ideas/mtf_trap_20261012/HYPOTHESES.md (commit 6dc0958e) before this tool was
run (F2's table cell reads "r18_z·d4 ≥ ... karşı hareket r18_z·d4 ≤ −p1"; the condition implemented is r18_z·d4 ≤ −p1,
the counter-trend move). Protocol: tools/playbook2_wf.run. Exploration only, not evidence.

Usage: python tools/mtf_trap_wf.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import cvd_oi_wf as cv  # noqa: E402
import playbook2_wf as p2  # noqa: E402

GRIDS = {
    "F1": ((1, 1.5, 2), (0, .5, 1), (0, .5, 1), (12, 24, 48)),
    "F2": ((.5, 1, 1.5), (0, .5, 1), (3, 6, 12), (12, 24, 48)),
    "F3": ((.5, 1, 1.5), (0, .5, 1), (6, 12, 24), (48, 72, 168)),
}


def extras(f, s):
    a = cv.extras(f, s)
    grid = f.index
    c = f["close"]
    a["T4"] = (sum(np.sign(c / c.shift(n) - 1) for n in (24, 48, 96, 192)) / 4).to_numpy()
    perp = cc.read(cc.SNAP / f"historical/{s}USDT_1h.parquet", ["volume", "delta_volume"], shift=cc.HOUR).reindex(grid)
    oi = cc.known(cc.read(cc.SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet", ["sum_open_interest"])["sum_open_interest"], grid)
    a["r18_z"] = cc.z(np.log(c / c.shift(18))).to_numpy()
    a["cvd18_z"] = cc.z(perp["delta_volume"].rolling(18).sum() / perp["volume"].rolling(18).sum()).to_numpy()
    a["oi18_z"] = cc.z(np.log(oi / oi.shift(18))).to_numpy()
    a["p2h"] = f["high"].rolling(2).max().shift(1).to_numpy()
    a["p2l"] = f["low"].rolling(2).min().shift(1).to_numpy()
    return a


def spec(code, p, a):
    c, n = a["close"], len(a["close"])
    p1, q2, q3, q4 = p
    t4 = np.nan_to_num(a["T4"])
    d4 = np.sign(t4)
    fast = np.abs(t4) >= .5
    reclaim2 = lambda d: (lambda i, j: (d[i] > 0 and c[j] > a["p2h"][j]) or (d[i] < 0 and c[j] < a["p2l"][j]))
    with np.errstate(invalid="ignore"):
        if code == "F1":
            setup = fast & (a["r18_z"] * d4 <= -p1) & (a["cvd18_z"] * d4 <= -q2) & (a["oi18_z"] >= q3)
            return d4, setup, 6, False, reclaim2(d4), np.ones(n, bool), q4, fast
        if code == "F2":
            setup = fast & (a["r18_z"] * d4 <= -p1) & (a["oi18_z"] >= q2) & (a["funding_z"] * d4 <= 0)
            conf = (d4 * a["cb_premium_z"] >= 0) & (d4 * (a["taker_buy_4h"] - .5) >= 0)
            return d4, setup, q3, False, reclaim2(d4), conf, q4, fast
        if code == "F3":
            tsm = np.nan_to_num(a["tsmom"])
            d = np.sign(tsm)
            ctx = np.abs(tsm) >= .5
            setup = ctx & (a["r72_z"] * d <= -p1) & (a["oi72_z"] >= q2) & (t4 * d < .5)
            trig = lambda i, j: t4[j] * d[i] >= .5
            conf = a["pcvd24_z"] * d >= 0
            return d, setup, q3, False, trig, conf, q4, ctx
    raise KeyError(code)


def main():
    p2.run(GRIDS, spec, extras, Path(sys.argv[1]), "mtf_trap", "6dc0958e")


if __name__ == "__main__":
    main()
