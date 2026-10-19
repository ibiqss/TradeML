"""CVD x OI playbook family (C1-C4): perp/spot taker-flow divergence with open interest, walk-forward + timing null.

Rules fixed in analysis/strategy_factory/ideas/cvd_oi_20261012/HYPOTHESES.md (commit a016d041) before this tool was
run. Execution and protocol: tools/playbook2_wf.run. Exploration only, not evidence.

Usage: python tools/cvd_oi_wf.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import playbook_study as ps  # noqa: E402
import playbook2_wf as p2  # noqa: E402

GRIDS = {
    "C1": ((1, 1.5, 2), (0, .5, 1), (12, 24, 72), (12, 24, 48)),
    "C2": ((1, 1.5, 2), (0, -.5, -1), (12, 24, 72), (0, 1, 2)),
    "C3": ((.5, 1, 1.5), (0, 1, 2), (12, 24, 72), (12, 24, 48)),
    "C4": ((.5, 1, 1.5), (0, .5, 1), (0, .5, 1), (24, 48, 72)),
}


def extras(f, s):
    a = ps.arrays(f)
    grid = f.index
    perp = cc.read(cc.SNAP / f"historical/{s}USDT_1h.parquet", ["volume", "delta_volume"], shift=cc.HOUR).reindex(grid)
    spot = cc.read(cc.SNAP / f"spot_historical/{s}USDT_1h.parquet", ["volume", "taker_buy_volume"], shift=cc.HOUR).reindex(grid)
    spot_delta = 2 * spot["taker_buy_volume"] - spot["volume"]
    oi_raw = cc.read(cc.SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet", ["sum_open_interest"])["sum_open_interest"]
    oi = cc.known(oi_raw.where(oi_raw > 0).dropna(), grid)  # zero prints are exchange outages (2026-10-19 audit)
    c = f["close"]
    for n in (12, 24, 72):
        a[f"r{n}"] = np.log(c / c.shift(n)).to_numpy()
        a[f"r{n}_z"] = cc.z(np.log(c / c.shift(n))).to_numpy()
        a[f"pcvd{n}_z"] = cc.z(perp["delta_volume"].rolling(n).sum() / perp["volume"].rolling(n).sum()).to_numpy()
        a[f"scvd{n}_z"] = cc.z(spot_delta.rolling(n).sum() / spot["volume"].rolling(n).sum()).to_numpy()
        a[f"oi{n}_z"] = cc.z(np.log(oi / oi.shift(n))).to_numpy()
    return a


def spec(code, p, a):
    c, n = a["close"], len(a["close"])
    ones = np.ones(n, bool)
    p1, q2, q3, q4 = p
    with np.errstate(invalid="ignore"):
        if code == "C1":
            N, H = q3, q4
            d = np.sign(np.nan_to_num(a[f"r{N}"]))
            setup = (np.abs(a[f"r{N}_z"]) >= p1) & (d * a[f"pcvd{N}_z"] <= -p1) & (a[f"oi{N}_z"] >= q2)
            return d, setup, 0, True, (lambda i, j: True), ones, H, d != 0
        if code == "C2":
            N, mode = q3, q4
            d0 = np.sign(np.nan_to_num(a[f"r{N}"]))
            st = np.sign(np.nan_to_num(a["tsmom"]))
            side = d0 if mode == 0 else -d0 if mode == 1 else np.where(d0 == st, d0, 0.0)
            setup = (np.abs(a[f"r{N}_z"]) >= p1) & (d0 * a[f"pcvd{N}_z"] <= -p1) & (a[f"oi{N}_z"] <= q2)
            return side, setup & (side != 0), 0, True, (lambda i, j: True), ones, 24, side != 0
        if code == "C3":
            N, H = q3, q4
            d = np.sign(np.nan_to_num(a[f"scvd{N}_z"]))
            price = ones if q2 == 0 else (d * a[f"r{N}"] > 0) if q2 == 1 else (d * a[f"r{N}"] < 0)
            setup = (d * a[f"scvd{N}_z"] >= p1) & (d * a[f"pcvd{N}_z"] <= -p1) & price
            return d, setup, 0, True, (lambda i, j: True), ones, H, d != 0
        if code == "C4":
            H = q4
            d = np.sign(np.nan_to_num(a["tsmom"]))
            ctx = np.abs(np.nan_to_num(a["tsmom"])) >= .5
            setup = ctx & (a["r72_z"] * d <= -p1) & (a["pcvd72_z"] * d <= -q2) & (a["oi72_z"] >= q3)
            trig = lambda i, j: (d[i] > 0 and c[j] > a["p4h"][j]) or (d[i] < 0 and c[j] < a["p4l"][j])
            return d, setup, 12, False, trig, ones, H, ctx
    raise KeyError(code)


def main():
    p2.run(GRIDS, spec, extras, Path(sys.argv[1]), "cvd_oi", "a016d041")


if __name__ == "__main__":
    main()
