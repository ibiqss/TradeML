"""Pre-paper gap closure for the frozen XSM_7D_K4_FULLU and NL_D10_H28 (fixed quantity) rules.

Plan: analysis/reports/gaps_20261123/PLAN_gaps.md (commit 1bd80738, before results).
Steps: `needs` writes the (symbol, month) list for the 1h download; `run` computes A1-A4, B1-B3 and (if the order-book sample exists) C.
Usage: py tools/gaps_study.py needs | run [--no-ledger]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import new_listing_fixedqty as nfq  # noqa: E402
import new_listing_study as nl  # noqa: E402
import research_core as rc  # noqa: E402
import xsm_full_universe as xfu  # noqa: E402

OUT = ROOT / "analysis/reports/gaps_20261123"
RAW = OUT / "raw"
H1 = ROOT / "data/snapshots/hourly_gaps_20261123"
PLAN = "analysis/reports/gaps_20261123/PLAN_gaps.md"
W_G, W_X, W_N = 1.0, 0.5, 0.3


def xsm_weights():
    p = xfu.xsm(xfu.load_panel())
    return p["w"], p["net"]  # w at d (known at d 00:00) is held over (d, d + 1]; net is indexed by the accrual day d + 1


def nl_positions(control_pool_survival=True):
    """Fixed-quantity NL_D10_H28 events (same as robust_fixed_qty) with the entry day per position."""
    nl.position = nfq.position_fixed
    K, F = nl.load()
    ev = nl.listing_events(K)
    rng = np.random.default_rng(nl.SEED)
    rows, positions, skipped = nl.run_variant(K, F, ev, 10, 28, rng)
    return K, F, ev, rows, positions, skipped


def needs():
    w, _ = xsm_weights()
    pairs = set()
    held = w.stack()
    held = held[held != 0]
    for (d, s) in held.index:
        if rc.SEL0 <= d < rc.END:
            pairs.add((f"{s}USDT", d.strftime("%Y-%m")))
    _, _, _, rows, positions, _ = nl_positions()
    for r, p in zip(rows, positions):
        for t in p["pnl"].index:
            pairs.add((r["symbol"], t.strftime("%Y-%m")))
            pairs.add(("BTCUSDT", t.strftime("%Y-%m")))
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "hourly_needs.json").write_text(json.dumps(sorted(pairs)), encoding="utf-8")
    print("pairs", len(pairs), "symbols", len({s for s, _ in pairs}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["needs", "run"])
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()
    if a.step == "needs":
        needs()
    else:
        import gaps_run  # noqa: E402
        gaps_run.run(ledger=not a.no_ledger)
