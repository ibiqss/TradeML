"""Parity: tools/k2c4_features.arrays (raw series) vs the research arrays (k2c4_reeval.load) -> same K2/C4 decisions and trades.
Usage: python tools/k2c4_features_parity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_features as kf  # noqa: E402
import k2c4_reeval as kr  # noqa: E402


def raw(s):
    return dict(perp=pd.read_parquet(cc.SNAP / f"historical/{s}USDT_1h.parquet"), spot=pd.read_parquet(cc.SNAP / f"spot_historical/{s}USDT_1h.parquet"),
                cb=pd.read_parquet(cc.NEW / f"coinbase/{s}-USD_1h.parquet"), usdt=pd.read_parquet(cc.USDT_USD / "coinbase/USDT-USD_1h.parquet"),
                oi=pd.read_parquet(cc.SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet"), funding=pd.read_parquet(cc.SNAP / f"futures_context/{s}USDT_funding.parquet"))


def main():
    research = kr.load()
    hold = {"K2": 168, "C4": 72}
    keys = ("close", "tsmom", "ret_72h_z", "oi_72h_z", "funding_z", "taker_buy_4h", "cb_premium_z", "r72_z", "pcvd72_z", "oi72_z", "p4h", "p4l", "low24", "high24", "fund_hourly")
    mine = {}
    for s, a in research.items():
        grid = a["_index"]
        r = raw(s)
        b = kf.arrays(r["perp"], r["spot"], r["cb"], r["usdt"], r["oi"], r["funding"], grid)
        mine[s] = b
        worst = {k: float(np.nanmax(np.abs(np.asarray(a[k], float) - b[k]))) for k in keys}
        nan_mismatch = {k: int((np.isnan(np.asarray(a[k], float)) != np.isnan(b[k])).sum()) for k in keys}
        print(s, "max abs diff", {k: round(v, 12) for k, v in worst.items() if v > 1e-9} or "all 0", "| nan mismatches", {k: v for k, v in nan_mismatch.items() if v} or "none")
    for label, data in (("research", research), ("features", mine)):
        items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
        tr, _ = core.execute(items, hold, start=pd.Timestamp("2022-03-01", tz="UTC"))
        print(label, "decisions", len(items), "trades", len(tr), "sum net", round(sum(t["net"] for t in tr), 6))
        if label == "research":
            ref = [(t["playbook"], t["symbol"], str(t["entry_time"]), t["status"], round(t["net"], 9)) for t in tr]
        else:
            got = [(t["playbook"], t["symbol"], str(t["entry_time"]), t["status"], round(t["net"], 9)) for t in tr]
            print("identical trades:", ref == got)


if __name__ == "__main__":
    main()
