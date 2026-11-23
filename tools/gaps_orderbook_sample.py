"""Order-book sample for the gap study (plan C) and its download from cryptohftdata.

Plan: analysis/reports/gaps_20261123/PLAN_gaps.md. Sample (seed 20261123): every NL_D10_H28 entry in 2025-06-28 .. 2026-10-14, 100 random NL
exits, 200 random XSM rebalance orders (coin-day where the target weight changes). Each item = the hour-00 order-book file of that day.
Deviation from the plan, stated before measuring: NL exits are sampled from time exits only (a stop exit happens intraday; its hour is not in the
daily data), so the exit sample understates stop-exit spreads.
Usage: py tools/gaps_orderbook_sample.py [--download]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gaps_study as gs  # noqa: E402

START, END = pd.Timestamp("2025-06-28", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC")
OB = ROOT / "data/snapshots/cryptohftdata_gaps_20261123"
SEED = 20261123


def build():
    rng = np.random.default_rng(SEED)
    _, _, _, rows, positions, _ = gs.nl_positions()
    items = []
    for r, p in zip(rows, positions):
        e = pd.Timestamp(r["entry"], tz="UTC")
        if START <= e < END:
            items.append(dict(kind="NL_ENTRY", symbol=r["symbol"], day=str(e.date()), side="SELL"))
    exits = [dict(kind="NL_EXIT", symbol=r["symbol"], day=str((p["pnl"].index[-1] + gs.nl.DAY).date()), side="BUY")
             for r, p in zip(rows, positions) if p["how"] == "time" and START <= p["pnl"].index[-1] + gs.nl.DAY < END]
    items += [exits[i] for i in sorted(rng.choice(len(exits), size=min(100, len(exits)), replace=False))]
    w, _ = gs.xsm_weights()
    dw = w.diff().fillna(w)
    dw = dw[(dw.index >= START) & (dw.index < END)].stack()
    dw = dw[dw.abs() > 1e-12]
    orders = [dict(kind="XSM", symbol=f"{s}USDT", day=str(d.date()), side="BUY" if v > 0 else "SELL") for (d, s), v in dw.items()]
    items += [orders[i] for i in sorted(rng.choice(len(orders), size=min(200, len(orders)), replace=False))]
    gs.RAW.mkdir(parents=True, exist_ok=True)
    (gs.RAW / "orderbook_sample.json").write_text(json.dumps(items, indent=0), encoding="utf-8")
    print("sample", pd.Series([i["kind"] for i in items]).value_counts().to_dict(), "of xsm orders", len(orders), "time exits", len(exits))
    return items


def download(items):
    import fetch_cryptohftdata as ch
    cl = ch.Client()
    cl.bearer()
    paths = sorted({f"binance_futures/{i['day']}/00/{i['symbol']}_orderbook.parquet" for i in items})

    def one(path):
        p = OB / path
        if p.exists():
            return path, hashlib.sha256(p.read_bytes()).hexdigest()
        body = cl.download(path)
        if body is None:
            return path, None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".part").write_bytes(body)
        p.with_suffix(".part").replace(p)
        return path, hashlib.sha256(body).hexdigest()

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, paths))
    man = dict(source="https://api.cryptohftdata.com/v1/download", plan=gs.PLAN, files={p: h for p, h in res if h}, missing=[p for p, h in res if not h])
    (OB / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("files", len(man["files"]), "missing", len(man["missing"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    it = build()
    if a.download:
        download(it)
