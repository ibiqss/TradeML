"""Seed parquet files for tools/k2c4_paper.py from the research snapshots (raw columns, research known-time conventions untouched).
Usage: python tools/k2c4_paper_seed.py OUT_DIR [--from 2026-03-01] [--to 2026-10-18]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261014"
NEW = ROOT / "data/snapshots/newdata_20261014"
USDT = ROOT / "data/snapshots/usdtusd_20261014"


def cut(d, a, b, cols):
    d = d.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    return d[(d["timestamp"] >= a) & (d["timestamp"] < b)][["timestamp"] + cols].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--from", dest="start", default="2026-03-01")
    ap.add_argument("--to", dest="end", default="2026-10-18")
    x = ap.parse_args()
    a, b = pd.Timestamp(x.start, tz="UTC"), pd.Timestamp(x.end, tz="UTC")
    out = Path(x.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in ("BTC", "ETH", "SOL"):
        cut(pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet"), a, b, ["open", "high", "low", "close", "volume", "taker_buy_volume"]).to_parquet(out / f"perp_{s}.parquet", index=False)
        cut(pd.read_parquet(SNAP / f"spot_historical/{s}USDT_1h.parquet"), a, b, ["close"]).to_parquet(out / f"spot_{s}.parquet", index=False)
        cut(pd.read_parquet(SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet"), a, b, ["sum_open_interest"]).to_parquet(out / f"oi_{s}.parquet", index=False)
        cut(pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet"), a, b, ["funding_rate"]).to_parquet(out / f"funding_{s}.parquet", index=False)
        cut(pd.read_parquet(NEW / f"coinbase/{s}-USD_1h.parquet"), a, b, ["close"]).to_parquet(out / f"cb_{s}.parquet", index=False)
    cut(pd.read_parquet(USDT / "coinbase/USDT-USD_1h.parquet"), a, b, ["close"]).to_parquet(out / "cb_USDT.parquet", index=False)
    print("seed written", out, sorted(p.name for p in out.glob("*.parquet")))


if __name__ == "__main__":
    main()
