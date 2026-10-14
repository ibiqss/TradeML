"""Export the CROWD paper recorder seed (raw 5m ratio, 1h closes, funding) from a local Binance Vision snapshot.

Same raw inputs and known-time conventions as tools/combo_context_study.py: ratio known at create_time + 5 min (= API timestamp),
kline keyed by open time, funding by fundingTime. Usage: python tools/crowd_paper_seed.py SNAPSHOT_DIR OUT.json [--from YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def ms(idx):
    t = pd.to_datetime(idx)
    t = t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")
    return (t.astype("int64") // 10**6).astype("int64") if str(t.dtype).endswith("[ns, UTC]") else t.map(lambda x: int(x.timestamp() * 1000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("out")
    ap.add_argument("--from", dest="start", default="2026-02-15")
    ap.add_argument("--ratio-from", default="2026-07-01")
    a = ap.parse_args()
    snap = Path(a.snapshot)
    lo = int(pd.Timestamp(a.start, tz="UTC").timestamp() * 1000)
    rlo = int(pd.Timestamp(a.ratio_from, tz="UTC").timestamp() * 1000)
    out = {}
    for s in ("BTC", "ETH", "SOL"):
        m = pd.read_parquet(snap / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "count_long_short_ratio"]).dropna()
        rk = ms(m["create_time"]) + 300_000
        ratio = {int(t): float(v) for t, v in zip(rk, m["count_long_short_ratio"]) if t >= rlo}
        k = pd.read_parquet(snap / f"historical/{s}USDT_1h.parquet", columns=["timestamp", "close"]).dropna()
        kline = {int(t): float(v) for t, v in zip(ms(k["timestamp"]), k["close"]) if t >= lo}
        f = pd.read_parquet(snap / f"futures_context/{s}USDT_funding.parquet", columns=["timestamp", "funding_rate"]).dropna()
        funding = {int(t): float(v) for t, v in zip(ms(f["timestamp"]), f["funding_rate"]) if t >= lo}
        out[s] = dict(ratio=ratio, kline=kline, funding=funding)
        print(s, len(ratio), len(kline), len(funding))
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
