"""K2 + C4 forward lockbox ledger: recompute the frozen rules on a newer data snapshot and record only entries at or
after the lockbox start. Rules, parameters and the decision rule are fixed in
analysis/strategy_factory/ideas/k2c4_forward_20261013/FORWARD_PLAN.md; run this file from the frozen tag named there.

K2: SHORT, (72h ret z ≥ 0.5, OI 72h z ≥ 0.5, W 12), fixed 168h hold. C4: two-sided, (1.5, 0.5, 0), fixed 72h hold.
Both: structural stop = 24h extreme at entry, 20 bps round trip, actual funding, one open K2/C4 position per coin.
Completed trades carry net bps; trades whose hold is not yet covered by the snapshot are PENDING (marked to the
latest close). Exploration bookkeeping only; nothing here trades.

Usage: python tools/k2c4_forward.py --snapshot data/snapshots/<refresh> --newdata data/snapshots/<newdata> --out LEDGER_JSON
       [--start 2026-10-13T00:00:00Z]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402

LOCKBOX_START = "2026-10-13T00:00:00Z"
HOLD = {"K2": 168, "C4": 72}


def outcome(a, e, side, hold):
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]
    n = len(c)
    entry, stop = c[e], (a["low24"][e] if side > 0 else a["high24"][e])
    last = min(e + hold, n - 1)
    for k in range(e + 1, last + 1):
        if side > 0 and l[k] <= stop:
            return "STOP", k, min(o[k], stop)
        if side < 0 and h[k] >= stop:
            return "STOP", k, max(o[k], stop)
    if e + hold <= n - 1:
        return "TIME", e + hold, c[e + hold]
    return "PENDING", last, c[last]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--newdata", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default=LOCKBOX_START)
    args = ap.parse_args()
    cc.SNAP, cc.NEW = (ROOT / args.snapshot).resolve(), (ROOT / args.newdata).resolve()
    last = pd.read_parquet(cc.SNAP / "historical/BTCUSDT_1h.parquet", columns=["timestamp"])["timestamp"].max()
    cc.END = pd.Timestamp(last, tz="UTC") + pd.Timedelta(hours=1)
    import exit_policy_study as ep  # imported after the snapshot paths are set
    start = pd.Timestamp(args.start)
    ents = ep.entries()
    rows, busy = [], {}
    for t, name, s, a, e, side in sorted((t, name, s, a, e, side) for name, items in ents.items() for s, a, e, side, t in items):
        if t < start:
            continue
        if s in busy and t <= busy[s]:
            rows.append(dict(playbook=name, symbol=s, side="LONG" if side > 0 else "SHORT", entry_time=str(t), status="SKIPPED_COIN_BUSY"))
            continue
        status, k, price = outcome(a, e, side, HOLD[name])
        idx = a["_index"]
        paid = float(np.nansum(a["fund_hourly"][e + 1:k + 1]))
        net = side * (price / a["close"][e] - 1) - 0.002 - side * paid
        busy[s] = idx[k] if status != "PENDING" else pd.Timestamp.max.tz_localize("UTC")
        rows.append(dict(playbook=name, symbol=s, side="LONG" if side > 0 else "SHORT", entry_time=str(t), entry_price=float(a["close"][e]),
                         stop_price=float(a["low24"][e] if side > 0 else a["high24"][e]), status=status, exit_time=str(idx[k]),
                         exit_price=float(price), net_bps=round(float(net * 1e4), 1)))
    done = [r for r in rows if r["status"] in ("TIME", "STOP")]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    ledger = dict(schema_version="k2c4_forward_ledger_v1", lockbox_start=args.start, snapshot=args.snapshot, newdata=args.newdata,
                  data_through=str(cc.END), code_commit=commit, completed=len(done),
                  completed_mean_net_bps=round(float(np.mean([r["net_bps"] for r in done])), 1) if done else None,
                  pending=sum(r["status"] == "PENDING" for r in rows), trades=rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(ledger, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in ledger.items() if k != "trades"}, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
