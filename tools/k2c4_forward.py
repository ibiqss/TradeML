"""K2 + C4 forward lockbox ledger, v2 (2026-10-12 review fix).

v1 (tag k2c4-forward-source-20261013) is withdrawn before its start: its entry generator skipped a decision until the
hold's future bars existed, so a decision could only appear late and back-dated.

v2: decisions come from tools/k2c4_core.decisions (causal, no future bars). Every run appends each decision at or after
the lockbox start that is not yet in the append-only decision log, stamped with the data end at which it was first
seen (`first_seen_data_through`); logged lines are never rewritten. Outcomes are then computed from the logged
decisions only, with tools/k2c4_core.execute (one position per coin across K2/C4, structural stop, K2 168h, C4 72h,
20 bps, funding); open positions are PENDING. Plan: analysis/strategy_factory/ideas/k2c4_forward_20261013/FORWARD_PLAN.md.

Usage: python tools/k2c4_forward.py --snapshot data/snapshots/<refresh> --newdata data/snapshots/<newdata>
       --usdt data/snapshots/<usdtusd> --log analysis/strategy_factory/ideas/k2c4_forward_20261013/decisions.jsonl
       --out analysis/strategy_factory/ideas/k2c4_forward_20261013/ledger_<date>.json [--start ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402

LOCKBOX_START = "2026-10-14T00:00:00Z"
HOLD = {"K2": 168, "C4": 72}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    for name in ("--snapshot", "--newdata", "--usdt", "--log", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--start", default=LOCKBOX_START)
    args = ap.parse_args()
    cc.SNAP, cc.NEW, cc.USDT_USD = ((ROOT / p).resolve() for p in (args.snapshot, args.newdata, args.usdt))
    last = pd.read_parquet(cc.SNAP / "historical/BTCUSDT_1h.parquet", columns=["timestamp"])["timestamp"].max()
    cc.END = pd.Timestamp(last, tz="UTC") + pd.Timedelta(hours=1)
    import cvd_oi_wf as cv
    import k2c4_core as core
    frames, _ = cc.build()
    data = {}
    for s in cc.SYMBOLS:
        data[s] = cv.extras(frames[s], s)
        data[s]["_index"] = frames[s].index
    start = pd.Timestamp(args.start)
    log = Path(args.log)
    logged = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    keys = {(d["playbook"], d["symbol"], d["time"], d["side"]) for d in logged}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    new = []
    for s, a in data.items():
        for d in core.decisions(a, a["_index"], s):
            key = (d["playbook"], s, str(d["time"]), d["side"])
            if d["time"] >= start and key not in keys:
                new.append(dict(playbook=d["playbook"], symbol=s, time=str(d["time"]), side=d["side"],
                                first_seen_data_through=str(cc.END), code_commit=commit))
                keys.add(key)
    if new:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            for row in sorted(new, key=lambda r: (r["time"], r["playbook"], r["symbol"])):
                fh.write(json.dumps(row) + "\n")
    items = []
    for row in logged + new:
        a = data[row["symbol"]]
        j = a["_index"].get_indexer([pd.Timestamp(row["time"])])[0]
        if j >= 0:
            items.append((dict(playbook=row["playbook"], symbol=row["symbol"], j=int(j), time=a["_index"][j], side=row["side"]), a))
    trades, skipped = core.execute(items, HOLD)
    done = [t for t in trades if t["status"] != "PENDING"]
    ledger = dict(schema_version="k2c4_forward_ledger_v2", lockbox_start=args.start, data_through=str(cc.END), code_commit=commit,
                  logged_decisions=len(logged) + len(new), new_decisions=len(new), skipped_coin_busy=skipped,
                  completed=len(done), pending=len(trades) - len(done),
                  completed_mean_net_bps=round(sum(t["net"] for t in done) / len(done) * 1e4, 1) if done else None,
                  trades=[dict(t, entry_time=str(t["entry_time"]), net_bps=round(t["net"] * 1e4, 1)) for t in trades])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(ledger, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in ledger.items() if k != "trades"}, indent=1))


if __name__ == "__main__":
    main()
