"""Crowd-contrarian forward lockbox ledger (append-only daily decisions).

Primary rule (CROWD_MA200): z = 24h mean of the 90-day z-score of Binance global account long/short ratio
(`global_ls_z`, tools/combo_context_study.py); at each 00:00 UTC known time: z > 0.5 -> short, z < -0.5 -> long, else flat;
the side is taken at full size when it agrees with the coin's position against its 200-day SMA of daily closes (closes known
at 00:00, at least 60 days), at half size when it goes against it. Each coin is +-1/3 of equity at full size, held 24h,
10 bps per side on weight changes, actual funding. Reference rule CROWD_P1 = the same without the SMA filter.

Every run appends decisions at or after the lockbox start that are not yet logged (stamped with the data end at which they
were first seen); logged lines are never rewritten. The ledger is computed from the log only; a decision whose 24h is not
covered by the data is PENDING. Plan: analysis/strategy_factory/ideas/crowd_forward_20261014/FORWARD_PLAN.md.

Usage: python tools/crowd_forward.py --snapshot data/snapshots/<refresh> --newdata data/snapshots/<newdata>
       --usdt data/snapshots/<usdtusd> --log <decisions.jsonl> --out <ledger.json> [--start 2026-10-14T00:00:00Z]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402

LOCKBOX_START = "2026-10-14T00:00:00Z"
COST = 0.001


def decisions(f):
    c = f["close"]
    z = f["global_ls_z"].rolling(24, min_periods=12).mean()
    side = pd.Series(np.where(z > .5, -1.0, np.where(z < -.5, 1.0, 0.0)), index=f.index).where(z.notna(), 0.0)
    daily = c[c.index.hour == 0]
    regime = np.sign(daily - daily.rolling(200, min_periods=60).mean()).reindex(f.index).ffill()
    weight = np.where(side == 0, 0.0, np.where(side * regime > 0, 1.0, 0.5))
    at = f.index.hour == 0
    return pd.DataFrame(dict(z24=z, side=side, sma_regime=regime, CROWD_MA200=side * weight, CROWD_P1=side), index=f.index)[at]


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
    frames, _ = cc.build()
    start = pd.Timestamp(args.start)
    log = Path(args.log)
    logged = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    keys = {(d["symbol"], d["time"]) for d in logged}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    new = []
    for s in cc.SYMBOLS:
        dec = decisions(frames[s])
        for t, row in dec[dec.index >= start].iterrows():
            if (s, str(t)) in keys or not math.isfinite(row["z24"]):
                continue
            new.append(dict(symbol=s, time=str(t), z24=round(float(row["z24"]), 4), side=float(row["side"]),
                            sma_regime=None if not math.isfinite(row["sma_regime"]) else float(row["sma_regime"]),
                            CROWD_MA200=float(row["CROWD_MA200"]), CROWD_P1=float(row["CROWD_P1"]),
                            first_seen_data_through=str(cc.END), code_commit=commit))
    if new:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            for row in sorted(new, key=lambda r: (r["time"], r["symbol"])):
                fh.write(json.dumps(row) + "\n")
    rows = sorted(logged + new, key=lambda r: (r["symbol"], r["time"]))
    ledger = {"CROWD_MA200": [], "CROWD_P1": []}
    prev = {(s, k): 0.0 for s in cc.SYMBOLS for k in ledger}
    for r in rows:
        f = frames[r["symbol"]]
        t = pd.Timestamp(r["time"])
        j = f.index.get_indexer([t])[0]
        if j < 0:
            continue
        done = j + 24 < len(f) and math.isfinite(f["close"].iloc[j + 24])
        k = min(j + 24, len(f) - 1)
        move = f["close"].iloc[k] / f["close"].iloc[j] - 1
        fund = float(np.nansum(f["fund_hourly"].iloc[j + 1:k + 1]))
        for name in ledger:
            w = r[name] / 3
            net = w * move - w * fund - abs(w - prev[(r["symbol"], name)]) * COST
            prev[(r["symbol"], name)] = w
            ledger[name].append(dict(symbol=r["symbol"], time=r["time"], weight=round(w, 4), status="DONE" if done else "PENDING", net_pct=round(net * 100, 4)))
    summary = {}
    for name, items in ledger.items():
        done = [x for x in items if x["status"] == "DONE"]
        daily = pd.Series([x["net_pct"] / 100 for x in done], index=[x["time"] for x in done]).groupby(level=0).sum()
        eq = (1 + daily).cumprod()
        summary[name] = dict(days=len(daily), total_pct=round(float((eq.iloc[-1] - 1) * 100), 2) if len(eq) else 0.0,
                             max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2) if len(eq) else 0.0,
                             pending=sum(x["status"] == "PENDING" for x in items))
    out = dict(schema_version="crowd_forward_ledger_v1", lockbox_start=args.start, data_through=str(cc.END), code_commit=commit,
               logged_decisions=len(rows), new_decisions=len(new), summary=summary,
               latest={s: next((r for r in reversed(rows) if r["symbol"] == s), None) for s in cc.SYMBOLS}, ledger=ledger)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "ledger"}, indent=1, default=str))


if __name__ == "__main__":
    main()
