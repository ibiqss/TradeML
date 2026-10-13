"""Equal-weight basket forward lockbox ledger (append-only daily decisions): CROWD_MA200 + TOP_FOLLOW + TREND_LONG.

Legs (daily decision at the 00:00 UTC known time, held 24h, 10 bps per side on weight changes, actual funding):
- CROWD_MA200: tools/crowd_forward.decisions (crowd contrarian with the 200-day SMA side filter; +-1/3 of equity per coin).
- TOP_FOLLOW: 24h mean of the top-trader POSITION long/short z (`toptrader_z`) > 1.5 -> long, < -1.5 -> short; +-1/3 per coin.
- TREND_LONG: long-only TSMOM on closes known at 00:00: score = mean sign of 7/14/28/56-day returns, weight = max(score, 0) x
  min(0.15 / (30-day EWMA daily vol x sqrt 365), 2), a third of equity per coin.
Basket EW = (A + B + C) / 3 of the three legs' daily returns; EW_x2 = 2 x EW (about the risk of CROWD_MA200 alone).
Every run appends decisions at or after the lockbox start not yet logged; logged lines are never rewritten; the ledger is
computed from the log only. Plan: analysis/strategy_factory/ideas/basket_forward_20261014/FORWARD_PLAN.md.

Usage: python tools/basket_forward.py --snapshot ... --newdata ... --usdt ... --log <decisions.jsonl> --out <ledger.json>
       [--start 2026-10-14T00:00:00Z]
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
import crowd_forward as cf  # noqa: E402

LOCKBOX_START = "2026-10-14T00:00:00Z"
COST = 0.001
LEGS = ("CROWD_MA200", "TOP_FOLLOW", "TREND_LONG")


def leg_weights(f):
    at = f.index.hour == 0
    a = cf.decisions(f)["CROWD_MA200"] / 3
    x = f["toptrader_z"].rolling(24, min_periods=12).mean()
    b = pd.Series(np.where(x > 1.5, 1.0, np.where(x < -1.5, -1.0, 0.0)), index=f.index).where(x.notna(), 0.0)[at] / 3
    daily = f["close"][at]
    score = sum(np.sign(daily / daily.shift(L) - 1) for L in (7, 14, 28, 56)) / 4
    vol = daily.pct_change().ewm(span=30, min_periods=30).std() * math.sqrt(365)
    c = (score.clip(lower=0) * (0.15 / vol).clip(upper=2.0)).fillna(0.0) / 3
    return pd.DataFrame(dict(CROWD_MA200=a, TOP_FOLLOW=b, TREND_LONG=c))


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
        w = leg_weights(frames[s])
        for t, row in w[w.index >= start].iterrows():
            if (s, str(t)) not in keys:
                new.append(dict(symbol=s, time=str(t), **{k: round(float(row[k]), 6) for k in LEGS},
                                first_seen_data_through=str(cc.END), code_commit=commit))
    if new:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            for row in sorted(new, key=lambda r: (r["time"], r["symbol"])):
                fh.write(json.dumps(row) + "\n")
    rows = sorted(logged + new, key=lambda r: (r["symbol"], r["time"]))
    daily = {k: {} for k in LEGS}
    pending, prev = 0, {(s, k): 0.0 for s in cc.SYMBOLS for k in LEGS}
    for r in rows:
        f = frames[r["symbol"]]
        j = f.index.get_indexer([pd.Timestamp(r["time"])])[0]
        if j < 0:
            continue
        if not (j + 24 < len(f) and math.isfinite(f["close"].iloc[j + 24])):
            pending += 1
            continue
        move = f["close"].iloc[j + 24] / f["close"].iloc[j] - 1
        fund = float(np.nansum(f["fund_hourly"].iloc[j + 1:j + 25]))
        for k in LEGS:
            w = r[k]
            net = w * move - w * fund - abs(w - prev[(r["symbol"], k)]) * COST
            prev[(r["symbol"], k)] = w
            daily[k][r["time"]] = daily[k].get(r["time"], 0.0) + net
    legs = pd.DataFrame(daily).fillna(0.0).sort_index()
    summary = {}
    if len(legs):
        legs["EW"] = legs[list(LEGS)].mean(axis=1)
        legs["EW_x2"] = 2 * legs["EW"]
        for k in legs.columns:
            eq = (1 + legs[k]).cumprod()
            summary[k] = dict(days=len(legs), total_pct=round(float((eq.iloc[-1] - 1) * 100), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2))
    out = dict(schema_version="basket_forward_ledger_v1", lockbox_start=args.start, data_through=str(cc.END), code_commit=commit,
               logged_decisions=len(rows), new_decisions=len(new), pending=pending, summary=summary,
               latest={s: next((r for r in reversed(rows) if r["symbol"] == s), None) for s in cc.SYMBOLS},
               daily={k: {t: round(v, 6) for t, v in legs[k].items()} for k in legs.columns} if len(legs) else {})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "daily"}, indent=1, default=str))


if __name__ == "__main__":
    main()
