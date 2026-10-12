"""Review the server's raw paper observation of the three frozen reference strategies (read-only, local copy).

Input: analysis/input/server_runtime_lean_<date>.sqlite3 (runtime store without candle input snapshots, pulled from
/var/lib/tradebot/reference-shadow/worker/runtime.sqlite3 via a read-only SQLite backup). Reports per-candidate net
results of the cost-reconciled paper trades and the execution gap of observed-quote fills against the Binance 1h bar
open the backtest uses (entry/exit slippage in bps, + = adverse) and the decision-to-fill latency.

Usage: python tools/server_shadow_review.py RUNTIME_SQLITE OUT_JSON
"""
from __future__ import annotations

import collections
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261011/historical"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    events = [json.loads(r[0])["event"] for r in con.execute("select payload_json from runtime_events where event_type='research_paper_cost_reconciled'")]
    df = pd.DataFrame(events)
    opens = {}
    for s in df["symbol"].str.replace("/", "").unique():
        h = pd.read_parquet(SNAP / f"{s}_1h.parquet", columns=["timestamp", "open"])
        opens[s] = pd.Series(h["open"].to_numpy(), index=pd.to_datetime(h["timestamp"], utc=True))
    def slip(row, price_col, time_col, sign):
        o = opens[row["symbol"].replace("/", "")].get(pd.Timestamp(row[time_col]))
        return None if o is None or pd.isna(o) else sign * (-1 if row["side"] == "SHORT" else 1) * (row[price_col] / o - 1) * 1e4
    df["entry_slip_bps"] = df.apply(lambda r: slip(r, "entry_price", "planned_entry_time", 1), axis=1)
    df["exit_slip_bps"] = df.apply(lambda r: slip(r, "exit_price", "planned_exit_time", -1), axis=1)
    df["latency_s"] = (pd.to_datetime(df["entry_time"]) - pd.to_datetime(df["planned_entry_time"])).dt.total_seconds()
    per = {cand: dict(trades=len(g), net_bps=round(float(g["net_return_bps"].mean()), 1), win_rate=round(float((g["net_return_bps"] > 0).mean()), 3),
                      net_usdt_per_100=round(float(g["net_pnl_usdt"].sum()), 2))
           for cand, g in df.groupby("candidate_id")}
    ignored = collections.Counter(json.loads(r[0])["event"].get("reason") for r in con.execute(
        "select payload_json from runtime_events where event_type='research_paper_signal_ignored'"))
    out = dict(period=[df["entry_time"].min(), df["exit_time"].max()], trades=len(df), total_net_usdt_per_100=round(float(df["net_pnl_usdt"].sum()), 2),
               per_candidate=per,
               execution=dict(entry_slip_bps=df["entry_slip_bps"].describe().round(2).to_dict(), exit_slip_bps=df["exit_slip_bps"].describe().round(2).to_dict(),
                              latency_s=df["latency_s"].describe().round(1).to_dict(), notional_usdt=float(df["fixed_reference_notional_usdt"].iloc[0])),
               ignored_signals=dict(ignored))
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
