"""Software smoke run of the P1 draft on the TRAIN window only (2023-09-01 -> 2023-12-01).

Not a trial, not evidence. Evaluation data (>= 2023-12-01) is never loaded.
"""
import collections
import copy
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\ibiş\Desktop\TradeBOTU")
sys.path.insert(0, str(ROOT))
from research.execution.rule_execution import run_raw  # noqa: E402
from research.validation.rule_lifecycle_reference import compare_funded_lifecycle  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261008"
START, END = pd.Timestamp("2023-09-01", tz="UTC"), pd.Timestamp("2023-12-01", tz="UTC")
SIGNAL_END = END - pd.Timedelta(days=13)  # leave runoff for the longest lifecycle (288h) + latency


def table(path):
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        column = next(c for c in ("timestamp", "open_time", "time", "funding_time", "calc_time") if c in frame.columns)
        frame.index = pd.to_datetime(frame[column], utc=True)
    frame.index = frame.index.tz_convert("UTC") if frame.index.tz else frame.index.tz_localize("UTC")
    return frame.sort_index()


program = json.loads((ROOT / "analysis/strategy_factory/ideas/component_search_20261008/p1/portfolio_p1.json").read_text(encoding="utf-8"))
registration = json.loads((ROOT / "analysis/research_protocol/registrations/core_v8_variants_20261008_r1_latency1_retry_v2/registration.json").read_text(encoding="utf-8"))
profile = copy.deepcopy(registration["plan"]["trial_specs"][0]["parameters"]["economic_profile"])
profile.update(schema_version="fixed_margin_mark_stop_cash_funding_v2", symbol_priority=["BTC", "ETH", "SOL"],
               max_positions=3, max_positions_per_symbol=1, max_open_stop_risk_pct=10.,
               initial_equity_usdt=10000., margin_per_trade_usdt=1000., cost_reserve_usdt=10.)
print("profile", {k: v for k, v in profile.items() if k != "symbol_priority"})

raw, clocks, marks, events = {}, {}, {}, []
filled = collections.Counter()
for symbol in ("BTC", "ETH", "SOL"):
    ohlcv = table(SNAP / f"historical/{symbol}USDT_1h.parquet")
    ohlcv = ohlcv.loc[(ohlcv.index >= START) & (ohlcv.index < END), ["open", "high", "low", "close", "volume"]].astype(float)
    raw[symbol] = ohlcv
    clocks[symbol] = pd.Series(ohlcv.index + pd.Timedelta(hours=1), index=ohlcv.index)
    mark = table(SNAP / f"futures_context/{symbol}USDT_mark_price_1h.parquet")
    marks[symbol] = mark.loc[(mark.index >= START) & (mark.index < END), ["open", "high", "low", "close"]].astype(float)
    funding = table(SNAP / f"futures_context/{symbol}USDT_funding.parquet")
    for stamp, row in funding.loc[(funding.index >= START) & (funding.index < END)].iterrows():
        price = row.mark_price
        if pd.isna(price):  # missing before 2023-10-31: settlement-hour 1h mark open
            price = mark.loc[stamp.floor("h"), "open"]
            filled[symbol] += 1
        events.append(dict(symbol=symbol, timestamp=stamp.isoformat(), funding_rate=float(row.funding_rate), mark_price=float(price)))
    assert marks[symbol].index.equals(raw[symbol].index), symbol

print("funding mark filled from 1h mark open", dict(filled))
started = time.time()
result, compiled, _ = run_raw(program, raw, clocks, marks, copy.deepcopy(events), profile, signal_end=SIGNAL_END)
print("engine seconds", round(time.time() - started, 1))
compared = compare_funded_lifecycle(program, raw, clocks, result, profile, marks=marks)
print("oracle mismatches", compared["mismatches"], {k: v for k, v in compared.items() if k.startswith("compared_")})
trades = result["trades"]
by = collections.defaultdict(list)
for row in trades:
    by[row["component_id"]].append(row)
for owner, rows in sorted(by.items()):
    print(owner, "trades", len(rows), "symbols", dict(collections.Counter(r["symbol"] for r in rows)),
          "exits", dict(collections.Counter(r["exit_reason"] for r in rows)),
          "maker", sum(bool(r.get("maker_entry")) for r in rows),
          "bars_held", sorted(r["bars_held"] for r in rows))
reasons = collections.Counter(e.get("reason") for e in result["events"] if e.get("reason"))
print("event reasons", dict(reasons.most_common(12)))
print("unfinished", {k: len(v) if hasattr(v, "__len__") else v for k, v in result["unfinished"].items()})
print("broker_cash_match", result.get("broker_cash_match"))
for key, value in compared.items():
    if not key.startswith("compared_") and key != "mismatches":
        print("ORACLE", key, json.dumps(value, default=str)[:1500])
for row in trades:
    print("TRADE", {k: row.get(k) for k in ("component_id", "symbol", "side", "signal_time", "entry_time", "exit_time", "exit_reason", "bars_held", "entry_price", "stop_price", "quantity", "net_pnl_usdt", "maker_limit_price")})
print("EXIT_DECISIONS", len(result.get("signal_exit_decisions", [])), collections.Counter((e["symbol"], e["status"]) for e in result.get("signal_exit_decisions", [])))
