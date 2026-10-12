"""Run every idea of tools/idea_catalog_screen.py through OUR funded engine (not a registered run).

The signals are the catalog's fixed event definitions; everything after the signal is the production
engine (research.execution.economic_backtrader.run_economic_engine on the lean drop-in): shared
10 000 USDT wallet, 1 000 margin x 5 = 5 000 notional per trade, max 3 positions / 1 per symbol,
2% mark stop with the paired delayed 5m stop model, actual timestamped funding cash, 5+5 bps per side,
drawdown halts — the P1 registered economic profile. Entry at the next open, timed exit after H bars.

Windows: A = 2023-09-01 .. 2026-10-08 with real mark 1h/5m; B = 2022-01-01 .. 2023-09-01 has no mark
history locally, so the traded OHLC stands in for the mark there (flagged "mark_proxy").

Usage: python tools/idea_engine_screen.py OUT_DIR [--workers N]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SNAP = ROOT / "data/snapshots/refresh_20261008"
PROFILE = ROOT / "analysis/strategy_factory/ideas/component_search_20261008/p1/economic_profile_p1_v2.json"
SYMBOLS = ("BTC", "ETH", "SOL")
WINDOWS = {"A": ("2023-09-01", "2026-10-08"), "B": ("2022-01-01", "2023-09-01")}
# Measurement profile for fixed-size signals (2026-10-12 fix: the P1 profile's fixed 5 000 USDT legs at a
# 100% gross cap and its 30% drawdown halt stopped 97 of 148 first-pass runs early). Same stop/fill/
# funding/costs; 2 000 notional legs (3 legs = 60% of equity); risk halts off so every signal is measured.
SCREEN_PROFILE = dict(margin_per_trade_usdt=400.0, max_gross_exposure_pct=100.0, max_margin_pct=100.0,
                      max_total_drawdown_pct=100.0, max_daily_drawdown_pct=100.0, max_weekly_drawdown_pct=100.0,
                      max_funding_debit_pct=100.0, max_open_stop_risk_pct=100.0, max_maintenance_utilization_pct=100.0)
_BASE = {}


def _base(window):
    """Per-process market inputs of one window: hourly frames, marks, 5m pairs, funding events."""
    if window in _BASE:
        return _BASE[window]
    import pandas as pd
    start, end = (pd.Timestamp(x, tz="UTC") for x in WINDOWS[window])
    raw, marks, pairs, events = {}, {}, {}, []
    def read(path, cols):
        d = pd.read_parquet(path)
        d.index = pd.to_datetime(d["timestamp"], utc=True)
        return d.sort_index()[cols].astype(float)
    for s in SYMBOLS:
        h = read(SNAP / f"historical/{s}USDT_1h.parquet", ["open", "high", "low", "close", "volume"])
        h = h[(h.index >= start) & (h.index < end)]
        raw[s] = h
        last = h.index[-1] + pd.Timedelta(minutes=55)
        trade5 = read(SNAP / f"historical/{s}USDT_5m.parquet", ["open", "high", "low", "close"]).loc[h.index[0]:last]
        if window == "A":
            marks[s] = read(SNAP / f"futures_context/{s}USDT_mark_price_1h.parquet", ["open", "high", "low", "close"]).reindex(h.index)
            mark5 = read(SNAP / f"futures_context/{s}USDT_mark_price_5m.parquet", ["open", "high", "low", "close"]).loc[h.index[0]:last]
        else:
            marks[s], mark5 = h[["open", "high", "low", "close"]].copy(), trade5.copy()
        pairs[s] = dict(trade=trade5, mark=mark5)
        f = pd.read_parquet(SNAP / f"derived/{s}USDT_funding_mark_filled.parquet")
        f.index = pd.to_datetime(f["timestamp"], utc=True)
        f = f[(f.index >= h.index[0]) & (f.index < h.index[-1] + pd.Timedelta(hours=1))]
        events += [dict(symbol=s, timestamp=t, funding_rate=float(r), mark_price=float(m))
                   for t, r, m in zip(f.index, f["funding_rate"], f["mark_price"]) if math.isfinite(r) and math.isfinite(m) and m > 0]
    _BASE.clear()
    _BASE[window] = (raw, marks, pairs, events)
    return _BASE[window]


def run_set(window, name, side, horizon, signals):
    import pandas as pd
    import numpy as np
    from research.execution.economic_backtrader import run_economic_engine
    raw, marks, pairs, events = _base(window)
    frames = {}
    for s in SYMBOLS:
        frame = raw[s].copy()
        setup = np.zeros(len(frame), dtype=int)
        stamps = pd.DatetimeIndex(signals.get(s, []))
        positions = frame.index.get_indexer(stamps)
        setup[positions[positions >= 0]] = 1
        frame["setup"], frame["oi6"], frame["shock"], frame["context_available"] = setup, 0.0, 0.0, True
        frames[s] = frame
    profile = dict(json.loads(PROFILE.read_text(encoding="utf-8")), **SCREEN_PROFILE)
    engine = run_economic_engine(frames, marks, events, profile, exchange_rules=dict(filters=None, stop_subbars=pairs),
                                 side="LONG" if side == 1 else "SHORT", delay=0, horizon=horizon, extensions=None,
                                 loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.0)
    trades = engine["trades"]
    row = dict(window=window, set=name, side=side, horizon=horizon, mark_proxy=window == "B", trades=len(trades))
    if not trades:
        return row
    bps = np.array([t["net_return_bps"] for t in trades])
    days = pd.DatetimeIndex([pd.Timestamp(t["entry_time"]) for t in trades]).floor("D")
    residual = pd.Series(bps - bps.mean(), index=days).groupby(level=0).sum().to_numpy()
    clusters = len(residual)
    variance = (residual ** 2).sum() / len(bps) ** 2 * clusters / (clusters - 1) if clusters > 2 else 0.0
    wins, losses = bps[bps > 0].sum(), -bps[bps < 0].sum()
    by_year = pd.Series(bps, index=days).groupby(days.year).mean()
    row.update(net_usdt=float(sum(t["net_pnl_usdt"] for t in trades)), mean_net_bps=float(bps.mean()),
               t=float(bps.mean() / math.sqrt(variance)) if variance > 0 else None, pf=float(wins / losses) if losses > 0 else None,
               max_dd_pct=float(max(r["drawdown_pct"] for r in engine["wallet_timeline"])),
               stop_share=float(np.mean([t["exit_reason"] == "PROTECTIVE_MARK_STOP" for t in trades])),
               funding_usdt=float(sum(t["funding_pnl_usdt"] for t in trades)), final_equity_usdt=float(engine["final_equity_usdt"]),
               halted=bool(engine["risk_breaches"]), mean_net_bps_by_year={str(k): round(float(v), 1) for k, v in by_year.items()})
    return row


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    import tools.idea_catalog_screen as ic
    import tools.mechanism_screen_2023 as ms
    ms.START, ms.END = ic.WINDOWS["B"][0], ic.WINDOWS["A"][1]
    prices, funding, metrics, premium = ms.load()
    sets = ic.ideas(ic.features(prices, metrics, premium, funding))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sink_path = out / "idea_engine_runs.jsonl"
    done = set()
    if sink_path.exists():
        done = {(r["window"], r["set"]) for r in map(json.loads, sink_path.read_text(encoding="utf-8").splitlines()) if r}
    tasks = []
    for name, (events, horizon, family, late) in sets.items():
        side = 1 if "_long_" in name else -1
        for window, (start, end) in WINDOWS.items():
            if (window, name) in done or (late and window == "B"):
                continue
            signals = {s: [t.isoformat() for t in e.index if start <= t.strftime("%Y-%m-%d") < end] for s, e in events.items()}
            tasks.append((window, name, side, horizon, signals))
    print(f"{len(sets)} sets, {len(tasks)} engine runs to do", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, sink_path.open("a", encoding="utf-8") as sink:
        futures = {pool.submit(run_set, *task): task[:2] for task in sorted(tasks)}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
            except Exception as exc:
                row = dict(window=futures[future][0], set=futures[future][1], error=f"{type(exc).__name__}: {str(exc)[:240]}")
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(count, row["window"], row["set"], row.get("error") or (row.get("trades"), round(row.get("mean_net_bps") or 0, 1), row.get("t")), flush=True)


if __name__ == "__main__":
    main()
