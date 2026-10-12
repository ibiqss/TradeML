"""K2 (SHORT, 168h) and C4 (two-sided, 72h) entries through the funded engine (run_economic_engine).

The engine has no per-entry structural stop outside the registered lifecycle contract, so the profile's fixed mark
stop is set to (a) the median structural stop distance of the TRAIN-period entries, (b) the profile's 2% and (c) a wide
10% catastrophe stop. Each side runs in its own 10 000 USDT wallet (the engine's fixed-side mode); 400 x 5 = 2 000 USDT
notional per trade, 5+5 bps, actual funding, 5m mark stop model. Exploration only, not evidence.

Usage: python tools/k2_c4_engine_run.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import exit_policy_study as ep  # noqa: E402
import idea_engine_screen as ies  # noqa: E402

SPLIT = pd.Timestamp("2024-07-01", tz="UTC")
HOLD = {"K2": 168, "C4": 72}


def run(window, name, side, horizon, signals, stop_fraction):
    from research.execution.economic_backtrader import run_economic_engine
    raw, marks, pairs, events = ies._base(window)
    frames = {}
    for s in ies.SYMBOLS:
        frame = raw[s].copy()
        setup = np.zeros(len(frame), dtype=int)
        pos = frame.index.get_indexer(pd.DatetimeIndex(signals.get(s, [])))
        setup[pos[pos >= 0]] = 1
        frame["setup"], frame["oi6"], frame["shock"], frame["context_available"] = setup, 0.0, 0.0, True
        frames[s] = frame
    profile = dict(json.loads(ies.PROFILE.read_text(encoding="utf-8")), **ies.SCREEN_PROFILE, stop_fraction=stop_fraction)
    eng = run_economic_engine(frames, marks, events, profile, exchange_rules=dict(filters=None, stop_subbars=pairs),
                              side="LONG" if side == 1 else "SHORT", delay=0, horizon=horizon, extensions=None,
                              loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.0)
    tr = eng["trades"]
    out = dict(window=window, set=name, stop_fraction=stop_fraction, trades=len(tr), net_usdt=0.0)
    if tr:
        bps = np.array([t["net_return_bps"] for t in tr])
        out.update(net_usdt=round(float(sum(t["net_pnl_usdt"] for t in tr)), 1), mean_net_bps=round(float(bps.mean()), 1),
                   win_rate=round(float((bps > 0).mean()), 3), max_dd_pct=round(float(max(r["drawdown_pct"] for r in eng["wallet_timeline"])), 2),
                   stop_share=round(float(np.mean([t["exit_reason"] == "PROTECTIVE_MARK_STOP" for t in tr])), 3),
                   funding_usdt=round(float(sum(t["funding_pnl_usdt"] for t in tr)), 1),
                   mean_notional_usdt=round(float(np.mean([abs(t.get("notional_usdt", t.get("entry_notional_usdt", 0)) or 0) for t in tr])), 1),
                   by_year={str(y): round(float(sum(t["net_pnl_usdt"] for t in tr if pd.Timestamp(t["entry_time"]).year == y)), 1)
                            for y in sorted({pd.Timestamp(t["entry_time"]).year for t in tr})})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    ents = ep.entries()
    rows, medians = [], {}
    for name, items in ents.items():
        dist = [abs(a["close"][e] / (a["low24"][e] if side > 0 else a["high24"][e]) - 1) for s, a, e, side, t in items if t < SPLIT]
        medians[name] = round(float(np.median(dist)), 4)
        print(name, "eğitim yapısal stop mesafesi medyan", medians[name], "çeyrekler", np.round(np.quantile(dist, [.25, .75]), 4), flush=True)
        for side in sorted({int(side) for *_, side, _t in items}):
            for window, (start, end) in ies.WINDOWS.items():
                sig = {s: [(t - pd.Timedelta(hours=1)).isoformat() for s2, a, e, sd, t in items if s2 == s and int(sd) == side and start <= t.strftime("%Y-%m-%d") < end]
                       for s in ies.SYMBOLS}
                for sf in (medians[name], 0.02, 0.10):
                    r = run(window, f"{name}_{'LONG' if side == 1 else 'SHORT'}", side, HOLD[name], sig, sf)
                    rows.append(r)
                    print(json.dumps(r, ensure_ascii=False), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "k2_c4_engine.json").write_text(json.dumps(dict(status="EXPLORATION_ONLY_NOT_EVIDENCE", train_median_stop=medians, runs=rows), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
