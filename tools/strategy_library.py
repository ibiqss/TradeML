"""Build the strategy library: daily net return streams for the rotation study.

Plan: analysis/strategy_factory/ideas/strategy_rotation_20261013/PLAN.md (commit 357f719a). Each column is one strategy,
BTC/ETH/SOL equal weight, net of 20 bps round trip and funding. Exploration only, not evidence.

Usage: python tools/strategy_library.py OUT_PARQUET
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import indicator_sweep as ind  # noqa: E402
import regime_matrix_study as rm  # noqa: E402

DAYS = pd.date_range("2022-01-01", "2026-10-10", freq="D", tz="UTC")


def indicator_streams():
    acc = {}
    for s in ind.SYMBOLS:
        hourly, rate = ind.load(s)
        ret = hourly["close"].pct_change().fillna(0.0)
        fund_next = pd.Series(rate.reindex(hourly.index + pd.Timedelta(hours=1)).fillna(0.0).to_numpy(), index=hourly.index)
        for tf, delta in ind.TIMEFRAMES.items():
            b = ind.bars(hourly, tf)
            for name, pos in ind.rules(b).items():
                known = pd.Series(pos.to_numpy(), index=pos.index + delta)
                hpos = known.reindex(hourly.index, method="ffill").fillna(0.0)
                legs = {"LONG": ind.leg_pnl(hpos.clip(lower=0), ret, fund_next), "SHORT": ind.leg_pnl(hpos.clip(upper=0), ret, fund_next)}
                legs["LS"] = legs["LONG"] + legs["SHORT"]
                for leg, pnl in legs.items():
                    daily = pnl.resample("1D").sum()
                    daily.index = daily.index.tz_convert("UTC") if daily.index.tz is not None else daily.index.tz_localize("UTC")
                    acc.setdefault(f"IND_{name}_{tf}_{leg}", []).append(daily.reindex(DAYS).fillna(0.0))
        print("indicators", s, flush=True)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def daily_streams():
    perp, spot, funding, index = rm.load()
    out = {}
    per = {}
    for s in rm.SYMBOLS:
        c = perp[s]
        score = sum(np.sign(c / c.shift(L) - 1) for L in (7, 14, 28, 56)) / 4
        arch = rm.archetype_returns(perp[s], spot[s], funding[s], score)
        for name in ("TREND", "TREND_LONG", "MEAN_REV", "BREAKOUT", "CARRY"):
            per.setdefault(f"ARCH_{name}", []).append(arch[name])
        r = c.pct_change()
        scale = (rm.TARGET_VOL / (r.ewm(span=30, min_periods=30).std() * math.sqrt(365))).clip(upper=rm.MAX_LEV)
        for L in (7, 14, 28, 56):
            sig = np.sign(c / c.shift(L) - 1)
            for mode, w in (("LS", sig), ("LONG", sig.clip(lower=0)), ("SHORT", sig.clip(upper=0))):
                held = (w * scale).fillna(0.0).shift(1)
                per.setdefault(f"TSMOM_{L}d_{mode}", []).append((held * r - held.diff().abs() * rm.COST - held * funding[s]).fillna(0.0))
    for k, v in per.items():
        out[k] = (sum(v) / len(v)).reindex(DAYS).fillna(0.0)
    return out


def k2c4_streams():
    import k2c4_core as core
    import k2c4_reeval as rev
    rev.F = 1.0 / 3  # one coin's position is a third of the book
    data = rev.load()
    decs = {s: core.decisions(a, a["_index"], s) for s, a in data.items()}
    out = {}
    for name, use, hold in (("K2_72h", ("K2",), {"K2": 72, "C4": 72}), ("K2_168h", ("K2",), {"K2": 168, "C4": 72}), ("C4_72h", ("C4",), {"K2": 72, "C4": 72})):
        items = [(d, data[s]) for s, v in decs.items() for d in v if d["playbook"] in use]
        trades, _ = core.execute(items, hold)
        done = [t for t in trades if t["status"] != "PENDING"]
        out[f"PB_{name}"] = rev.daily_mtm(done, data).reindex(DAYS).fillna(0.0)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cols = {}
    cols.update(daily_streams())
    print("daily streams", len(cols), flush=True)
    cols.update(k2c4_streams())
    print("k2c4 streams", flush=True)
    cols.update(indicator_streams())
    lib = pd.DataFrame(cols, index=DAYS).fillna(0.0)
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    lib.to_parquet(sys.argv[1])
    print("library", lib.shape, flush=True)


if __name__ == "__main__":
    main()
