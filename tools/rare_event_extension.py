"""Phase 5 extension: event ledgers and cluster statistics for compression breakout and forced-selling rebound
(frozen rules; previously inspected periods, historical diagnostics only).

Usage: python tools/rare_event_extension.py OUT_DIR
Rules are imported unchanged from tools/compression_breakout.py (chosen point N 20, compression on, trail 3 ATR,
OI confirmation on) and tools/delay_profile_screen.py (forced_selling_rebound_long_h72), whose window is widened to
2022-03-01 -> 2026-10-08 (BTC/ETH funding before 2023-08 is unavailable there and counted as 0).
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
import alpha_validation as av  # noqa: E402

SEED = 20261014


def compression(rng):
    import compression_breakout as cbk
    data = cbk.load()
    _, trades, _ = cbk.simulate(data, N=20, comp=True, m=3.0, conf=True)
    ev = pd.DataFrame(trades)
    ev["gross"] = ev["ret"] + 2 * cbk.COST
    ev["net"] = ev["ret"]
    ev = ev[ev["entry_time"] >= av.FULL[0]].sort_values("entry_time").reset_index(drop=True)
    ev["hold_days"] = (ev["exit_time"] - ev["entry_time"]).dt.days.clip(lower=1)
    pools = {}
    for s, d in data.items():
        ctx = (d["comp_ratio"] <= .85) & (d["oi3"] > 0)
        for hk, hw in av.HALVES.items():
            pools[(s, hk)] = np.flatnonzero(ctx.to_numpy() & (d.index >= hw[0]) & (d.index < hw[1]))
    means = np.empty(1000)
    for k in range(1000):
        nets = []
        for _, r in ev.iterrows():
            d = data[r.symbol]
            pool = pools[(r.symbol, av.half_of(r.entry_time))]
            pool = pool[pool + r.hold_days < len(d)]
            if len(pool) == 0:
                continue
            j = rng.choice(pool)
            c = d["close"].to_numpy()
            nets.append(r.side * (c[j + r.hold_days] / c[j] - 1) - 2 * cbk.COST)
        means[k] = np.mean(nets)
    return ev, means, "same coin and half, compression and OI filters true, random day, same side and holding days (close to close)"


def forced_selling(rng):
    import tools.mechanism_screen_2023 as screen
    import delay_profile_screen as dp
    screen.START, screen.END = "2022-03-01", "2026-10-08"
    dp.START, dp.END = screen.START, screen.END
    prices, funding, metrics, _ = screen.load()
    data = dp._arrays(prices, funding)
    events, horizon, _ = dp.candidates(prices, metrics)["forced_selling_rebound_long_h72"]
    rows, pools = [], {}
    for s, series in events.items():
        arr = data[s]
        stamps = [t for t in screen.decluster(sorted(series[series != 0].index), horizon) if arr["window"][arr["index"].get_loc(t)]]
        pos = arr["index"].get_indexer(pd.DatetimeIndex(stamps))
        gross, entries = dp._returns(arr, pos, 1, horizon, 0)
        for g, e in zip(gross, entries):
            rows.append(dict(symbol=s, side=1, entry_time=e, exit_time=e + pd.Timedelta(hours=horizon), gross=g / 1e4, net=(g - dp.COST_BPS) / 1e4))
        r24 = prices[s]["close"].pct_change(24)
        zr = r24 / r24.rolling(720, min_periods=360).std()
        ok = (zr <= -1).fillna(False).to_numpy() & arr["window"]
        for hk, hw in av.HALVES.items():
            pools[(s, hk)] = np.flatnonzero(ok & (arr["index"] >= hw[0]) & (arr["index"] < hw[1]) & (np.arange(len(ok)) + horizon + 2 < len(ok)))
    ev = pd.DataFrame(rows).sort_values("entry_time").reset_index(drop=True)
    groups = ev.groupby([ev.symbol, ev.entry_time.map(av.half_of)]).size()
    means = np.empty(1000)
    for k in range(1000):
        vals = []
        for (s, hk), cnt in groups.items():
            pool = pools[(s, hk)]
            pick = rng.choice(pool, size=cnt, replace=len(pool) < cnt)
            g, _ = dp._returns(data[s], pick, 1, horizon, 0)
            vals.extend(((g - dp.COST_BPS) / 1e4).tolist())
        means[k] = np.mean(vals)
    return ev, means, "same coin and half, 24h price drop > 1 sigma (sell-off regime, without the OI-flush condition), random hour, 72h long"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    res = dict(schema_version="rare_event_extension_v1", status="HISTORICAL_DIAGNOSTIC_NOT_NEW_OOS", candidates={})
    ledgers = []
    for name, fn in (("compression_breakout_N20", compression), ("forced_selling_rebound_long_72h", forced_selling)):
        ev, null, desc = fn(rng)
        rep = av.event_report(ev, null, rng)
        rep["null_definition"] = desc
        res["candidates"][name] = rep
        ledgers.append(ev.assign(candidate=name, cluster=av.clusters(ev)))
        print(name, json.dumps(rep, default=str), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rare_event_extension.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.concat(ledgers, ignore_index=True).to_csv(out / "rare_event_extension_ledger.csv", index=False)


if __name__ == "__main__":
    main()
