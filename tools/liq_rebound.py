"""Rebound after large liquidations (Binance COIN-M labels as proxy), traded on USD-M perps with 5m execution.

Plan: analysis/strategy_factory/ideas/liq_volclock_20261015/PLAN.md part A (commit bb5344d4), written before results.
Usage: python tools/liq_rebound.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SNAP = ROOT / "data/snapshots/refresh_20261014"
LABELS = ROOT / "data/liquidation_labels"
COINS = ("BTC", "ETH", "SOL")
HOLDS = (4, 24, 72)
ENTRIES = ("E0", "E1", "E2")
TAKER, MAKER = 0.001, 0.0002
FIVE = pd.Timedelta(minutes=5)
SEED = 20261015
DRAWS = 2000


def utc(x):
    t = pd.to_datetime(x)
    return t.dt.tz_localize("UTC") if getattr(t.dt, "tz", None) is None else t.dt.tz_convert("UTC")


def load(s):
    p = pd.read_parquet(SNAP / f"historical/{s}USDT_5m.parquet", columns=["timestamp", "open", "low", "high", "close"])
    p.index = utc(p["timestamp"])
    p = p[~p.index.duplicated(keep="last")].sort_index()
    f = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet", columns=["timestamp", "funding_rate"])
    fr = pd.Series(f["funding_rate"].astype(float).to_numpy(), index=utc(f["timestamp"]).dt.ceil("5min")).groupby(level=0).sum()
    fund = fr.reindex(p.index + FIVE).fillna(0.0).to_numpy()  # settlement at the close of bar i
    lab = pd.read_parquet(LABELS / f"{s}USD_PERP_liquidations_1h.parquet")
    lab.index = utc(lab["timestamp"])
    grid = pd.date_range(lab.index.min(), lab.index.max(), freq="h")
    liq = lab[["long_liquidation_usd", "short_liquidation_usd"]].astype(float).groupby(level=0).sum().reindex(grid).fillna(0.0)
    return p, np.cumsum(fund), liq


def zscore(x):
    m = x.shift(1).rolling(720, min_periods=168).mean()
    sd = x.shift(1).rolling(720, min_periods=168).std()
    return (x - m) / sd


def events(z):
    out, last = [], None
    for t, v in z.items():
        if np.isfinite(v) and v > 3 and (last is None or t >= last + pd.Timedelta(hours=24)):
            out.append(t)
            last = t
    return out


class Trader:
    def __init__(self, p, fcum):
        self.idx = p.index
        self.open, self.low, self.high, self.close = (p[c].to_numpy(dtype=float) for c in ("open", "low", "high", "close"))
        self.fcum = fcum

    def pos(self, t):
        i = self.idx.searchsorted(t)
        return i if i < len(self.idx) and self.idx[i] == t else None

    def trade(self, t0, entry, hold, side):
        """t0 = event hour close. Returns net return or None (no trade / missing data)."""
        i0 = self.pos(t0)
        if i0 is None or i0 < 1:
            return None
        if entry == "E0":
            ie, px, ce = i0, self.open[i0], TAKER
        elif entry == "E1":
            ie = i0 + 12
            if ie >= len(self.open):
                return None
            px, ce = self.open[ie], TAKER
        else:
            lim = self.close[i0 - 1] * (1 - 0.005 * side)
            seg_end = min(i0 + 72, len(self.low))
            if side > 0:
                hit = np.flatnonzero(self.low[i0:seg_end] < lim * (1 - 1e-4))
            else:
                hit = np.flatnonzero(self.high[i0:seg_end] > lim * (1 + 1e-4))
            if not len(hit):
                return None
            ie, px, ce = i0 + int(hit[0]), lim, MAKER
        ix = ie + hold * 12
        if ix >= len(self.open):
            return None
        fund = self.fcum[ix - 1] - (self.fcum[ie - 1] if ie > 0 else 0.0)
        return side * (self.open[ix] / px - 1) - ce - TAKER - side * fund


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    res = dict(schema_version="liq_rebound_v1", plan_commit="bb5344d4", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", sides={})
    for side_name, col, side in (("LONG_after_long_liq", "long_liquidation_usd", 1), ("SHORT_after_short_liq", "short_liquidation_usd", -1)):
        ev_all, pools = [], {}
        traders = {}
        for s in COINS:
            p, fcum, liq = load(s)
            traders[s] = Trader(p, fcum)
            z = zscore(liq[col])
            for t in events(z):
                ev_all.append((s, t + pd.Timedelta(hours=1)))
            hours = liq.index + pd.Timedelta(hours=1)
            for m, g in pd.Series(hours, index=hours).groupby(hours.to_period("M")):
                pools[(s, str(m))] = list(g)
        cells = {}
        for entry in ENTRIES:
            for hold in HOLDS:
                vals, days, coins = [], [], []
                for s, t0 in ev_all:
                    r = traders[s].trade(t0, entry, hold, side)
                    if r is not None:
                        vals.append(r)
                        days.append(t0.floor("D"))
                        coins.append(s)
                vals = np.array(vals)
                if len(vals) < 5:
                    cells[f"{entry}|{hold}h"] = dict(events=len(ev_all), trades=int(len(vals)))
                    continue
                dfv = pd.Series(vals, index=days).groupby(level=0).mean()
                t_cl = float(dfv.mean() / dfv.std(ddof=1) * math.sqrt(len(dfv))) if len(dfv) > 2 else None
                # matched null: random hours from the same coin and calendar month, same rule
                cache = {}
                null = np.empty(DRAWS)
                for k in range(DRAWS):
                    acc = []
                    for s, t0 in ev_all:
                        pool = pools[(s, str(t0.to_period("M")))]
                        tr = pool[rng.integers(len(pool))]
                        key = (s, tr)
                        if key not in cache:
                            cache[key] = traders[s].trade(tr, entry, hold, side)
                        if cache[key] is not None:
                            acc.append(cache[key])
                    null[k] = np.mean(acc) if acc else np.nan
                mean = float(vals.mean())
                p_null = float(np.nanmean(null >= mean))
                cells[f"{entry}|{hold}h"] = dict(events=len(ev_all), trades=int(len(vals)), mean_net_bps=round(mean * 1e4, 1),
                                                 median_net_bps=round(float(np.median(vals)) * 1e4, 1), hit=round(float((vals > 0).mean()), 3),
                                                 day_cluster_t=round(t_cl, 2) if t_cl is not None else None,
                                                 null_mean_bps=round(float(np.nanmean(null)) * 1e4, 1), p_null=round(p_null, 4),
                                                 by_coin={c: round(float(vals[np.array(coins) == c].mean()) * 1e4, 1) for c in COINS if c in coins})
                print(f"{side_name:22s} {entry}|{hold:2d}h events {len(ev_all)} trades {len(vals)} mean {mean * 1e4:7.1f} bps med {np.median(vals) * 1e4:7.1f} hit {(vals > 0).mean():.2f} "
                      f"t {t_cl} | null {np.nanmean(null) * 1e4:7.1f} p {p_null:.3f}", flush=True)
        ps = sorted([(k, v["p_null"]) for k, v in cells.items() if "p_null" in v], key=lambda x: x[1])
        m = len(ps)
        run = 0.0
        for i, (k, p) in enumerate(ps):
            run = max(run, min(1.0, (m - i) * p))
            cells[k]["p_holm"] = round(run, 4)
            cells[k]["promising"] = bool(cells[k]["trades"] >= 30 and cells[k]["mean_net_bps"] > 0 and run <= 0.10)
        res["sides"][side_name] = dict(events=len(ev_all), events_by_coin={c: sum(e[0] == c for e in ev_all) for c in COINS}, cells=cells)
    out.mkdir(parents=True, exist_ok=True)
    (out / "liq_rebound.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for sd, v in res["sides"].items():
        print(sd, "events", v["events_by_coin"], "promising", [k for k, c in v["cells"].items() if c.get("promising")])


if __name__ == "__main__":
    main()
