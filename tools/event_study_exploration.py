"""Cheap EXPLORATION screen over five mechanism families (not a registered run).

Purpose: decide which few hypotheses deserve a preregistered v2 experiment.
Exploration uses ONLY an exploration window (default 2021-01-01..2023-08-31)
and drops events whose exit would fall after it, so the confirmation window
(2023-09 onward) stays unseen by this screen. Every hypothesis below is fixed in
code before running and all of them are reported and FDR-corrected together.

Clock: an event is a signal on hourly bar t (known at its close), entry at the
open of bar t+1, exit at the open of bar t+1+H. Events are declustered per
symbol/pair so holding periods never overlap. "excess" subtracts the same
symbol's unconditional signed H-bar drift in the window, so a long-only bias in
a bull market is not mistaken for a mechanism. Costs: 20 bps round trip per
leg (pairs pay two legs). No intrabar stops; this measures the raw edge only.

Usage: python tools/event_study_exploration.py OUT_DIR [--start 2021-01-01 --end 2023-09-01]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")
PAIRS = (("ETH", "BTC"), ("SOL", "BTC"), ("SOL", "ETH"))
COST_BPS = 20.0
NORMAL = __import__("statistics").NormalDist()


def load(start, end):
    prices, funding = {}, {}
    for s in SYMBOLS:
        h = pd.read_parquet(ROOT / f"data/historical/{s}USDT_1h.parquet")
        h["timestamp"] = pd.to_datetime(h["timestamp"], utc=True)
        prices[s] = h.set_index("timestamp").sort_index()[["open", "high", "low", "close", "volume"]].astype(float)
        f = pd.read_parquet(ROOT / f"data/futures_context/{s}USDT_funding.parquet")
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True)
        funding[s] = f.set_index("timestamp").sort_index()["funding_rate"].astype(float)
    common = prices["BTC"].index
    for s in SYMBOLS:
        common = common.intersection(prices[s].index)
    common = common[(common >= pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=60)) & (common < pd.Timestamp(end, tz="UTC"))]
    return {s: p.loc[common] for s, p in prices.items()}, funding


def decluster(times, horizon):
    keep, last = [], None
    for t in times:
        if last is None or t >= last + pd.Timedelta(hours=horizon + 1):
            keep.append(t)
            last = t
    return keep


def leg_return(px, t, horizon):
    """Entry open[t+1], exit open[t+1+H]; None when outside the frame."""
    i = px.index.get_indexer([t])[0]
    if i < 0 or i + 1 + horizon >= len(px):
        return None
    return px["open"].iat[i + 1 + horizon] / px["open"].iat[i + 1] - 1, px.index[i + 1], px.index[i + 1 + horizon]


def summarize(name, family, rows, cost, start, end):
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    rows = [r for r in rows if r["signal"] >= start and r["exit"] <= end]
    out = dict(hypothesis=name, family=family, events=len(rows), cost_bps=cost)
    if len(rows) < 10:
        return dict(out, status="TOO_FEW_EVENTS", p_value=1.0)
    gross = np.array([r["gross_bps"] for r in rows])
    excess = np.array([r["excess_bps"] for r in rows])
    days = pd.Series(excess, index=[r["entry"].floor("D") for r in rows]).groupby(level=0).mean()
    def t_of(x):
        return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 1 and x.std(ddof=1) > 0 else 0.0
    t_event, t_day = t_of(excess), t_of(days.to_numpy())
    t_used = min(t_event, t_day)  # day clustering guards same-time multi-symbol events
    years = pd.Series(excess, index=[r["entry"].year for r in rows]).groupby(level=0).mean()
    return dict(out, status="MEASURED", mean_gross_bps=float(gross.mean()), mean_excess_bps=float(excess.mean()),
                mean_net_bps=float(gross.mean() - cost), median_gross_bps=float(np.median(gross)),
                std_bps=float(gross.std(ddof=1)), hit_rate=float((gross > 0).mean()),
                t_excess_event=t_event, t_excess_day_clustered=t_day, t_used=t_used,
                p_value=float(1 - NORMAL.cdf(t_used)),
                years_positive=f"{int((years > 0).sum())}/{len(years)}",
                excess_by_year={str(k): round(float(v), 1) for k, v in years.items()},
                symbols=sorted({r["symbol"] for r in rows}))


def drift(px, horizon, start, end):
    o = px["open"]
    fwd = (o.shift(-1 - horizon) / o.shift(-1) - 1) * 1e4
    window = fwd[(fwd.index >= pd.Timestamp(start, tz="UTC")) & (fwd.index < pd.Timestamp(end, tz="UTC"))]
    return float(window.mean())


def directional(prices, events_by_symbol, horizon, start, end, extra=None):
    rows = []
    for s, events in events_by_symbol.items():
        px, mu = prices[s], drift(prices[s], horizon, start, end)
        times = decluster(sorted(events.index), horizon)
        for t in times:
            leg = leg_return(px, t, horizon)
            if leg is None:
                continue
            side = int(events.loc[t])
            gross = side * leg[0] * 1e4 + (extra(s, side, leg[1], leg[2]) if extra else 0.0)
            rows.append(dict(symbol=s, signal=t, entry=leg[1], exit=leg[2], gross_bps=gross,
                             excess_bps=gross - side * mu))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2023-09-01")
    args = parser.parse_args()
    start, end = args.start, args.end
    prices, funding = load(start, end)
    results = []

    # F1 funding carry: crowded side pays; fade it and collect settled funding.
    def funding_cash(symbol, side, entry, exit_):
        rates = funding[symbol]
        settled = rates[(rates.index > entry) & (rates.index <= exit_)]
        return float(-side * settled.sum() * 1e4)
    for horizon in (24, 72):
        for label, side in (("high_short", -1), ("low_long", 1)):
            events = {}
            for s in SYMBOLS:
                rates = funding[s]
                pct = rates.rolling(270, min_periods=90).rank(pct=True)
                hit = pct >= 0.9 if side == -1 else pct <= 0.1
                stamps = rates.index[hit.fillna(False).to_numpy()].floor("h")
                stamps = stamps[stamps.isin(prices[s].index)]
                events[s] = pd.Series(side, index=stamps[~stamps.duplicated()])
            rows = directional(prices, events, horizon, start, end, extra=funding_cash)
            results.append(summarize(f"F1_funding_{label}_h{horizon}", "F1_FUNDING_CARRY", rows, COST_BPS, start, end))

    # F2 hour-of-day: long entry at each UTC hour, hold one bar (descriptive).
    for hour in range(24):
        events = {s: pd.Series(1, index=prices[s].index[((prices[s].index.hour + 1) % 24) == hour]) for s in SYMBOLS}
        rows = directional(prices, events, 1, start, end)
        results.append(summarize(f"F2_utc_hour_{hour:02d}_long_h1", "F2_SESSION", rows, COST_BPS, start, end))

    # F3 time-series momentum: sign of the past L-day return, hold H bars.
    for lookback in (7, 30):
        for horizon in (72, 168):
            events = {}
            for s in SYMBOLS:
                c = prices[s]["close"]
                sign = np.sign(c / c.shift(lookback * 24) - 1).dropna()
                events[s] = sign[sign != 0].astype(int)
            rows = directional(prices, events, horizon, start, end)
            results.append(summarize(f"F3_tsmom_l{lookback}d_h{horizon}", "F3_TREND", rows, COST_BPS, start, end))

    # F4 relative value: 30d z-score of log price ratio, fade |z| >= 2.
    for horizon in (24, 72, 120):
        rows = []
        for a, b in PAIRS:
            pa, pb = prices[a], prices[b]
            ratio = np.log(pa["close"]) - np.log(pb["close"])
            mean, std = ratio.rolling(720).mean(), ratio.rolling(720).std()
            z = (ratio - mean) / std
            side = pd.Series(np.where(z >= 2, -1, np.where(z <= -2, 1, 0)), index=z.index)
            side = side[side != 0]
            oa, ob = pa["open"], pb["open"]
            spread_fwd = ((oa.shift(-1 - horizon) / oa.shift(-1)) - (ob.shift(-1 - horizon) / ob.shift(-1))) * 1e4
            window = spread_fwd[(spread_fwd.index >= pd.Timestamp(start, tz="UTC")) & (spread_fwd.index < pd.Timestamp(end, tz="UTC"))]
            mu = float(window.mean())
            for t in decluster(sorted(side.index), horizon):
                la, lb = leg_return(pa, t, horizon), leg_return(pb, t, horizon)
                if la is None or lb is None:
                    continue
                s = int(side.loc[t])
                gross = s * (la[0] - lb[0]) * 1e4
                rows.append(dict(symbol=f"{a}/{b}", signal=t, entry=la[1], exit=la[2], gross_bps=gross,
                                 excess_bps=gross - s * mu))
        results.append(summarize(f"F4_pair_z2_revert_h{horizon}", "F4_RELATIVE_VALUE", rows, 2 * COST_BPS, start, end))

    # F5 forced-flow proxy: 3-sigma hourly move on 3x volume, fade it.
    for label, side in (("down_shock_long", 1), ("up_shock_short", -1)):
        for horizon in (6, 24, 72):
            events = {}
            for s in SYMBOLS:
                px = prices[s]
                r = px["close"] / px["open"] - 1
                sigma = r.rolling(720).std().shift(1)
                volume = px["volume"] / px["volume"].rolling(720).median().shift(1)
                shock = (r <= -3 * sigma) if side == 1 else (r >= 3 * sigma)
                hit = shock & (volume >= 3)
                events[s] = pd.Series(side, index=px.index[hit.fillna(False).to_numpy()])
            rows = directional(prices, events, horizon, start, end)
            results.append(summarize(f"F5_{label}_h{horizon}", "F5_FORCED_FLOW_PROXY", rows, COST_BPS, start, end))

    pvals = {r["hypothesis"]: r["p_value"] for r in results}
    bh, by = adjusted_pvalues(pvals, method="BH"), adjusted_pvalues(pvals, method="BY")
    for r in results:
        r["q_bh"], r["q_by"] = bh[r["hypothesis"]], by[r["hypothesis"]]
    results.sort(key=lambda r: r["p_value"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="event_study_exploration_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                   exploration_window=dict(start=start, end_exclusive=end), hypotheses_tested=len(results),
                   confirmation_window_untouched_from=end, cost_bps_per_leg_roundtrip=COST_BPS,
                   limitations=["BTC/ETH funding history starts 2023-12 locally: F1 in this window is SOL-only",
                                "no intrabar stops or sizing; raw edge before execution model",
                                "legacy labs have seen 2021-2023 prices; this window is not pristine",
                                "pooled symbols are correlated; day-clustered t is used when smaller"],
                   results=results)
    (out / "event_study_exploration.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# Exploration screen {start} .. {end} (exclusive)", "",
             f"{len(results)} fixed hypotheses; q = Benjamini-Hochberg / Benjamini-Yekutieli across all of them.",
             "Gross/excess/net are mean bps per event; net = gross - cost (pairs pay two legs).", "",
             "| hypothesis | n | gross | excess | net | t | q_BH | q_BY | years + |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in results:
        if r["status"] != "MEASURED":
            lines.append(f"| {r['hypothesis']} | {r['events']} | | | | | | | {r['status']} |")
            continue
        lines.append(f"| {r['hypothesis']} | {r['events']} | {r['mean_gross_bps']:.1f} | {r['mean_excess_bps']:.1f} | "
                     f"{r['mean_net_bps']:.1f} | {r['t_used']:.2f} | {r['q_bh']:.3f} | {r['q_by']:.3f} | {r['years_positive']} |")
    (out / "event_study_exploration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
