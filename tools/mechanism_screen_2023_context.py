"""EXPLORATION screen 2: context-data mechanisms on current data (not evidence).

Same clock, declustering, funding cash, costs and two-sided tests as
``tools/mechanism_screen_2023.py``; each family uses only the hours its source
covers. Every event set is fixed here before running. q values are reported
within this screen AND across both screens (pass the first screen's JSON).

Sources (hourly rows known at the bar close):
  liquidations  data/liquidation_labels  COIN-M USD perps, 2023-06 .. 2024-10 (USDT-M proxy)
  perp flow     snapshot microstructure aggTrades, 2023-12 .. 2026-09
  spot          snapshot spot_historical, 2024-01 .. 2026-08
  book          snapshot orderbook_context, 2024-01 .. 2026-08
  basis         data/delivery_futures BTCUSD quarterlies, 2023-09 .. 2026-06

Usage: python tools/mechanism_screen_2023_context.py OUT_DIR [--first FIRST_SCREEN_JSON]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mechanism_screen_2023 import COST_BPS, END, SNAP, START, SYMBOLS, decluster, load, pct, signed_rows, summarize  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402


def hourly(path, index, columns, fill=None):
    frame = pd.read_parquet(path)
    frame.index = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_index()[~frame.index.duplicated()]
    out = frame[columns].astype(float).reindex(index)
    if fill is not None:  # sparse event tables: zero inside the covered span, unknown outside
        inside = (index >= frame.index.min()) & (index <= frame.index.max())
        out.loc[inside] = out.loc[inside].fillna(fill)
    return out


def side_events(index, hit, side):
    return pd.Series(side, index=index[hit.fillna(False).to_numpy()])


def front_basis(index):
    """Annualised BTC quarterly basis vs the USDT perp; nearest expiry > 14 days away."""
    contracts = []
    for path in sorted(glob.glob(str(ROOT / "data/delivery_futures/BTCUSD_*_1h.parquet"))):
        code = Path(path).stem.split("_")[1]
        expiry = pd.Timestamp(f"20{code[:2]}-{code[2:4]}-{code[4:6]} 08:00", tz="UTC")
        frame = pd.read_parquet(path)
        frame.index = pd.to_datetime(frame["timestamp"], utc=True)
        contracts.append((expiry, frame["close"].astype(float).reindex(index)))
    price = pd.Series(np.nan, index=index)
    days = pd.Series(np.nan, index=index)
    for expiry, close in sorted(contracts, key=lambda c: c[0], reverse=True):
        remaining = (expiry - (index + pd.Timedelta(hours=1))) / pd.Timedelta(days=1)
        usable = (remaining > 14) & close.notna()
        price[usable] = close[usable]
        days[usable] = remaining[usable]
    return price, days


def pair_rows(prices, events, horizon, a, b):
    start, end = pd.Timestamp(START, tz="UTC"), pd.Timestamp(END, tz="UTC")
    oa, ob = prices[a]["open"], prices[b]["open"]
    fwd = ((oa.shift(-1 - horizon) / oa.shift(-1)) - (ob.shift(-1 - horizon) / ob.shift(-1))) * 1e4
    mu = float(fwd[(fwd.index >= start) & (fwd.index < end)].mean())
    rows = []
    events = events[(events.index >= start) & (events.index < end) & (events != 0)].dropna()
    for t in decluster(sorted(events.index), horizon):
        i = oa.index.get_loc(t)
        if i + 1 + horizon >= len(oa):
            continue
        side = int(events.loc[t])
        gross = side * ((oa.iat[i + 1 + horizon] / oa.iat[i + 1]) - (ob.iat[i + 1 + horizon] / ob.iat[i + 1])) * 1e4
        rows.append(dict(symbol=f"{a}/{b}", signal=t, entry=oa.index[i + 1], gross_bps=gross, excess_bps=gross - side * mu, side=side))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--first")
    args = parser.parse_args()
    prices, funding, metrics, _ = load()
    index = prices["BTC"].index
    results = []

    def add(name, family, events, horizon, note=""):
        results.append(summarize(f"{name}_h{horizon}", family, signed_rows(prices, funding, events, horizon), note))

    # G1 liquidation spikes (24h USD sum, top 5% of 30 days): long liquidations -> LONG rebound,
    # short liquidations -> SHORT (squeeze fade).
    liq = {s: hourly(ROOT / f"data/liquidation_labels/{s}USD_PERP_liquidations_1h.parquet", index,
                     ["long_liquidation_usd", "short_liquidation_usd"], fill=0.) for s in SYMBOLS}
    for horizon in (24, 72):
        for label, column, side in (("long_liq_rebound", "long_liquidation_usd", 1), ("short_liq_fade", "short_liquidation_usd", -1)):
            events = {s: side_events(index, pct(liq[s][column].rolling(24, min_periods=24).sum(), 720) >= .95, side) for s in SYMBOLS}
            add(f"G1_{label}", "G1_LIQUIDATIONS", events, horizon, note="COIN-M liquidation proxy, 2023-06..2024-10")

    # G2 large perp trades (>= 50k quote): 24h net large delta / 24h quote volume, top/bottom 5% of 30 days; follow.
    flow = {s: hourly(SNAP / f"microstructure/{s}USDT_aggtrades_1h.parquet", index,
                      ["agg_large_delta_quote_50k", "agg_trade_quote_volume"]) for s in SYMBOLS}
    for horizon in (24, 72):
        for label, hi in (("buyers", True), ("sellers", False)):
            events = {}
            for s in SYMBOLS:
                ratio = flow[s]["agg_large_delta_quote_50k"].rolling(24, min_periods=24).sum() / flow[s]["agg_trade_quote_volume"].rolling(24, min_periods=24).sum()
                rank = pct(ratio, 720)
                events[s] = side_events(index, rank >= .95 if hi else rank <= .05, 1 if hi else -1)
            add(f"G2_large_{label}_follow", "G2_LARGE_TRADES", events, horizon)

    # G3 spot-led vs perp-led taker buying: 24h mean (spot buy share - perp buy share); spot-led -> follow.
    perp_share = {}
    for s in SYMBOLS:
        perp = pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet")
        perp.index = pd.to_datetime(perp["timestamp"], utc=True)
        perp_share[s] = (perp["taker_buy_quote_volume"] / perp["quote_volume"]).reindex(index)
    for horizon in (24, 72):
        for label, hi in (("spot_led_buying", True), ("spot_led_selling", False)):
            events = {}
            for s in SYMBOLS:
                spot = hourly(SNAP / f"spot_historical/{s}USDT_1h.parquet", index, ["taker_buy_quote_volume", "quote_volume"])
                gap = (spot["taker_buy_quote_volume"] / spot["quote_volume"] - perp_share[s]).rolling(24, min_periods=24).mean()
                rank = pct(gap, 720)
                events[s] = side_events(index, rank >= .95 if hi else rank <= .05, 1 if hi else -1)
            add(f"G3_{label}_follow", "G3_SPOT_PERP", events, horizon)

    # G4 order book: 24h mean imbalance within 1% of mid, top/bottom 5% of 30 days; follow the heavier side.
    book = {s: hourly(SNAP / f"orderbook_context/{s}USDT_bookdepth_1h.parquet", index, ["book_imbalance_1_0_mean"]) for s in SYMBOLS}
    for horizon in (24, 72):
        for label, hi in (("bid_heavy", True), ("ask_heavy", False)):
            events = {}
            for s in SYMBOLS:
                rank = pct(book[s]["book_imbalance_1_0_mean"].rolling(24, min_periods=24).mean(), 720)
                events[s] = side_events(index, rank >= .95 if hi else rank <= .05, 1 if hi else -1)
            add(f"G4_book_{label}_follow", "G4_ORDER_BOOK", events, horizon)

    # G5 BTC quarterly basis (annualised) extremes over 90 days; fade (rich basis -> short BTC).
    future, days = front_basis(index)
    basis = (future / prices["BTC"]["close"] - 1) * 365 / days
    for horizon in (24, 72):
        rank = pct(basis.rolling(24, min_periods=24).mean(), 2160)
        for label, hi in (("rich", True), ("cheap", False)):
            add(f"G5_btc_basis_{label}_fade", "G5_TERM_BASIS", {"BTC": side_events(index, rank >= .95 if hi else rank <= .05, -1 if hi else 1)}, horizon)

    # G6 weekend move faded at the Monday 00:00 UTC open: |Fri 24:00 -> Mon 00:00| >= 1 sigma of the last 26 weekends.
    for horizon in (24, 72):
        for label, up in (("weekend_up", True), ("weekend_down", False)):
            events = {}
            for s in SYMBOLS:
                c = prices[s]["close"]
                monday = c.index[(c.index.dayofweek == 6) & (c.index.hour == 23)]  # bar closing Monday 00:00
                weekend = (c.loc[monday] / c.shift(48).loc[monday] - 1)
                sigma = weekend.rolling(26, min_periods=13).std().shift(1)
                hit = (weekend >= sigma) if up else (weekend <= -sigma)
                events[s] = pd.Series(-1 if up else 1, index=monday[hit.fillna(False).to_numpy()])
            add(f"G6_{label}_fade", "G6_WEEKEND", events, horizon)

    # G7 pair relative momentum (two legs, 40 bps): sign of the L-day log ratio change; long the stronger coin.
    for lookback in (7, 30):
        for horizon in (72, 168):
            rows = []
            for a in ("ETH", "SOL"):
                ratio = np.log(prices[a]["close"]) - np.log(prices["BTC"]["close"])
                sign = np.sign(ratio - ratio.shift(lookback * 24))
                grid = sign[((sign.index.hour + 1) % 24) == 0]  # one daily decision
                rows += pair_rows(prices, grid, horizon, a, "BTC")
            result = summarize(f"G7_pair_momentum_l{lookback}d_h{horizon}", "G7_PAIR_MOMENTUM", rows, note="two legs; net uses 40 bps")
            if result["status"] == "MEASURED":
                result["directional_net_bps"] -= COST_BPS
            results.append(result)

    pvals = {r["hypothesis"]: r["p_value"] for r in results}
    bh, by = adjusted_pvalues(pvals, method="BH"), adjusted_pvalues(pvals, method="BY")
    for r in results:
        r["q_bh"], r["q_by"] = bh[r["hypothesis"]], by[r["hypothesis"]]
    if args.first:
        first = json.loads(Path(args.first).read_text(encoding="utf-8"))["results"]
        combined = {**{r["hypothesis"]: r["p_value"] for r in first}, **pvals}
        both = adjusted_pvalues(combined, method="BH")
        for r in results:
            r["q_bh_both_screens"] = both[r["hypothesis"]]
    results.sort(key=lambda r: r["p_value"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="mechanism_screen_2023_context_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                   window=dict(start=START, end_exclusive=END, previously_seen=True), hypotheses_tested=len(results),
                   combined_with=args.first, results=results)
    (out / "mechanism_screen_2023_context.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# Context mechanism screen {START} .. {END} (exclusive), previously seen data", "",
             f"{len(results)} fixed event sets, two-sided. q_BH within this screen; q_both over both screens.", "",
             "| hypothesis | n | dir | gross | excess | net | t | q_BH | q_both | halves agree | long % |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in results:
        if r["status"] != "MEASURED":
            lines.append(f"| {r['hypothesis']} | {r['events']} | | | | | | | | {r['status']} | |")
            continue
        lines.append(f"| {r['hypothesis']} | {r['events']} | {r['direction']} | {r['mean_gross_bps']:.1f} | {r['mean_excess_bps']:.1f} | "
                     f"{r['directional_net_bps']:.1f} | {r['t_used']:.2f} | {r['q_bh']:.3f} | {r.get('q_bh_both_screens', float('nan')):.3f} | "
                     f"{r['halves_agree']} | {100 * r['long_share']:.0f} |")
    (out / "mechanism_screen_2023_context.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
