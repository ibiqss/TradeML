"""EXPLORATION screen of new mechanism families on current data (2023-09 .. 2026-10).

Not a registered run and not evidence. Every event set below is fixed in code
before running; each is tested TWO-SIDED (the direction is learned, and that
choice is paid for in the error budget) and all are FDR-corrected together.
The whole window is previously seen (earlier registrations and P1), so any
candidate found here can only be confirmed on data arriving after its
registration.

Clock: a signal on hourly bar t is known at its close; entry at open t+1, exit
at open t+1+H. Context rows count only when available by that close (metrics
create_time + 5 min). Events are declustered per symbol so holds never overlap.
"excess" removes the symbol's unconditional signed H-bar drift. Returns include
settled funding cash; cost 20 bps round trip. No stops or sizing.

Usage: python tools/mechanism_screen_2023.py OUT_DIR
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

SNAP = ROOT / "data/snapshots/refresh_20261008"
SYMBOLS = ("BTC", "ETH", "SOL")
START, END = "2023-09-01", "2026-10-08"
SPLIT = pd.Timestamp("2025-03-20", tz="UTC")  # midpoint, for a halves consistency check
COST_BPS = 20.0
NORMAL = __import__("statistics").NormalDist()


def _utc(frame, column):
    frame = frame.copy()
    frame.index = pd.to_datetime(frame[column], utc=True)
    return frame.sort_index()


def load():
    prices, funding, metrics, premium = {}, {}, {}, {}
    for s in SYMBOLS:
        h = _utc(pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet"), "timestamp")
        prices[s] = h[["open", "high", "low", "close", "volume"]].astype(float)
        f = _utc(pd.read_parquet(SNAP / f"derived/{s}USDT_funding_mark_filled.parquet"), "timestamp")
        funding[s] = f["funding_rate"].astype(float)
        m = pd.read_parquet(SNAP / f"futures_context/{s}USDT_metrics_5m.parquet")
        m.index = pd.to_datetime(m["create_time"], utc=True) + pd.Timedelta(minutes=5)  # availability
        m = m.sort_index()
        # value known at the close of hourly bar t (= t + 1h)
        closes = prices[s].index + pd.Timedelta(hours=1)
        cols = ["sum_open_interest", "sum_toptrader_long_short_ratio", "sum_taker_long_short_vol_ratio", "count_long_short_ratio"]
        aligned = m[cols].reindex(closes, method="ffill", tolerance=pd.Timedelta(minutes=30))
        aligned.index = prices[s].index
        metrics[s] = aligned.astype(float)
        p = _utc(pd.read_parquet(SNAP / f"futures_context/{s}USDT_premium_index_1h.parquet"), "timestamp")
        premium[s] = p["premium_index_close"].astype(float).reindex(prices[s].index)
    common = prices["BTC"].index
    for s in SYMBOLS:
        common = common.intersection(prices[s].index)
    common = common[(common >= pd.Timestamp(START, tz="UTC") - pd.Timedelta(days=45)) & (common < pd.Timestamp(END, tz="UTC"))]
    return ({s: p.loc[common] for s, p in prices.items()}, funding,
            {s: m.loc[common] for s, m in metrics.items()}, {s: p.loc[common] for s, p in premium.items()})


def decluster(times, horizon):
    keep, last = [], None
    for t in times:
        if last is None or t >= last + pd.Timedelta(hours=horizon + 1):
            keep.append(t)
            last = t
    return keep


def signed_rows(prices, funding, events, horizon):
    """events: {symbol: Series(side in {-1, 1}) indexed by signal bar}."""
    start, end = pd.Timestamp(START, tz="UTC"), pd.Timestamp(END, tz="UTC")
    rows = []
    for s, ev in events.items():
        px = prices[s]
        o = px["open"]
        fwd = (o.shift(-1 - horizon) / o.shift(-1) - 1) * 1e4
        mu = float(fwd[(fwd.index >= start) & (fwd.index < end)].mean())
        rates = funding[s]
        ev = ev[(ev.index >= start) & (ev.index < end) & (ev != 0)].dropna()
        for t in decluster(sorted(ev.index), horizon):
            i = px.index.get_loc(t)
            if i + 1 + horizon >= len(px):
                continue
            entry, exit_ = px.index[i + 1], px.index[i + 1 + horizon]
            side = int(ev.loc[t])
            cash = float(-side * rates[(rates.index > entry) & (rates.index <= exit_)].sum() * 1e4)
            gross = side * (o.iat[i + 1 + horizon] / o.iat[i + 1] - 1) * 1e4 + cash
            rows.append(dict(symbol=s, signal=t, entry=entry, gross_bps=gross, excess_bps=gross - side * mu, side=side))
    return rows


def summarize(name, family, rows, note=""):
    out = dict(hypothesis=name, family=family, events=len(rows), note=note)
    if len(rows) < 20:
        return dict(out, status="TOO_FEW_EVENTS", p_value=1.0)
    gross = np.array([r["gross_bps"] for r in rows])
    excess = np.array([r["excess_bps"] for r in rows])
    days = pd.Series(excess, index=[r["entry"].floor("D") for r in rows]).groupby(level=0).mean()

    def t_of(x):
        x = np.asarray(x, dtype=float)
        return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 1 and x.std(ddof=1) > 0 else 0.0
    t_event, t_day = t_of(excess), t_of(days.to_numpy())
    # 2026-10-12: the decision statistic is the EVENT-weighted mean (each trade one equal position) with
    # day-clustered errors. The former min(|t_event|, |t_day|) mixed two estimands: the mean of daily
    # means can even take the opposite sign of the trade mean when events cluster on volatile days.
    residual = pd.Series(excess - excess.mean(), index=[r["entry"].floor("D") for r in rows]).groupby(level=0).sum().to_numpy()
    clusters = len(residual)
    variance = (residual ** 2).sum() / len(excess) ** 2 * clusters / (clusters - 1) if clusters > 2 else 0.0
    t_used = float(excess.mean() / math.sqrt(variance)) if variance > 0 else 0.0
    first = [r["excess_bps"] for r in rows if r["entry"] < SPLIT]
    second = [r["excess_bps"] for r in rows if r["entry"] >= SPLIT]
    direction = 1 if t_used >= 0 else -1
    return dict(out, status="MEASURED", direction="as_defined" if direction == 1 else "reversed",
                t_statistic="event_mean_day_clustered_se_v2", t_min_event_or_day_v1=t_event if abs(t_event) < abs(t_day) else t_day,
                mean_gross_bps=float(gross.mean()), mean_excess_bps=float(excess.mean()),
                directional_net_bps=float(direction * gross.mean() - COST_BPS),
                std_bps=float(gross.std(ddof=1)), t_event=t_event, t_day_clustered=t_day, t_used=t_used,
                p_value=float(2 * (1 - NORMAL.cdf(abs(t_used)))),
                half1_excess_bps=float(np.mean(first)) if first else None, half2_excess_bps=float(np.mean(second)) if second else None,
                halves_agree=bool(first and second and np.sign(np.mean(first)) == np.sign(np.mean(second)) == direction),
                long_share=float(np.mean([r["side"] == 1 for r in rows])), symbols=sorted({r["symbol"] for r in rows}))


def pct(series, window):
    return series.rolling(window, min_periods=window // 2).rank(pct=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    prices, funding, metrics, premium = load()
    results = []

    def add(name, family, events, horizon, note=""):
        results.append(summarize(f"{name}_h{horizon}", family, signed_rows(prices, funding, events, horizon), note))

    # F1 funding crowding: settlement-level percentile over 30 days (90 settlements);
    # side = against the crowd (high funding -> short). Two-sided: a follow effect shows as reversed.
    for horizon in (24, 72):
        for label, hi in (("high", True), ("low", False)):
            events = {}
            for s in SYMBOLS:
                rank = pct(funding[s], 90)
                hit = rank >= .9 if hi else rank <= .1
                stamps = funding[s].index[hit.fillna(False).to_numpy()].floor("h")
                stamps = stamps[stamps.isin(prices[s].index)]
                events[s] = pd.Series(-1 if hi else 1, index=stamps[~stamps.duplicated()])
            add(f"F1_funding_{label}_fade", "F1_FUNDING_CROWDING", events, horizon)

    # F2 OI x price over 24h, both beyond 1 sigma of their own 30d history; side = price direction.
    for horizon in (24, 72):
        for label, price_up, oi_up in (("new_longs", True, True), ("short_cover", True, False),
                                       ("new_shorts", False, True), ("long_liquidation", False, False)):
            events = {}
            for s in SYMBOLS:
                r24 = prices[s]["close"].pct_change(24)
                d24 = metrics[s]["sum_open_interest"].pct_change(24)
                zr = r24 / r24.rolling(720, min_periods=360).std()
                zo = (d24 - d24.rolling(720, min_periods=360).mean()) / d24.rolling(720, min_periods=360).std()
                hit = ((zr >= 1) if price_up else (zr <= -1)) & ((zo >= 1) if oi_up else (zo <= -1))
                events[s] = pd.Series(1 if price_up else -1, index=prices[s].index[hit.fillna(False).to_numpy()])
            add(f"F2_oi_{label}_follow", "F2_OI_PRICE", events, horizon)

    # F3 BTC lead: BTC 4h move beyond 2 sigma while the alt moved less than half of it; side = BTC direction.
    btc4 = prices["BTC"]["close"].pct_change(4)
    zb = btc4 / btc4.rolling(720, min_periods=360).std()
    for horizon in (4, 12, 24):
        for label, up in (("up", True), ("down", False)):
            events = {}
            for s in ("ETH", "SOL"):
                alt4 = prices[s]["close"].pct_change(4)
                lag = (alt4 < .5 * btc4) if up else (alt4 > .5 * btc4)
                hit = ((zb >= 2) if up else (zb <= -2)) & lag
                events[s] = pd.Series(1 if up else -1, index=prices[s].index[hit.fillna(False).to_numpy()])
            add(f"F3_btc_lead_{label}_catchup", "F3_BTC_LEAD", events, horizon)

    # F4 top-trader account ratio extremes vs 30 days; side = against top traders.
    for horizon in (24, 72):
        for label, hi in (("crowded_long", True), ("crowded_short", False)):
            events = {}
            for s in SYMBOLS:
                rank = pct(metrics[s]["sum_toptrader_long_short_ratio"], 720)
                hit = rank >= .95 if hi else rank <= .05
                events[s] = pd.Series(-1 if hi else 1, index=prices[s].index[hit.fillna(False).to_numpy()])
            add(f"F4_toptrader_{label}_fade", "F4_POSITIONING", events, horizon)

    # F5 taker flow: 24h mean taker buy/sell volume ratio extremes vs 30 days; side = with the flow.
    for horizon in (24, 72):
        for label, hi in (("buy_pressure", True), ("sell_pressure", False)):
            events = {}
            for s in SYMBOLS:
                flow = metrics[s]["sum_taker_long_short_vol_ratio"].rolling(24, min_periods=24).mean()
                rank = pct(flow, 720)
                hit = rank >= .95 if hi else rank <= .05
                events[s] = pd.Series(1 if hi else -1, index=prices[s].index[hit.fillna(False).to_numpy()])
            add(f"F5_taker_{label}_follow", "F5_TAKER_FLOW", events, horizon)

    # F6 perp premium: 24h mean premium index extremes vs 30 days; side = against the basis.
    for horizon in (24, 72):
        for label, hi in (("rich", True), ("cheap", False)):
            events = {}
            for s in SYMBOLS:
                basis = premium[s].rolling(24, min_periods=24).mean()
                rank = pct(basis, 720)
                hit = rank >= .95 if hi else rank <= .05
                events[s] = pd.Series(-1 if hi else 1, index=prices[s].index[hit.fillna(False).to_numpy()])
            add(f"F6_premium_{label}_fade", "F6_BASIS", events, horizon)

    # F7 volatility compression then breakout of the prior 24h range; side = breakout direction.
    for horizon in (24, 72):
        for label, up in (("up", True), ("down", False)):
            events = {}
            for s in SYMBOLS:
                px = prices[s]
                hi24, lo24 = px["high"].rolling(24).max().shift(1), px["low"].rolling(24).min().shift(1)
                width = (hi24 - lo24) / px["close"].shift(1)
                calm = width <= .5 * width.rolling(720, min_periods=360).median()
                hit = calm & ((px["close"] > hi24) if up else (px["close"] < lo24))
                events[s] = pd.Series(1 if up else -1, index=px.index[hit.fillna(False).to_numpy()])
            add(f"F7_squeeze_break_{label}", "F7_VOL_COMPRESSION", events, horizon)

    # F8 (P1-informed, flagged): 30-day trend LONG only, 4h grid.
    for horizon in (72, 168):
        events = {}
        for s in SYMBOLS:
            c = prices[s]["close"]
            ret = c.pct_change(720)
            sigma = c.pct_change().rolling(720).std()
            hit = (ret > .5 * sigma * math.sqrt(720)) & (((c.index.hour + 1) % 4) == 0)
            events[s] = pd.Series(1, index=c.index[hit.fillna(False).to_numpy()])
        add("F8_trend_long_only", "F8_TREND_LONG_P1_INFORMED", events, horizon,
            note="derived after seeing P1 on this window; descriptive only, cannot be confirmed here")

    pvals = {r["hypothesis"]: r["p_value"] for r in results}
    bh, by = adjusted_pvalues(pvals, method="BH"), adjusted_pvalues(pvals, method="BY")
    for r in results:
        r["q_bh"], r["q_by"] = bh[r["hypothesis"]], by[r["hypothesis"]]
    results.sort(key=lambda r: r["p_value"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="mechanism_screen_2023_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                   window=dict(start=START, end_exclusive=END, previously_seen=True), hypotheses_tested=len(results),
                   test="two-sided, day-clustered or event t (smaller magnitude), BH/BY over all event sets",
                   cost_bps_roundtrip=COST_BPS, results=results)
    (out / "mechanism_screen_2023.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# Mechanism screen {START} .. {END} (exclusive), previously seen data", "",
             f"{len(results)} fixed event sets, two-sided; q = BH / BY across all. Net = direction x gross - 20 bps.", "",
             "| hypothesis | n | dir | gross | excess | net | t | q_BH | halves agree | long % |",
             "|---|---:|---|---:|---:|---:|---:|---:|---|---:|"]
    for r in results:
        if r["status"] != "MEASURED":
            lines.append(f"| {r['hypothesis']} | {r['events']} | | | | | | | {r['status']} | |")
            continue
        lines.append(f"| {r['hypothesis']} | {r['events']} | {r['direction']} | {r['mean_gross_bps']:.1f} | {r['mean_excess_bps']:.1f} | "
                     f"{r['directional_net_bps']:.1f} | {r['t_used']:.2f} | {r['q_bh']:.3f} | {r['halves_agree']} | {100 * r['long_share']:.0f} |")
    (out / "mechanism_screen_2023.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
