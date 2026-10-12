"""EXPLORATION: does a recurring weak signal carry TIMING information, or only exposure?

Not a registered run and not evidence; the whole window (2023-09 .. 2026-10) is previously seen.
Lesson from TREND_BREADTH_LIQ v2 (2026-10-12): its delayed controls did as well as the signal,
so the timing gate failed. Before registering any idea, measure here:

* delay profile: the same events entered d = 0, 1, 2, 4, 8, 12, 24 bars late (same horizon);
  an event effect decays with d, generic trend/beta exposure does not;
* random-timing null: per symbol, as many declustered entries at random bars as the signal has,
  same side and horizon (NULL_DRAWS draws); the signal's mean excess is ranked against it.

Candidates are fixed below before running (the recurring themes of the 2026-10-09 screens). Clock,
funding cash, drift removal (excess) and 20 bps round-trip cost follow tools/mechanism_screen_2023.py.

Usage: python tools/delay_profile_screen.py OUT_DIR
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
from tools.mechanism_screen_2023 import END, START, SYMBOLS, decluster, load  # noqa: E402

DELAYS = (0, 1, 2, 4, 8, 12, 24)
NULL_DRAWS = 500
COST_BPS = 20.0
SEED = 20261012


def candidates(prices, metrics):
    """name -> (events {symbol: Series(side)}, horizon, rationale). Fixed before running."""
    out = {}
    for horizon in (24, 72):
        events = {}
        for s in SYMBOLS:
            r24 = prices[s]["close"].pct_change(24)
            d24 = metrics[s]["sum_open_interest"].pct_change(24)
            zr = r24 / r24.rolling(720, min_periods=360).std()
            zo = (d24 - d24.rolling(720, min_periods=360).mean()) / d24.rolling(720, min_periods=360).std()
            hit = (zr <= -1) & (zo <= -1)
            events[s] = pd.Series(1, index=prices[s].index[hit.fillna(False).to_numpy()])
        out[f"forced_selling_rebound_long_h{horizon}"] = (events, horizon, "price down & OI down 24h (>1 sigma): liquidation flush -> rebound")
    events = {}
    for s in SYMBOLS:
        px = prices[s]
        hi24, lo24 = px["high"].rolling(24).max().shift(1), px["low"].rolling(24).min().shift(1)
        width = (hi24 - lo24) / px["close"].shift(1)
        calm = width <= .5 * width.rolling(720, min_periods=360).median()
        events[s] = pd.Series(-1, index=px.index[(calm & (px["close"] < lo24)).fillna(False).to_numpy()])
    out["squeeze_break_down_short_h24"] = (events, 24, "volatility compression then downside range break")
    events = {}
    for s in SYMBOLS:
        c = prices[s]["close"]
        ret, sigma = c.pct_change(720), c.pct_change().rolling(720).std()
        hit = (ret > .5 * sigma * math.sqrt(720)) & (((c.index.hour + 1) % 4) == 0)
        events[s] = pd.Series(1, index=c.index[hit.fillna(False).to_numpy()])
    out["trend_30d_long_h168"] = (events, 168, "30-day trend LONG (P1-informed; exposure reference)")
    return out


def candidates_round2(prices, metrics):
    """Round 2 (fixed 2026-10-12 before running): two never-screened ideas left by the earlier agent's
    long_core_variants_20261008/additional_mechanisms.json (structure_retest_confirmation, flow_absorption_proxy).
    Flow comes from the 1h kline taker buy/sell QUOTE volume (available from 2020, unlike aggTrades)."""
    from tools.mechanism_screen_2023 import SNAP
    out = {}
    for horizon in (24, 72):
        for label, side in (("long", 1), ("short", -1)):
            events = {}
            for s in SYMBOLS:
                px = prices[s]
                if side == 1:
                    level = px["high"].rolling(72).max().shift(1)
                    broke = px["close"] > level
                else:
                    level = px["low"].rolling(72).min().shift(1)
                    broke = px["close"] < level
                breakout_level = level.where(broke)
                hits = []
                close, low, high = px["close"].to_numpy(), px["low"].to_numpy(), px["high"].to_numpy()
                breaks = np.flatnonzero(broke.fillna(False).to_numpy())
                last_used = -1
                for b in breaks:
                    if b <= last_used:
                        continue
                    lvl = breakout_level.iat[b]
                    for r in range(b + 1, min(b + 7, len(px))):
                        retest = low[r] <= lvl if side == 1 else high[r] >= lvl
                        if retest:
                            if (close[r] > lvl) if side == 1 else (close[r] < lvl):
                                hits.append(r)
                                last_used = r
                            break  # the first retest decides: reclaimed or failed
                events[s] = pd.Series(side, index=px.index[hits])
            out[f"retest_reclaim_{label}_h{horizon}"] = (events, horizon,
                "72h range break, retest of the level within 6 bars, close back beyond it")
        for label, side in (("selling_absorbed_long", 1), ("buying_absorbed_short", -1)):
            events = {}
            for s in SYMBOLS:
                k = pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet")
                k.index = pd.to_datetime(k["timestamp"], utc=True)
                k = k.sort_index().reindex(prices[s].index)
                delta = (k["taker_buy_quote_volume"] - k["taker_sell_quote_volume"]).rolling(6).sum()
                ratio = delta / k["quote_volume"].rolling(6).sum()
                move = prices[s]["close"].pct_change(6).abs()
                flow_rank = ratio.rolling(720, min_periods=360).rank(pct=True)
                move_rank = move.rolling(720, min_periods=360).rank(pct=True)
                extreme = flow_rank <= .05 if side == 1 else flow_rank >= .95
                hit = extreme & (move_rank <= .30)
                events[s] = pd.Series(side, index=prices[s].index[hit.fillna(False).to_numpy()])
            out[f"flow_{label}_h{horizon}"] = (events, horizon,
                "extreme 6h signed taker flow with a small 6h price response: the aggressor side was absorbed")
    return out


def _arrays(prices, funding):
    """Per symbol: open prices, per-bar funding cash prefix sums, window mask and drift by horizon."""
    start, end = pd.Timestamp(START, tz="UTC"), pd.Timestamp(END, tz="UTC")
    data = {}
    for s in SYMBOLS:
        px = prices[s]
        index = px.index
        rates = funding[s]
        # cash of a unit long between entry (exclusive) and exit (inclusive): prefix sums over bars
        per_bar = rates.groupby(rates.index.ceil("h")).sum().reindex(index, fill_value=0.0).to_numpy()
        data[s] = dict(index=index, open=px["open"].to_numpy(dtype=float), funding=np.concatenate([[0.0], np.cumsum(per_bar)]),
                       window=(index >= start) & (index < end))
    return data


def _returns(arr, positions, side, horizon, delay):
    """Gross bps (with funding cash) of entries at open[i+1+delay] -> open[i+1+delay+horizon]."""
    entry = positions + 1 + delay
    exit_ = entry + horizon
    ok = exit_ < len(arr["open"])
    entry, exit_, positions = entry[ok], exit_[ok], positions[ok]
    gross = side * (arr["open"][exit_] / arr["open"][entry] - 1) * 1e4
    # funding settled in (entry, exit]: bars entry+1 .. exit
    cash = -side * (arr["funding"][exit_ + 1] - arr["funding"][entry + 1]) * 1e4
    return gross + cash, arr["index"][entry]


def _drift(arr, side, horizon, delay):
    every = np.flatnonzero(arr["window"])
    gross, _ = _returns(arr, every, side, horizon, delay)
    return float(gross.mean()) if len(gross) else 0.0


def _measure(data, events, horizon, delay, drift_cache):
    excess, days = [], []
    for s, series in events.items():
        arr = data[s]
        stamps = [t for t in decluster(sorted(series[series != 0].index), horizon) if arr["window"][arr["index"].get_loc(t)]]
        for side in (-1, 1):
            chosen = [t for t in stamps if int(series.loc[t]) == side]
            if not chosen:
                continue
            positions = arr["index"].get_indexer(pd.DatetimeIndex(chosen))
            gross, entries = _returns(arr, positions, side, horizon, delay)
            key = (s, side, horizon, delay)
            if key not in drift_cache:
                drift_cache[key] = _drift(arr, side, horizon, delay)
            excess.extend((gross - drift_cache[key]).tolist())
            days.extend(entries.floor("D").tolist())
    return np.array(excess), days


def _t_day(excess, days):
    """t of the EVENT-weighted mean with day-clustered errors (not the mean of daily means)."""
    if len(excess) < 3:
        return 0.0
    residual = pd.Series(excess - excess.mean(), index=days).groupby(level=0).sum().to_numpy()
    clusters = len(residual)
    if clusters < 3:
        return 0.0
    variance = (residual ** 2).sum() / len(excess) ** 2 * clusters / (clusters - 1)
    return float(excess.mean() / math.sqrt(variance)) if variance > 0 else 0.0


def _null(data, events, horizon, rng):
    """Mean excess of random-timing entries with the signal's per-symbol side counts."""
    means = []
    drift_cache = {}
    plan = []
    for s, series in events.items():
        arr = data[s]
        stamps = [t for t in decluster(sorted(series[series != 0].index), horizon) if arr["window"][arr["index"].get_loc(t)]]
        for side in (-1, 1):
            count = sum(int(series.loc[t]) == side for t in stamps)
            if count:
                plan.append((s, side, count))
    for _ in range(NULL_DRAWS):
        values = []
        for s, side, count in plan:
            arr = data[s]
            pool = np.flatnonzero(arr["window"])
            picked = np.sort(rng.choice(pool, size=min(len(pool), count * 4), replace=False))
            kept = decluster(list(arr["index"][picked]), horizon)
            # uniform subset of the declustered draws (not the earliest ones: that would bias toward the window start)
            kept = sorted(rng.choice(np.array(kept, dtype=object), size=min(count, len(kept)), replace=False))
            positions = arr["index"].get_indexer(pd.DatetimeIndex(kept))
            gross, _ = _returns(arr, positions, side, horizon, 0)
            key = (s, side, horizon, 0)
            if key not in drift_cache:
                drift_cache[key] = _drift(arr, side, horizon, 0)
            values.extend((gross - drift_cache[key]).tolist())
        means.append(float(np.mean(values)) if values else 0.0)
    return np.array(means)


def main():
    global START, END
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--start", default=START, help="window start (a replication window must be fixed before running)")
    parser.add_argument("--end", default=END, help="window end, exclusive")
    parser.add_argument("--round", type=int, default=1, choices=(1, 2), help="fixed candidate round")
    args = parser.parse_args()
    import tools.mechanism_screen_2023 as screen
    START = screen.START = args.start
    END = screen.END = args.end
    prices, funding, metrics, _ = load()
    data = _arrays(prices, funding)
    rng = np.random.default_rng(SEED)
    results = []
    roster = candidates(prices, metrics) if args.round == 1 else candidates_round2(prices, metrics)
    for name, (events, horizon, rationale) in roster.items():
        drift_cache = {}
        profile = []
        for delay in DELAYS:
            excess, days = _measure(data, events, horizon, delay, drift_cache)
            profile.append(dict(delay_bars=delay, events=int(len(excess)), mean_excess_bps=float(excess.mean()) if len(excess) else None,
                                net_after_cost_bps=float(excess.mean() - COST_BPS) if len(excess) else None, t_day=_t_day(excess, days)))
        null = _null(data, events, horizon, rng)
        actual = profile[0]["mean_excess_bps"]
        late = [p["mean_excess_bps"] for p in profile if p["delay_bars"] >= 12]
        results.append(dict(candidate=name, horizon_bars=horizon, rationale=rationale, delay_profile=profile,
            random_timing_null=dict(draws=NULL_DRAWS, mean_bps=float(null.mean()), p90_bps=float(np.quantile(null, .9)),
                                    p95_bps=float(np.quantile(null, .95)), exceedance_share=float((null >= actual).mean())),
            timing_decay=dict(d0_excess_bps=actual, mean_late_excess_bps=float(np.mean(late)),
                              late_to_d0_ratio=float(np.mean(late) / actual) if actual else None)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="delay_profile_screen_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                   window=dict(start=START, end_exclusive=END, previously_seen=START >= "2023-09-01"), delays=DELAYS, null_draws=NULL_DRAWS,
                   seed=SEED, cost_bps_roundtrip=COST_BPS, results=results)
    (out / "delay_profile_screen.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# Delay profile screen {START} .. {END} (exclusive), previously seen data", "",
             "Excess = gross (with funding cash) minus the symbol's unconditional same-side drift; net = excess - 20 bps.", ""]
    for r in results:
        null = r["random_timing_null"]
        lines += [f"## {r['candidate']} (h{r['horizon_bars']})", "", r["rationale"], "",
                  "| delay | n | excess bps | net bps | t (day) |", "|---:|---:|---:|---:|---:|"]
        lines += [f"| {p['delay_bars']} | {p['events']} | {p['mean_excess_bps']:.1f} | {p['net_after_cost_bps']:.1f} | {p['t_day']:.2f} |"
                  for p in r["delay_profile"]]
        decay = r["timing_decay"]
        lines += ["", f"Random-timing null ({null['draws']} draws): mean {null['mean_bps']:.1f}, p90 {null['p90_bps']:.1f}, "
                  f"p95 {null['p95_bps']:.1f} bps; share of draws >= signal: {null['exceedance_share']:.3f}. "
                  f"Late (d>=12) / d0 excess: {decay['late_to_d0_ratio']:.2f}.", ""]
    (out / "delay_profile_screen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
