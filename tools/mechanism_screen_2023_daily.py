"""EXPLORATION screen 4: daily-scale classics (breakouts, overreaction, highs, participation, carry-conditioned trend).

Same clock, declustering, funding cash, costs and two-sided tests as
``tools/mechanism_screen_2023.py``; decisions on the daily grid (bar closing
00:00 UTC) unless stated. Every event set is fixed here before running; q
values are reported within this screen and across all earlier screens.

Usage: python tools/mechanism_screen_2023_daily.py OUT_DIR [--earlier A.json B.json ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mechanism_screen_2023 import END, START, SYMBOLS, load, signed_rows, summarize  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402


def daily(index):
    return index.hour == 23  # the bar closing at 00:00 UTC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--earlier", nargs="*", default=[])
    args = parser.parse_args()
    prices, funding, metrics, _ = load()
    index = prices["BTC"].index
    results = []

    def add(name, family, events, horizon, note=""):
        results.append(summarize(f"{name}_h{horizon}", family, signed_rows(prices, funding, events, horizon), note))

    def series(side_by_symbol):
        return {s: v[v.fillna(0) != 0].astype(int) for s, v in side_by_symbol.items()}

    # I1 Donchian: close above the prior 20-day high -> LONG; below the prior 20-day low -> SHORT.
    for label, up in (("high_long", True), ("low_short", False)):
        events = {}
        for s in SYMBOLS:
            px = prices[s]
            hi, lo = px["high"].rolling(480).max().shift(1), px["low"].rolling(480).min().shift(1)
            hit = ((px["close"] > hi) if up else (px["close"] < lo)) & daily(px.index)
            events[s] = pd.Series(np.where(hit, 1 if up else -1, 0), index=px.index)
        add(f"I1_donchian20_{label}", "I1_BREAKOUT", series(events), 168)

    # I2 overreaction: 7-day return beyond 2 sigma (180 days of 7-day returns) is faded.
    for horizon in (72, 168):
        for label, up in (("up", True), ("down", False)):
            events = {}
            for s in SYMBOLS:
                c = prices[s]["close"]
                r7 = c.pct_change(168)
                z = r7 / r7.rolling(4320, min_periods=2160).std()
                hit = ((z >= 2) if up else (z <= -2)) & daily(c.index)
                events[s] = pd.Series(np.where(hit, -1 if up else 1, 0), index=c.index)
            add(f"I2_week_move_{label}_fade", "I2_OVERREACTION", series(events), horizon)

    # I3 distance from the 90-day high: within 3% -> LONG (anchoring/momentum); 30%+ below -> LONG (deep-dip buying).
    for label, near in (("near_high_long", True), ("deep_drawdown_long", False)):
        events = {}
        for s in SYMBOLS:
            c = prices[s]["close"]
            high = prices[s]["high"].rolling(2160).max()
            gap = c / high - 1
            hit = ((gap >= -.03) if near else (gap <= -.30)) & daily(c.index)
            events[s] = pd.Series(np.where(hit, 1, 0), index=c.index)
        add(f"I3_{label}", "I3_DISTANCE_FROM_HIGH", series(events), 168)

    # I4 participation: 30-day trend with 30d/90d mean volume >= 1.2 (rising) or <= 0.8 (fading).
    for label, rising in (("rising_volume", True), ("fading_volume", False)):
        events = {}
        for s in SYMBOLS:
            c, v = prices[s]["close"], prices[s]["volume"]
            sign = np.sign(c / c.shift(720) - 1)
            ratio = v.rolling(720).mean() / v.rolling(2160).mean()
            hit = ((ratio >= 1.2) if rising else (ratio <= .8)) & daily(c.index)
            events[s] = sign.where(hit, 0)
        add(f"I4_trend_{label}", "I4_PARTICIPATION", series(events), 168)

    # I5 carry-conditioned trend: 30-day trend that PAYS funding (crowded with it) vs RECEIVES it (7-day mean funding).
    for label, pays in (("pays_funding", True), ("receives_funding", False)):
        events = {}
        for s in SYMBOLS:
            c = prices[s]["close"]
            sign = np.sign(c / c.shift(720) - 1)
            rate = funding[s].rolling(21, min_periods=21).mean().reindex(c.index, method="ffill")
            paying = np.sign(rate) == sign  # longs pay positive funding, shorts pay negative
            hit = (paying if pays else (np.sign(rate) == -sign)) & daily(c.index) & (rate != 0)
            events[s] = sign.where(hit, 0)
        add(f"I5_trend_{label}", "I5_CARRY_TREND", series(events), 168)

    # I6 daily momentum: a 1-day move beyond 1.5 sigma (90 days) continues the next 24h.
    for label, up in (("up", True), ("down", False)):
        events = {}
        for s in SYMBOLS:
            c = prices[s]["close"]
            r1 = c.pct_change(24)
            z = r1 / r1.rolling(2160, min_periods=1080).std()
            hit = ((z >= 1.5) if up else (z <= -1.5)) & daily(c.index)
            events[s] = pd.Series(np.where(hit, 1 if up else -1, 0), index=c.index)
        add(f"I6_day_move_{label}_follow", "I6_DAILY_MOMENTUM", series(events), 24)

    # I7 Monday close outside the weekend (Sat 00:00 .. Mon 00:00) range -> follow for 72h.
    for label, up in (("up", True), ("down", False)):
        events = {}
        for s in SYMBOLS:
            px = prices[s]
            stamps = px.index[(px.index.dayofweek == 0) & (px.index.hour == 23)]  # bar closing Tuesday 00:00
            hit = []
            for t in stamps:
                weekend = px.loc[t - pd.Timedelta(hours=71): t - pd.Timedelta(hours=24)]
                monday_close = px.loc[t, "close"]
                hit.append(monday_close > weekend["high"].max() if up else monday_close < weekend["low"].min())
            events[s] = pd.Series(np.where(hit, 1 if up else -1, 0), index=stamps)
        add(f"I7_weekend_range_break_{label}", "I7_WEEKEND_BREAK", series(events), 72)

    pvals = {r["hypothesis"]: r["p_value"] for r in results}
    bh = adjusted_pvalues(pvals, method="BH")
    for r in results:
        r["q_bh"] = bh[r["hypothesis"]]
    combined = dict(pvals)
    for path in args.earlier:
        combined.update({r["hypothesis"]: r["p_value"] for r in json.loads(Path(path).read_text(encoding="utf-8"))["results"]})
    every = adjusted_pvalues(combined, method="BH")
    for r in results:
        r["q_bh_all_screens"] = every[r["hypothesis"]]
    results.sort(key=lambda r: r["p_value"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="mechanism_screen_2023_daily_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                   window=dict(start=START, end_exclusive=END, previously_seen=True), hypotheses_tested=len(results),
                   tests_in_all_screens=len(combined), results=results)
    (out / "mechanism_screen_2023_daily.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# Screen 4 (daily-scale classics) {START} .. {END}, previously seen", "",
             f"{len(results)} fixed event sets, two-sided; q_BH within; q_all over {len(combined)} tests of all screens.", "",
             "| hypothesis | n | dir | gross | excess | net | t | q_BH | q_all | halves agree | long % |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in results:
        if r["status"] != "MEASURED":
            lines.append(f"| {r['hypothesis']} | {r['events']} | | | | | | | | {r['status']} | |")
            continue
        lines.append(f"| {r['hypothesis']} | {r['events']} | {r['direction']} | {r['mean_gross_bps']:.1f} | {r['mean_excess_bps']:.1f} | "
                     f"{r['directional_net_bps']:.1f} | {r['t_used']:.2f} | {r['q_bh']:.3f} | {r['q_bh_all_screens']:.3f} | "
                     f"{r['halves_agree']} | {100 * r['long_share']:.0f} |")
    (out / "mechanism_screen_2023_daily.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
