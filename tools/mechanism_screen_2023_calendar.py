"""EXPLORATION screen 3: trend refinements, calendar/expiry flows, session reversal, OI build-up (not evidence).

Same clock, declustering, funding cash, costs and two-sided tests as
``tools/mechanism_screen_2023.py``. Every event set is fixed here before
running. q values are reported within this screen and across all screens
(pass the earlier screens' JSON files).

Usage: python tools/mechanism_screen_2023_calendar.py OUT_DIR [--earlier A.json B.json ...]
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
sys.path.insert(0, str(ROOT / "tools"))
from mechanism_screen_2023 import END, START, SYMBOLS, load, signed_rows, summarize  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402


def on_grid(index, hours=4):
    return ((index.hour + 1) % hours) == 0


def last_friday(stamp):
    month_end = (stamp + pd.offsets.MonthEnd(0)).normalize()
    return month_end - pd.Timedelta(days=(month_end.dayofweek - 4) % 7)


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

    closes = {s: prices[s]["close"] for s in SYMBOLS}

    # H1 trend ensemble: 7d, 30d and 90d returns agree; follow on a 4h grid.
    for horizon in (72, 168):
        events = {}
        for s in SYMBOLS:
            c = closes[s]
            signs = [np.sign(c / c.shift(d * 24) - 1) for d in (7, 30, 90)]
            agree = (signs[0] == signs[1]) & (signs[1] == signs[2]) & (signs[0] != 0)
            side = signs[0].where(agree & on_grid(c.index), 0).fillna(0)
            events[s] = side[side.fillna(0) != 0].astype(int)
        add("H1_trend_ensemble_7_30_90", "H1_TREND_ENSEMBLE", events, horizon)

    # H2 alt trend confirmed by relative strength vs BTC (30d own return and 30d alt/BTC ratio agree).
    for horizon in (72, 168):
        events = {}
        for s in ("ETH", "SOL"):
            c = closes[s]
            own = np.sign(c / c.shift(720) - 1)
            ratio = np.log(c) - np.log(closes["BTC"])
            rel = np.sign(ratio - ratio.shift(720))
            side = own.where((own == rel) & (own != 0) & on_grid(c.index), 0).fillna(0)
            events[s] = side[side.fillna(0) != 0].astype(int)
        add("H2_alt_trend_with_relative_strength", "H2_RELATIVE_STRENGTH_TREND", events, horizon)

    # H3 trend split by volatility regime: 30d realised vol below / above its 180d median.
    for label, calm in (("calm", True), ("turbulent", False)):
        events = {}
        for s in SYMBOLS:
            c = closes[s]
            sign = np.sign(c / c.shift(720) - 1)
            vol = c.pct_change().rolling(720).std()
            regime = vol <= vol.rolling(4320, min_periods=2160).median() if calm else vol > vol.rolling(4320, min_periods=2160).median()
            side = sign.where(regime & on_grid(c.index) & (sign != 0), 0).fillna(0)
            events[s] = side[side.fillna(0) != 0].astype(int)
        add(f"H3_trend_{label}_regime", "H3_VOL_REGIME_TREND", events, 168)

    # H4 expiry flows: fade the pre-expiry week's move after the 08:00 UTC Friday expiry
    # (signal = the bar closing at 08:00, i.e. opening 07:00). Monthly = last Friday; weekly = every other Friday.
    fridays = index[(index.dayofweek == 4) & (index.hour == 7)]
    monthly = fridays[[t.normalize() == last_friday(t) for t in fridays]]
    weekly = fridays.difference(monthly)
    for label, stamps, horizons in (("monthly", monthly, (24, 72)), ("weekly", weekly, (24,))):
        for horizon in horizons:
            events = {}
            for s in SYMBOLS:
                c = closes[s]
                week = (c / c.shift(168) - 1).reindex(stamps)
                events[s] = pd.Series(-np.sign(week), index=stamps).fillna(0).astype(int)
            add(f"H4_{label}_expiry_fade_week", "H4_EXPIRY", events, horizon)

    # H5 turn of month: LONG from the last day's 00:00 UTC open (signal bar 23:00 the day before) for 72h.
    days = index[index.hour == 23]
    turn = days[[(t + pd.Timedelta(hours=1)).normalize() == (t + pd.Timedelta(hours=1) + pd.offsets.MonthEnd(0)).normalize() for t in days]]
    add("H5_turn_of_month_long", "H5_TURN_OF_MONTH", {s: pd.Series(1, index=turn) for s in SYMBOLS}, 72)

    # H6 day of week: LONG for the UTC day (signal = bar closing at 00:00).
    for label, dow in (("monday", 6), ("sunday", 5)):  # bar opening 23:00 on the previous day
        stamps = index[(index.dayofweek == dow) & (index.hour == 23)]
        add(f"H6_{label}_long", "H6_DAY_OF_WEEK", {s: pd.Series(1, index=stamps) for s in SYMBOLS}, 24)

    # H7 US-open reversal: the 00:00 -> 13:00 UTC move beyond 1 sigma (60 days) is faded at 13:00 for 8h.
    for label, up in (("up", True), ("down", False)):
        events = {}
        for s in SYMBOLS:
            c = closes[s]
            stamps = c.index[c.index.hour == 12]  # bar closing 13:00
            move = (c.loc[stamps] / c.shift(13).loc[stamps] - 1)
            sigma = move.rolling(60, min_periods=30).std().shift(1)
            hit = (move >= sigma) if up else (move <= -sigma)
            events[s] = pd.Series(-1 if up else 1, index=stamps[hit.fillna(False).to_numpy()])
        add(f"H7_us_open_fade_session_{label}", "H7_SESSION_REVERSAL", events, 8)

    # H8 OI build-up in a flat market: 72h OI change z >= 2 while |72h return z| <= 0.5; side LONG (reversed = short).
    for horizon in (24, 72):
        events = {}
        for s in SYMBOLS:
            oi = metrics[s]["sum_open_interest"].pct_change(72)
            zo = (oi - oi.rolling(720, min_periods=360).mean()) / oi.rolling(720, min_periods=360).std()
            r = closes[s].pct_change(72)
            zr = r / r.rolling(720, min_periods=360).std()
            hit = (zo >= 2) & (zr.abs() <= .5)
            events[s] = pd.Series(1, index=index[hit.fillna(False).to_numpy()])
        add("H8_oi_buildup_flat_price", "H8_OI_BUILDUP", events, horizon, note="direction learned two-sided")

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
    payload = dict(schema_version="mechanism_screen_2023_calendar_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
                   window=dict(start=START, end_exclusive=END, previously_seen=True), hypotheses_tested=len(results),
                   tests_in_all_screens=len(combined), results=results)
    (out / "mechanism_screen_2023_calendar.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# Screen 3 (trend refinements, calendar, session, OI build-up) {START} .. {END}, previously seen", "",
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
    (out / "mechanism_screen_2023_calendar.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
