"""EXPLORATION: 5-minute microstructure effects under a MAKER entry model (not a registered run, not evidence).

Why: the 1h+ single-rule screens kept finding +40-50 bps gross effects that a 20 bps taker round trip
erased. Here the horizon is 30 min .. 3 h and entries are passive limits, which cuts the cost wall
to ~9 bps while charging the adverse selection that passive fills suffer.

Fixed before running (families and thresholds are literature-standard, not searched):
  R  short-term reversal: 15-min return beyond 3 sigma of the trailing week -> fade
  A  flow absorption: 15-min signed taker quote flow in the trailing week's extreme 1% while the
     15-min price move is in its smallest 30% -> against the aggressor
  M  flow momentum: 30-min flow in the extreme 1% with a same-sign 30-min move in its top 30% -> follow
  V  volume shock: 5-min quote volume >= 5x the trailing-week median with a top-1% absolute move -> fade
  F  funding settlement (00/08/16 UTC): enter 30 min before, against the last settled rate's crowded
     side; and enter at the settlement, with it (re-opening) -- 30-min hold
  L  BTC lead: BTC 5-min move beyond 3 sigma while the alt moved < 1 sigma -> alt follows, 15/30 min

Clock: a signal on 5-min bar t is known at its close; the order is placed for bar t+1.
  taker model: fill at open[t+1]; 20 bps round trip (5 fee + 5 slippage per side).
  maker model: limit at open[t+1]; filled only if the price trades THROUGH it inside bar t+1
               (long: low < limit, short: high > limit), else cancelled; maker 2 bps entry,
               taker exit 5 bps + 2 bps slippage = 9 bps round trip; returns from the limit price.
Exit at open[t+1+H] (taker). Events are declustered per symbol (no overlapping holds). "excess"
removes the same-side unconditional drift. Funding cash is ignored (holds <= 3 h). Windows:
discovery 2023-09-01 .. 2026-10-08 and replication 2022-01-01 .. 2023-09-01; BH over all sets
in the discovery window.

Usage: python tools/micro_5m_screen.py OUT_DIR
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
WINDOWS = {"discovery": ("2023-09-01", "2026-10-08"), "replication": ("2022-01-01", "2023-09-01")}
DATA_START = "2021-12-20"  # one trailing week of warm-up before the replication window
WEEK = 2016  # 5-min bars
TAKER_RT_BPS, MAKER_RT_BPS = 20.0, 9.0
NORMAL = __import__("statistics").NormalDist()


def load():
    bars = {}
    for s in SYMBOLS:
        d = pd.read_parquet(SNAP / f"historical/{s}USDT_5m.parquet")
        d.index = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_index()
        d = d[(d.index >= pd.Timestamp(DATA_START, tz="UTC")) & (d.index < pd.Timestamp(WINDOWS["discovery"][1], tz="UTC"))]
        bars[s] = d[["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "taker_sell_quote_volume"]].astype(float)
    common = bars["BTC"].index
    for s in SYMBOLS:
        common = common.intersection(bars[s].index)
    return {s: b.loc[common] for s, b in bars.items()}


def funding_rates():
    rates = {}
    for s in SYMBOLS:
        f = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet")
        f.index = pd.to_datetime(f["timestamp"], utc=True)
        rates[s] = f["funding_rate"].astype(float).sort_index()
    return rates


def rank(series, window=WEEK):
    return series.rolling(window, min_periods=window // 2).rank(pct=True).shift(0)


def zscore(series, window=WEEK):
    sd = series.rolling(window, min_periods=window // 2).std().shift(1)  # trailing, excludes the bar itself
    return series / sd


def event_sets(bars, rates):
    """name -> (events {symbol: Series(side) at signal bars}, horizon_bars, family)."""
    out = {}
    feats = {}
    for s, b in bars.items():
        r15 = b["close"].pct_change(3)
        r30 = b["close"].pct_change(6)
        flow15 = (b["taker_buy_quote_volume"] - b["taker_sell_quote_volume"]).rolling(3).sum() / b["quote_volume"].rolling(3).sum()
        flow30 = (b["taker_buy_quote_volume"] - b["taker_sell_quote_volume"]).rolling(6).sum() / b["quote_volume"].rolling(6).sum()
        r5 = b["close"].pct_change()
        feats[s] = dict(z15=zscore(r15), r15_rank=rank(r15.abs()), r30_rank=rank(r30.abs()), r30=r30,
                        f15_rank=rank(flow15), f30_rank=rank(flow30), z5=zscore(r5),
                        vol_mult=b["quote_volume"] / b["quote_volume"].rolling(WEEK, min_periods=WEEK // 2).median().shift(1),
                        r5_rank=rank(r5.abs()), r5=r5)
    for H in (6, 12, 36):
        for label, side in (("up_fade_short", -1), ("down_fade_long", 1)):
            out[f"R_reversal_{label}_h{H}"] = ({s: _side((feats[s]["z15"] >= 3) if side == -1 else (feats[s]["z15"] <= -3), side, bars[s])
                                                for s in SYMBOLS}, H, "R_REVERSAL")
        for label, side in (("buying_absorbed_short", -1), ("selling_absorbed_long", 1)):
            out[f"A_absorption_{label}_h{H}"] = ({s: _side(((feats[s]["f15_rank"] >= .99) if side == -1 else (feats[s]["f15_rank"] <= .01))
                                                           & (feats[s]["r15_rank"] <= .30), side, bars[s]) for s in SYMBOLS}, H, "A_ABSORPTION")
        for label, side in (("buy_follow_long", 1), ("sell_follow_short", -1)):
            out[f"M_flow_momentum_{label}_h{H}"] = ({s: _side((((feats[s]["f30_rank"] >= .99) & (feats[s]["r30"] > 0)) if side == 1 else
                                                               ((feats[s]["f30_rank"] <= .01) & (feats[s]["r30"] < 0))) & (feats[s]["r30_rank"] >= .70),
                                                              side, bars[s]) for s in SYMBOLS}, H, "M_FLOW_MOMENTUM")
        for label, side in (("spike_up_fade_short", -1), ("spike_down_fade_long", 1)):
            out[f"V_volume_shock_{label}_h{H}"] = ({s: _side((feats[s]["vol_mult"] >= 5) & (feats[s]["r5_rank"] >= .99)
                                                             & ((feats[s]["r5"] > 0) if side == -1 else (feats[s]["r5"] < 0)), side, bars[s])
                                                    for s in SYMBOLS}, H, "V_VOLUME_SHOCK")
    # Funding settlement: last settled rate known strictly before the decision bar's close.
    for label in ("pre_settlement_against_crowd", "at_settlement_with_crowd"):
        events = {}
        for s in SYMBOLS:
            b = bars[s]
            closes = b.index + pd.Timedelta(minutes=5)
            known = rates[s].reindex(closes, method="ffill")
            known.index = b.index
            # settlement instants at 00/08/16 UTC; the decision bar closes 30 min before (pre) or at (at) them
            minutes = b.index.hour * 60 + b.index.minute + 5
            target = minutes % 480 == (450 if label.startswith("pre") else 0)
            sign = np.sign(known.to_numpy())
            side = -sign if label.startswith("pre") else sign
            ok = target & (sign != 0)
            events[s] = pd.Series(side[ok], index=b.index[ok])
        out[f"F_funding_{label}_h6"] = (events, 6, "F_FUNDING_SETTLEMENT")
    for H in (3, 6):
        for label, side in (("up", 1), ("down", -1)):
            events = {}
            zb = feats["BTC"]["z5"]
            for s in ("ETH", "SOL"):
                quiet = feats[s]["z5"].abs() < 1
                hit = ((zb >= 3) if side == 1 else (zb <= -3)) & quiet
                events[s] = _side(hit, side, bars[s])
            out[f"L_btc_lead_{label}_h{H}"] = (events, H, "L_BTC_LEAD")
    return out


def _side(mask, side, frame):
    return pd.Series(side, index=frame.index[mask.fillna(False).to_numpy()])


def _decluster(positions, horizon):
    keep, last = [], -10**9
    for p in positions:
        if p >= last + horizon + 1:
            keep.append(p)
            last = p
    return np.array(keep, dtype=int)


def measure(bars, events, horizon, start, end):
    rows = []
    for s, ev in events.items():
        b = bars[s]
        index = b.index
        o, h, l = b["open"].to_numpy(), b["high"].to_numpy(), b["low"].to_numpy()
        window = (index >= pd.Timestamp(start, tz="UTC")) & (index < pd.Timestamp(end, tz="UTC"))
        for side in (-1, 1):
            chosen = ev[ev == side]
            positions = index.get_indexer(chosen.index)
            positions = positions[(positions >= 0) & window[positions]]
            positions = _decluster(np.sort(positions), horizon)
            positions = positions[positions + 1 + horizon < len(o)]
            if not len(positions):
                continue
            entry, exit_ = positions + 1, positions + 1 + horizon
            taker = side * (o[exit_] / o[entry] - 1) * 1e4
            filled = (l[entry] < o[entry]) if side == 1 else (h[entry] > o[entry])
            maker = np.where(filled, taker, np.nan)  # limit at the open, filled only when traded through
            every = np.flatnonzero(window)
            every = every[every + 1 + horizon < len(o)]
            drift = float((side * (o[every + 1 + horizon] / o[every + 1] - 1) * 1e4).mean())
            fill_drift = float(np.nanmean(np.where((l[every + 1] < o[every + 1]) if side == 1 else (h[every + 1] > o[every + 1]),
                                                   side * (o[every + 1 + horizon] / o[every + 1] - 1) * 1e4, np.nan)))
            for k, p in enumerate(positions):
                rows.append(dict(symbol=s, side=side, day=index[p].floor("D"), taker=taker[k], taker_excess=taker[k] - drift,
                                 maker=maker[k], maker_excess=maker[k] - fill_drift, filled=bool(filled[k])))
    return rows


def summarize(name, family, rows, split):
    out = dict(set=name, family=family, events=len(rows))
    if len(rows) < 30:
        return dict(out, status="TOO_FEW_EVENTS", p_value=1.0)
    frame = pd.DataFrame(rows)
    filled = frame[frame.filled]

    def day_t(values, days):
        """t of the EVENT-weighted mean (each trade is one equal-size position) with day-clustered errors."""
        x = values.to_numpy(dtype=float)
        if len(x) < 3:
            return 0.0
        residual = pd.Series(x - x.mean(), index=days.to_numpy()).groupby(level=0).sum().to_numpy()
        clusters = len(residual)
        if clusters < 3:
            return 0.0
        variance = (residual ** 2).sum() / len(x) ** 2 * clusters / (clusters - 1)
        return float(x.mean() / math.sqrt(variance)) if variance > 0 else 0.0
    t_maker = day_t(filled["maker_excess"], filled["day"]) if len(filled) > 2 else 0.0
    halves = [filled[filled.day < split]["maker_excess"].mean(), filled[filled.day >= split]["maker_excess"].mean()]
    return dict(out, status="MEASURED", fill_rate=float(frame.filled.mean()),
                taker_excess_bps=float(frame.taker_excess.mean()), taker_net_bps=float(frame.taker.mean() - TAKER_RT_BPS),
                taker_t=day_t(frame.taker_excess, frame.day),
                maker_excess_bps=float(filled.maker_excess.mean()), maker_gross_bps=float(filled.maker.mean()),
                maker_net_bps=float(filled.maker.mean() - MAKER_RT_BPS), maker_t=t_maker,
                p_value=float(2 * (1 - NORMAL.cdf(abs(t_maker)))),
                halves_maker_excess_bps=[None if pd.isna(x) else float(x) for x in halves],
                halves_agree=bool(all(pd.notna(halves)) and np.sign(halves[0]) == np.sign(halves[1])),
                symbols=sorted(set(frame.symbol)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    bars = load()
    sets = event_sets(bars, funding_rates())
    results = {}
    for window, (start, end) in WINDOWS.items():
        split = pd.Timestamp(start, tz="UTC") + (pd.Timestamp(end, tz="UTC") - pd.Timestamp(start, tz="UTC")) / 2
        results[window] = [summarize(name, family, measure(bars, events, H, start, end), split)
                           for name, (events, H, family) in sets.items()]
    pvals = {r["set"]: r["p_value"] for r in results["discovery"]}
    bh = adjusted_pvalues(pvals, method="BH")
    replication = {r["set"]: r for r in results["replication"]}
    for r in results["discovery"]:
        r["q_bh"] = bh[r["set"]]
        rep = replication[r["set"]]
        r["replication_maker_excess_bps"] = rep.get("maker_excess_bps")
        r["replication_maker_t"] = rep.get("maker_t")
        r["replicates_sign"] = bool(rep.get("status") == "MEASURED" and r.get("status") == "MEASURED"
                                    and np.sign(rep["maker_excess_bps"]) == np.sign(r["maker_excess_bps"]))
    ordered = sorted(results["discovery"], key=lambda r: r["p_value"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(schema_version="micro_5m_screen_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", windows=WINDOWS,
                   costs=dict(taker_round_trip_bps=TAKER_RT_BPS, maker_round_trip_bps=MAKER_RT_BPS),
                   sets_tested=len(ordered), discovery=ordered, replication=results["replication"])
    (out / "micro_5m_screen.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    lines = [f"# 5m microstructure screen (maker entry model) — {len(ordered)} fixed sets", "",
             "excess = vs same-side drift (maker: vs drift of filled bars); net = gross - round-trip cost; t = event mean / day-clustered SE.", "",
             "| set | n | fill % | taker net | maker excess | maker net | t | q_BH | halves | repl. maker excess | repl. t |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in ordered:
        if r["status"] != "MEASURED":
            lines.append(f"| {r['set']} | {r['events']} | | | | | | | {r['status']} | | |")
            continue
        rep_e = r["replication_maker_excess_bps"]
        rep_t = r["replication_maker_t"]
        lines.append(f"| {r['set']} | {r['events']} | {100 * r['fill_rate']:.0f} | {r['taker_net_bps']:.1f} | {r['maker_excess_bps']:.1f} | "
                     f"{r['maker_net_bps']:.1f} | {r['maker_t']:.2f} | {r['q_bh']:.3f} | {r['halves_agree']} | "
                     f"{'' if rep_e is None else f'{rep_e:.1f}'} | {'' if rep_t is None else f'{rep_t:.2f}'} |")
    (out / "micro_5m_screen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
