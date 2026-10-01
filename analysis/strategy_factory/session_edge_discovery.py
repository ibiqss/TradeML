# -*- coding: utf-8 -*-
"""Session/range-transfer edge discovery for SOLUSDT 1h.

Frozen candidates only. Tests whether Asia range, Europe/US opens, and
session-transition failures create a repeatable SOL 1h edge.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


MIN_EVENTS = 100
MIN_EVENTS_PER_30D = 8.0
NULL_RUNS = 300
HORIZON = 16
MFE_HORIZON = 8
MIN_MFE_MAE = 1.2
TOTAL_COST_BPS = 20.0


@dataclass(frozen=True)
class Candidate:
    name: str
    side: str
    trapped_actor: str
    pressure_source: str
    observable_signal: str
    release_trigger: str
    trade: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def build_frame(data_dir: str | Path = "data/historical") -> pd.DataFrame:
    df = pd.read_parquet(Path(data_dir) / "SOLUSDT_1h.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    df["date"] = df.index.date
    df["hour"] = df.index.hour
    df["session"] = np.select([df["hour"] < 8, df["hour"] < 16], ["Asia", "Europe"], default="US")
    df["ema55"] = _ema(df["close"], 55)
    df["ema200"] = _ema(df["close"], 200)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.rolling(14, min_periods=14).mean()
    df["range"] = (df["high"] - df["low"]).replace(0.0, np.nan)
    df["close_location"] = ((df["close"] - df["low"]) / df["range"]).clip(0, 1).fillna(0.5)
    df["rvol20"] = _safe_div(df["volume"], df["volume"].rolling(20, min_periods=5).mean())
    df["range_expansion"] = _safe_div(df["range"], df["range"].rolling(20, min_periods=5).mean())
    df["ret4"] = df["close"].pct_change(4)

    asia = df[df["session"] == "Asia"].groupby("date").agg(
        asia_high=("high", "max"),
        asia_low=("low", "min"),
        asia_close=("close", "last"),
        asia_open=("open", "first"),
        asia_volume=("volume", "sum"),
    )
    asia["asia_range_pct"] = (asia["asia_high"] - asia["asia_low"]) / asia["asia_close"]
    df = df.join(asia, on="date")
    df["asia_mid"] = (df["asia_high"] + df["asia_low"]) / 2.0
    df["asia_trend"] = np.sign(asia["asia_close"] - asia["asia_open"]).reindex(df["date"]).to_numpy()

    prev_day = df.groupby("date").agg(prev_high=("high", "max"), prev_low=("low", "min"), prev_close=("close", "last"))
    prev_day = prev_day.shift(1)
    df = df.join(prev_day, on="date")
    return df


def candidates() -> list[Candidate]:
    c: list[Candidate] = []

    def add(name, side, actor, pressure, signal, trigger, trade, fn):
        c.append(Candidate(name, side, actor, pressure, signal, trigger, trade, fn))

    europe = lambda f: (f.hour >= 8) & (f.hour <= 11)
    us_open = lambda f: (f.hour >= 16) & (f.hour <= 19)
    late_us = lambda f: (f.hour >= 20) & (f.hour <= 23)

    add("europe_asia_high_breakout_long", "LONG", "Asia-range shorts", "Europe opens and accepts above Asia high", "asia_high, rvol20, taker_buy_ratio", "08-11 UTC close > Asia high, rvol20>1.1, taker_buy_ratio>0.53", "LONG continuation", lambda f: europe(f) & (f.close > f.asia_high) & (f.rvol20 > 1.1) & (f.taker_buy_ratio > 0.53))
    add("europe_asia_low_breakdown_short", "SHORT", "Asia-range longs", "Europe opens and accepts below Asia low", "asia_low, rvol20, taker_buy_ratio", "08-11 UTC close < Asia low, rvol20>1.1, taker_buy_ratio<0.47", "SHORT continuation", lambda f: europe(f) & (f.close < f.asia_low) & (f.rvol20 > 1.1) & (f.taker_buy_ratio < 0.47))
    add("europe_asia_high_reject_short", "SHORT", "Europe breakout buyers", "Asia high sweep fails during Europe", "asia_high, close_location, delta_ratio", "08-11 UTC high > Asia high, close < Asia high, close_location<0.4", "SHORT failed breakout", lambda f: europe(f) & (f.high > f.asia_high) & (f.close < f.asia_high) & (f.close_location < 0.40) & (f.delta_ratio < 0.05))
    add("europe_asia_low_reclaim_long", "LONG", "Europe breakdown sellers", "Asia low sweep fails during Europe", "asia_low, close_location, delta_ratio", "08-11 UTC low < Asia low, close > Asia low, close_location>0.6", "LONG failed breakdown", lambda f: europe(f) & (f.low < f.asia_low) & (f.close > f.asia_low) & (f.close_location > 0.60) & (f.delta_ratio > -0.05))
    add("us_continues_europe_up_long", "LONG", "US under-positioned longs", "US follows Europe upside acceptance", "asia_high, ema55, rvol20", "16-19 UTC close>Asia high and EMA55>EMA200 and rvol20>1", "LONG US continuation", lambda f: us_open(f) & (f.close > f.asia_high) & (f.ema55 > f.ema200) & (f.rvol20 > 1.0))
    add("us_continues_europe_down_short", "SHORT", "US under-positioned shorts", "US follows Europe downside acceptance", "asia_low, ema55, rvol20", "16-19 UTC close<Asia low and EMA55<EMA200 and rvol20>1", "SHORT US continuation", lambda f: us_open(f) & (f.close < f.asia_low) & (f.ema55 < f.ema200) & (f.rvol20 > 1.0))
    add("us_fades_asia_high_long_failure_short", "SHORT", "late US breakout buyers", "US high extension loses close location", "asia_high, close_location, range_expansion", "20-23 UTC high>Asia high, close_location<0.35, range_expansion>1", "SHORT late-session fade", lambda f: late_us(f) & (f.high > f.asia_high) & (f.close_location < 0.35) & (f.range_expansion > 1.0))
    add("us_fades_asia_low_short_failure_long", "LONG", "late US breakdown sellers", "US low extension loses downside close", "asia_low, close_location, range_expansion", "20-23 UTC low<Asia low, close_location>0.65, range_expansion>1", "LONG late-session fade", lambda f: late_us(f) & (f.low < f.asia_low) & (f.close_location > 0.65) & (f.range_expansion > 1.0))
    add("prev_day_high_accept_long", "LONG", "prior-day high shorts", "price accepts above previous day high", "prev_high, rvol20, taker_buy_ratio", "close > previous day high, rvol20>1.2, taker_buy_ratio>0.55", "LONG daily level continuation", lambda f: (f.close > f.prev_high) & (f.rvol20 > 1.2) & (f.taker_buy_ratio > 0.55))
    add("prev_day_low_accept_short", "SHORT", "prior-day low longs", "price accepts below previous day low", "prev_low, rvol20, taker_buy_ratio", "close < previous day low, rvol20>1.2, taker_buy_ratio<0.45", "SHORT daily level continuation", lambda f: (f.close < f.prev_low) & (f.rvol20 > 1.2) & (f.taker_buy_ratio < 0.45))
    add("prev_day_high_reject_short", "SHORT", "prior-day high breakout buyers", "previous day high sweep rejects", "prev_high, close_location, delta_ratio", "high > prev high, close < prev high, close_location<0.4", "SHORT daily level rejection", lambda f: (f.high > f.prev_high) & (f.close < f.prev_high) & (f.close_location < 0.40) & (f.delta_ratio < 0.05))
    add("prev_day_low_reclaim_long", "LONG", "prior-day low breakdown sellers", "previous day low sweep reclaims", "prev_low, close_location, delta_ratio", "low < prev low, close > prev low, close_location>0.6", "LONG daily level reclaim", lambda f: (f.low < f.prev_low) & (f.close > f.prev_low) & (f.close_location > 0.60) & (f.delta_ratio > -0.05))
    return c


def _events(frame: pd.DataFrame, sig: pd.Series) -> pd.Index:
    m = sig.fillna(False).astype(bool).copy()
    m.iloc[-(HORIZON + 1) :] = False
    return frame.index[m]


def _forward(frame: pd.DataFrame, ev: pd.Index, side: str) -> pd.Series:
    direction = 1 if side == "LONG" else -1
    entry = frame["open"].shift(-1)
    ret = ((frame["close"].shift(-HORIZON) - entry) / entry) * 10000 * direction
    return ret.reindex(ev).dropna()


def _null(frame: pd.DataFrame, sig: pd.Series, side: str) -> dict[str, Any]:
    mask = sig.fillna(False).astype(bool).copy()
    mask.iloc[-(HORIZON + 1) :] = False
    n = int(mask.sum())
    arr = mask.to_numpy()
    real = _forward(frame, frame.index[mask], side)
    rng = np.random.default_rng(1337)
    means = []
    for _ in range(NULL_RUNS):
        shift = int(rng.integers(1, max(len(arr) - HORIZON - 1, 2)))
        rolled = pd.Series(np.roll(arr, shift), index=frame.index)
        rolled.iloc[-(HORIZON + 1) :] = False
        vals = _forward(frame, frame.index[rolled], side)
        if len(vals) > n:
            vals = vals.iloc[:n]
        means.append(float(vals.mean()) if len(vals) else np.nan)
    ns = pd.Series(means).dropna()
    real_mean = float(real.mean()) if len(real) else np.nan
    p90 = float(ns.quantile(0.90)) if len(ns) else None
    return {
        "real_mean_bps": real_mean,
        "p10": float(ns.quantile(0.10)) if len(ns) else None,
        "p50": float(ns.quantile(0.50)) if len(ns) else None,
        "p90": p90,
        "passed": bool(np.isfinite(real_mean) and p90 is not None and real_mean > p90),
    }


def _mfe_mae(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any]:
    entry = frame["open"].shift(-1)
    mfes, maes = [], []
    for loc in frame.index.get_indexer(ev):
        if loc < 0 or loc + MFE_HORIZON >= len(frame):
            continue
        ep = float(entry.iloc[loc])
        w = frame.iloc[loc + 1 : loc + MFE_HORIZON + 1]
        if side == "LONG":
            mfe = (float(w["high"].max()) - ep) / ep * 10000
            mae = (ep - float(w["low"].min())) / ep * 10000
        else:
            mfe = (ep - float(w["low"].min())) / ep * 10000
            mae = (float(w["high"].max()) - ep) / ep * 10000
        mfes.append(max(0, mfe))
        maes.append(max(0, mae))
    avg_mfe = float(np.mean(mfes)) if mfes else None
    avg_mae = float(np.mean(maes)) if maes else None
    return {"avg_mfe_bps": avg_mfe, "avg_mae_bps": avg_mae, "ratio": float(avg_mfe / avg_mae) if avg_mfe is not None and avg_mae and avg_mae > 0 else None}


def _year_stats(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any]:
    vals = _forward(frame, ev, side)
    rows = pd.DataFrame({"ret": vals}, index=vals.index)
    rows["year"] = rows.index.year
    return {str(y): {"n": int(len(g)), "mean_bps": float(g.ret.mean()), "hit_rate": float((g.ret > 0).mean())} for y, g in rows.groupby("year")}


def _cadence(frame: pd.DataFrame, n: int) -> dict[str, Any]:
    days = float((frame.index.max() - frame.index.min()) / pd.Timedelta(days=1))
    per30 = n / days * 30 if days > 0 else 0
    return {"coverage_days": days, "events_per_30d": per30, "active_frequency_pass": per30 >= MIN_EVENTS_PER_30D}


def evaluate(frame: pd.DataFrame, c: Candidate) -> dict[str, Any]:
    sig = c.fn(frame)
    ev = _events(frame, sig)
    fwd = _forward(frame, ev, c.side)
    null = _null(frame, sig, c.side)
    mm = _mfe_mae(frame, ev, c.side)
    years = _year_stats(frame, ev, c.side)
    cad = _cadence(frame, len(ev))
    positive_years = sum(1 for v in years.values() if v["n"] >= 10 and v["hit_rate"] > 0.5)
    serious_neg = any(v["n"] >= 10 and v["mean_bps"] < -10 for v in years.values())
    failed = []
    if len(ev) < MIN_EVENTS:
        failed.append("event_count_below_min")
    if not cad["active_frequency_pass"]:
        failed.append("cadence_below_min")
    if not null["passed"]:
        failed.append("null_failed")
    if mm["ratio"] is None or mm["ratio"] < MIN_MFE_MAE:
        failed.append("mfe_mae_failed")
    if positive_years < 2:
        failed.append("year_hit_rate_failed")
    if serious_neg:
        failed.append("serious_negative_year")
    return {
        "name": c.name,
        "side": c.side,
        "definition": {
            "trapped_actor": c.trapped_actor,
            "pressure_source": c.pressure_source,
            "observable_signal": c.observable_signal,
            "release_trigger": c.release_trigger,
            "trade": c.trade,
        },
        "decision": "DEVAM" if not failed else "KILL",
        "failed": failed,
        "events": int(len(ev)),
        "cadence": cad,
        "forward_16": {"mean_bps": float(fwd.mean()) if len(fwd) else None, "median_bps": float(fwd.median()) if len(fwd) else None, "hit_rate": float((fwd > 0).mean()) if len(fwd) else None},
        "null": null,
        "mfe_mae": mm,
        "year_stats": years,
    }


def build_report() -> dict[str, Any]:
    frame = build_frame()
    results = [evaluate(frame, c) for c in candidates()]
    return {
        "schema_version": "session_edge_discovery_v1",
        "report": "SOL_1H_SESSION_EDGE_DISCOVERY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {"rows": int(len(frame)), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()},
        "gates": {"min_events": MIN_EVENTS, "min_events_per_30d": MIN_EVENTS_PER_30D, "null_runs": NULL_RUNS, "mfe_mae_min": MIN_MFE_MAE},
        "results": results,
        "summary": {"passed": [r["name"] for r in results if r["decision"] == "DEVAM"], "killed": [r["name"] for r in results if r["decision"] == "KILL"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/session_edge_discovery_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | passed={len(report['summary']['passed'])} killed={len(report['summary']['killed'])}")
    for r in report["results"]:
        print(f"{r['name']}: {r['decision']} | events={r['events']} | per30={r['cadence']['events_per_30d']:.2f} | real={r['null']['real_mean_bps']:.2f} p90={r['null']['p90']:.2f} | mfe/mae={r['mfe_mae']['ratio']} | failed={','.join(r['failed'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
