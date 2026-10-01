# -*- coding: utf-8 -*-
"""Autonomous fixed-candidate edge discovery for SOLUSDT 1h.

This is not an optimizer. It evaluates a frozen library of mechanism-shaped
conditions and kills anything that fails sample, cadence, null, MFE/MAE, or year
robustness gates.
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
MIN_TRADES_PER_30D = 8.0
NULL_RUNS = 300
HORIZON = 16
MFE_HORIZON = 8
MIN_MFE_MAE = 1.20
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


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _rolling_rank(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(20, window // 2)).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1],
        raw=False,
    )


def _load(path: str | Path) -> pd.DataFrame:
    item = Path(path)
    return pd.read_parquet(item) if item.exists() else pd.DataFrame()


def _index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def _join_asof(left: pd.DataFrame, right: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if right.empty:
        for col in cols:
            left[col] = np.nan
        return left
    lhs = left.reset_index(names="timestamp").sort_values("timestamp")
    rhs = right.reset_index(names="timestamp").sort_values("timestamp")[["timestamp", *cols]]
    return pd.merge_asof(lhs, rhs, on="timestamp", direction="backward").set_index("timestamp").reindex(left.index)


def build_frame(
    data_dir: str | Path = "data/historical",
    futures_dir: str | Path = "data/futures_context",
) -> pd.DataFrame:
    data_dir = Path(data_dir)
    futures_dir = Path(futures_dir)
    df = _index(_load(data_dir / "SOLUSDT_1h.parquet"))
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
    df["atr_pct"] = df["atr14"] / df["close"]
    df["atr_rank_240"] = _rolling_rank(df["atr_pct"], 240)
    df["ema21"] = _ema(df["close"], 21)
    df["ema55"] = _ema(df["close"], 55)
    df["ema200"] = _ema(df["close"], 200)
    df["ema55_slope_8"] = df["ema55"].pct_change(8)
    df["range"] = (df["high"] - df["low"]).replace(0.0, np.nan)
    df["close_location"] = ((df["close"] - df["low"]) / df["range"]).clip(0, 1).fillna(0.5)
    df["vwap96"] = (df["close"] * df["volume"]).rolling(96, min_periods=20).sum() / df["volume"].rolling(96, min_periods=20).sum()
    df["vwap_z"] = (df["close"] - df["vwap96"]) / df["close"].rolling(96, min_periods=20).std()
    df["rvol20"] = _safe_div(df["volume"], df["volume"].rolling(20, min_periods=5).mean())
    df["range_expansion"] = _safe_div(df["range"], df["range"].rolling(20, min_periods=5).mean())
    df["high20_prev"] = df["high"].rolling(20, min_periods=20).max().shift(1)
    df["low20_prev"] = df["low"].rolling(20, min_periods=20).min().shift(1)
    df["high50_prev"] = df["high"].rolling(50, min_periods=50).max().shift(1)
    df["low50_prev"] = df["low"].rolling(50, min_periods=50).min().shift(1)
    df["delta3"] = df["delta_ratio"].rolling(3, min_periods=3).sum()
    df["delta8"] = df["delta_ratio"].rolling(8, min_periods=8).sum()
    df["ret4"] = df["close"].pct_change(4)
    df["ret16"] = df["close"].pct_change(16)

    premium = _index(_load(futures_dir / "SOLUSDT_premium_index_1h.parquet"))
    if not premium.empty:
        df = _join_asof(df, premium[["premium_index_close"]], ["premium_index_close"])
    else:
        df["premium_index_close"] = np.nan
    df["premium_bps"] = df["premium_index_close"] * 10000.0
    df["premium_z96"] = (df["premium_bps"] - df["premium_bps"].rolling(96, min_periods=50).mean()) / df["premium_bps"].rolling(96, min_periods=50).std()
    df["premium_delta4"] = df["premium_bps"].diff(4)

    funding = _index(_load(futures_dir / "SOLUSDT_funding.parquet"))
    if not funding.empty:
        df = _join_asof(df, funding[["funding_rate"]], ["funding_rate"])
    else:
        df["funding_rate"] = np.nan
    return df


def candidates() -> list[Candidate]:
    c: list[Candidate] = []
    def add(name, side, actor, pressure, signal, trigger, trade, fn):
        c.append(Candidate(name, side, actor, pressure, signal, trigger, trade, fn))

    add("trend_breakout_acceptance_long", "LONG", "late shorts", "uptrend breakout with volume and taker buy dominance", "close, high20_prev, rvol20, taker_buy_ratio", "close > prior 20h high, ema55>ema200, rvol20>1.2, taker_buy_ratio>0.55", "LONG continuation", lambda f: (f.close > f.high20_prev) & (f.ema55 > f.ema200) & (f.rvol20 > 1.2) & (f.taker_buy_ratio > 0.55))
    add("trend_breakout_acceptance_short", "SHORT", "late longs", "downtrend breakdown with volume and taker sell dominance", "close, low20_prev, rvol20, taker_buy_ratio", "close < prior 20h low, ema55<ema200, rvol20>1.2, taker_buy_ratio<0.45", "SHORT continuation", lambda f: (f.close < f.low20_prev) & (f.ema55 < f.ema200) & (f.rvol20 > 1.2) & (f.taker_buy_ratio < 0.45))
    add("failed_breakdown_reclaim_long", "LONG", "breakdown sellers", "low sweep fails and buyers reclaim range", "low20_prev, close_location, delta_ratio", "low < low20_prev and close > low20_prev, close_location>0.65, delta_ratio>0", "LONG reversal", lambda f: (f.low < f.low20_prev) & (f.close > f.low20_prev) & (f.close_location > 0.65) & (f.delta_ratio > 0))
    add("failed_breakout_reject_short", "SHORT", "breakout buyers", "high sweep fails and sellers reject range", "high20_prev, close_location, delta_ratio", "high > high20_prev and close < high20_prev, close_location<0.35, delta_ratio<0", "SHORT reversal", lambda f: (f.high > f.high20_prev) & (f.close < f.high20_prev) & (f.close_location < 0.35) & (f.delta_ratio < 0))
    add("flow_continuation_long", "LONG", "under-positioned longs", "aggressive buy flow plus strong close", "delta_ratio, taker_buy_ratio, close_location, rvol20", "delta_ratio>0.12, taker_buy_ratio>0.57, close_location>0.7, rvol20>1", "LONG flow continuation", lambda f: (f.delta_ratio > 0.12) & (f.taker_buy_ratio > 0.57) & (f.close_location > 0.70) & (f.rvol20 > 1.0))
    add("flow_continuation_short", "SHORT", "under-positioned shorts", "aggressive sell flow plus weak close", "delta_ratio, taker_buy_ratio, close_location, rvol20", "delta_ratio<-0.12, taker_buy_ratio<0.43, close_location<0.3, rvol20>1", "SHORT flow continuation", lambda f: (f.delta_ratio < -0.12) & (f.taker_buy_ratio < 0.43) & (f.close_location < 0.30) & (f.rvol20 > 1.0))
    add("vwap_snapback_long", "LONG", "stretched shorts", "price far below 96h VWAP with buyer recovery", "vwap_z, close_location, delta_ratio", "vwap_z<-2, close_location>0.55, delta_ratio>-0.05", "LONG mean reversion", lambda f: (f.vwap_z < -2.0) & (f.close_location > 0.55) & (f.delta_ratio > -0.05))
    add("vwap_snapback_short", "SHORT", "stretched longs", "price far above 96h VWAP with seller recovery", "vwap_z, close_location, delta_ratio", "vwap_z>2, close_location<0.45, delta_ratio<0.05", "SHORT mean reversion", lambda f: (f.vwap_z > 2.0) & (f.close_location < 0.45) & (f.delta_ratio < 0.05))
    add("premium_reclaim_long", "LONG", "perp discount sellers", "premium is extreme negative then improving while price above EMA55", "premium_z96, premium_delta4, ema55", "premium_z96<-1.5, premium_delta4>0, close>ema55", "LONG premium normalization", lambda f: (f.premium_z96 < -1.5) & (f.premium_delta4 > 0) & (f.close > f.ema55))
    add("premium_reject_short", "SHORT", "perp premium buyers", "premium is extreme positive then falling while price below EMA55", "premium_z96, premium_delta4, ema55", "premium_z96>1.5, premium_delta4<0, close<ema55", "SHORT premium normalization", lambda f: (f.premium_z96 > 1.5) & (f.premium_delta4 < 0) & (f.close < f.ema55))
    add("compression_breakout_long", "LONG", "compressed sellers", "low ATR compression releases upward with flow", "atr_rank_240, range_expansion, high20_prev, delta_ratio", "atr_rank<0.35, close>high20_prev, range_expansion>1.2, delta_ratio>0", "LONG expansion", lambda f: (f.atr_rank_240 < 0.35) & (f.close > f.high20_prev) & (f.range_expansion > 1.2) & (f.delta_ratio > 0))
    add("compression_breakout_short", "SHORT", "compressed buyers", "low ATR compression releases downward with flow", "atr_rank_240, range_expansion, low20_prev, delta_ratio", "atr_rank<0.35, close<low20_prev, range_expansion>1.2, delta_ratio<0", "SHORT expansion", lambda f: (f.atr_rank_240 < 0.35) & (f.close < f.low20_prev) & (f.range_expansion > 1.2) & (f.delta_ratio < 0))
    add("funding_discount_long", "LONG", "negative funding shorts", "shorts pay while premium improves and trend holds", "funding_rate, premium_delta4, ema55", "funding<0, premium_delta4>0, close>ema55", "LONG squeeze", lambda f: (f.funding_rate < 0) & (f.premium_delta4 > 0) & (f.close > f.ema55))
    add("funding_premium_short", "SHORT", "positive funding longs", "longs pay while premium worsens and trend weak", "funding_rate, premium_delta4, ema55", "funding>0, premium_delta4<0, close<ema55", "SHORT unwind", lambda f: (f.funding_rate > 0) & (f.premium_delta4 < 0) & (f.close < f.ema55))
    add("trend_pullback_flow_long", "LONG", "pullback shorts", "uptrend pullback to EMA21/VWAP gets bought", "ema21, vwap96, taker_buy_ratio", "ema55>ema200, close near ema21/vwap, taker_buy_ratio>0.55", "LONG pullback", lambda f: (f.ema55 > f.ema200) & (((f.close - f.ema21).abs() / f.ema21) < 0.012) & (((f.close - f.vwap96).abs() / f.close) < 0.015) & (f.taker_buy_ratio > 0.55))
    add("trend_pullback_flow_short", "SHORT", "pullback longs", "downtrend pullback to EMA21/VWAP gets sold", "ema21, vwap96, taker_buy_ratio", "ema55<ema200, close near ema21/vwap, taker_buy_ratio<0.45", "SHORT pullback", lambda f: (f.ema55 < f.ema200) & (((f.close - f.ema21).abs() / f.ema21) < 0.012) & (((f.close - f.vwap96).abs() / f.close) < 0.015) & (f.taker_buy_ratio < 0.45))
    return c


def events(frame: pd.DataFrame, signal: pd.Series) -> pd.Index:
    sig = signal.fillna(False).astype(bool).copy()
    sig.iloc[-(HORIZON + 1) :] = False
    return frame.index[sig]


def directional_forward(frame: pd.DataFrame, ev: pd.Index, side: str, horizon: int = HORIZON) -> pd.Series:
    direction = 1.0 if side == "LONG" else -1.0
    entry = frame["open"].shift(-1)
    ret = ((frame["close"].shift(-horizon) - entry) / entry) * 10000.0 * direction
    return ret.reindex(ev).dropna()


def null_test(frame: pd.DataFrame, signal: pd.Series, side: str, seed: int = 42) -> dict[str, Any]:
    sig = signal.fillna(False).astype(bool).copy()
    sig.iloc[-(HORIZON + 1) :] = False
    n = int(sig.sum())
    real = directional_forward(frame, frame.index[sig], side)
    arr = sig.to_numpy()
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(NULL_RUNS):
        shift = int(rng.integers(1, max(len(arr) - HORIZON - 1, 2)))
        rolled = pd.Series(np.roll(arr, shift), index=frame.index)
        rolled.iloc[-(HORIZON + 1) :] = False
        vals = directional_forward(frame, frame.index[rolled], side)
        if len(vals) > n:
            vals = vals.iloc[:n]
        means.append(float(vals.mean()) if len(vals) else np.nan)
    null = pd.Series(means).dropna()
    real_mean = float(real.mean()) if len(real) else np.nan
    p90 = float(null.quantile(0.90)) if len(null) else None
    return {
        "real_mean_bps": real_mean,
        "p10": float(null.quantile(0.10)) if len(null) else None,
        "p50": float(null.quantile(0.50)) if len(null) else None,
        "p90": p90,
        "passed": bool(np.isfinite(real_mean) and p90 is not None and real_mean > p90),
    }


def mfe_mae(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any]:
    direction = 1 if side == "LONG" else -1
    entry = frame["open"].shift(-1)
    mfes, maes = [], []
    for loc in frame.index.get_indexer(ev):
        if loc < 0 or loc + MFE_HORIZON >= len(frame):
            continue
        ep = float(entry.iloc[loc])
        window = frame.iloc[loc + 1 : loc + MFE_HORIZON + 1]
        if direction == 1:
            mfe = (float(window["high"].max()) - ep) / ep * 10000.0
            mae = (ep - float(window["low"].min())) / ep * 10000.0
        else:
            mfe = (ep - float(window["low"].min())) / ep * 10000.0
            mae = (float(window["high"].max()) - ep) / ep * 10000.0
        mfes.append(max(0.0, mfe))
        maes.append(max(0.0, mae))
    avg_mfe = float(np.mean(mfes)) if mfes else None
    avg_mae = float(np.mean(maes)) if maes else None
    return {
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "ratio": float(avg_mfe / avg_mae) if avg_mfe is not None and avg_mae and avg_mae > 0 else None,
    }


def year_stats(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any]:
    vals = directional_forward(frame, ev, side)
    rows = pd.DataFrame({"ret": vals}, index=vals.index)
    rows["year"] = rows.index.year
    out = {}
    for year, group in rows.groupby("year"):
        out[str(year)] = {
            "n": int(len(group)),
            "mean_bps": float(group["ret"].mean()),
            "hit_rate": float((group["ret"] > 0).mean()),
        }
    return out


def cadence(frame: pd.DataFrame, n: int) -> dict[str, Any]:
    days = float((frame.index.max() - frame.index.min()) / pd.Timedelta(days=1))
    per30 = n / days * 30.0 if days > 0 else 0.0
    return {"coverage_days": days, "events_per_30d": per30, "active_frequency_pass": per30 >= MIN_TRADES_PER_30D}


def simple_backtest(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any] | None:
    if len(ev) < MIN_EVENTS:
        return None
    direction = 1 if side == "LONG" else -1
    entry = frame["open"].shift(-1)
    pnls = []
    for loc in frame.index.get_indexer(ev):
        if loc < 0 or loc + HORIZON >= len(frame):
            continue
        ep = float(entry.iloc[loc])
        atr = float(frame["atr14"].iloc[loc])
        if not np.isfinite(ep) or not np.isfinite(atr) or atr <= 0:
            continue
        sl = ep - direction * 1.5 * atr
        tp = ep + direction * 3.0 * atr
        exit_price = float(frame["close"].iloc[loc + HORIZON])
        for i in range(loc + 1, loc + HORIZON + 1):
            high = float(frame["high"].iloc[i])
            low = float(frame["low"].iloc[i])
            if side == "LONG":
                if low <= sl:
                    exit_price = sl
                    break
                if high >= tp:
                    exit_price = tp
                    break
            else:
                if high >= sl:
                    exit_price = sl
                    break
                if low <= tp:
                    exit_price = tp
                    break
        pnls.append(((exit_price - ep) / ep) * 10000.0 * direction - TOTAL_COST_BPS)
    s = pd.Series(pnls)
    if s.empty:
        return None
    wins = s[s > 0].sum()
    losses = -s[s < 0].sum()
    equity = s.cumsum()
    return {
        "model": "atr_bracket_sl_1_5_tp_3_max_16",
        "trades": int(len(s)),
        "total_pnl_bps": float(s.sum()),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "win_rate": float((s > 0).mean()),
        "max_drawdown_bps": float((equity.cummax() - equity).max()),
    }


def fixed_time_backtest(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any] | None:
    if len(ev) < MIN_EVENTS:
        return None
    direction = 1 if side == "LONG" else -1
    entry = frame["open"].shift(-1)
    pnls = []
    for loc in frame.index.get_indexer(ev):
        if loc < 0 or loc + HORIZON >= len(frame):
            continue
        ep = float(entry.iloc[loc])
        xp = float(frame["close"].iloc[loc + HORIZON])
        pnls.append(((xp - ep) / ep) * 10000.0 * direction - TOTAL_COST_BPS)
    s = pd.Series(pnls)
    if s.empty:
        return None
    wins = s[s > 0].sum()
    losses = -s[s < 0].sum()
    equity = s.cumsum()
    return {
        "model": "fixed_time_16bar",
        "trades": int(len(s)),
        "total_pnl_bps": float(s.sum()),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "win_rate": float((s > 0).mean()),
        "max_drawdown_bps": float((equity.cummax() - equity).max()),
    }


def evaluate(frame: pd.DataFrame, candidate: Candidate) -> dict[str, Any]:
    signal = candidate.fn(frame)
    ev = events(frame, signal)
    vals = directional_forward(frame, ev, candidate.side)
    null = null_test(frame, signal, candidate.side)
    mm = mfe_mae(frame, ev, candidate.side)
    years = year_stats(frame, ev, candidate.side)
    cad = cadence(frame, len(ev))
    positive_years = sum(1 for v in years.values() if v["n"] >= 10 and v["hit_rate"] > 0.5)
    serious_negative_year = any(v["n"] >= 10 and v["mean_bps"] < -10.0 for v in years.values())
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
    if serious_negative_year:
        failed.append("serious_negative_year")
    diagnostic_backtests = None
    if len(ev) >= MIN_EVENTS and null["passed"] and mm["ratio"] is not None and mm["ratio"] >= MIN_MFE_MAE:
        diagnostic_backtests = {
            "atr_bracket": simple_backtest(frame, ev, candidate.side),
            "fixed_time_16bar": fixed_time_backtest(frame, ev, candidate.side),
        }
    decision = "DEVAM" if not failed else "KILL"
    return {
        "name": candidate.name,
        "side": candidate.side,
        "definition": {
            "trapped_actor": candidate.trapped_actor,
            "pressure_source": candidate.pressure_source,
            "observable_signal": candidate.observable_signal,
            "release_trigger": candidate.release_trigger,
            "trade": candidate.trade,
        },
        "decision": decision,
        "failed": failed,
        "events": int(len(ev)),
        "cadence": cad,
        "forward_16": {
            "mean_bps": float(vals.mean()) if len(vals) else None,
            "median_bps": float(vals.median()) if len(vals) else None,
            "hit_rate": float((vals > 0).mean()) if len(vals) else None,
        },
        "null": null,
        "mfe_mae": mm,
        "year_stats": years,
        "backtest": simple_backtest(frame, ev, candidate.side) if decision == "DEVAM" else None,
        "diagnostic_backtests": diagnostic_backtests,
    }


def build_report() -> dict[str, Any]:
    frame = build_frame()
    results = [evaluate(frame, c) for c in candidates()]
    passed = [r for r in results if r["decision"] == "DEVAM"]
    ranked_near = sorted(
        results,
        key=lambda r: (
            r["null"]["real_mean_bps"] if r["null"]["real_mean_bps"] is not None else -1e9,
            r["mfe_mae"]["ratio"] if r["mfe_mae"]["ratio"] is not None else -1e9,
        ),
        reverse=True,
    )[:5]
    return {
        "schema_version": "autonomous_edge_discovery_v1",
        "report": "SOL_1H_AUTONOMOUS_EDGE_DISCOVERY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
        },
        "gates": {
            "min_events": MIN_EVENTS,
            "min_events_per_30d": MIN_TRADES_PER_30D,
            "null_runs": NULL_RUNS,
            "mfe_mae_min": MIN_MFE_MAE,
        },
        "results": results,
        "summary": {
            "passed": [r["name"] for r in passed],
            "killed": [r["name"] for r in results if r["decision"] == "KILL"],
            "near_misses": [
                {
                    "name": r["name"],
                    "events": r["events"],
                    "failed": r["failed"],
                    "real_mean_bps": r["null"]["real_mean_bps"],
                    "null_p90": r["null"]["p90"],
                    "mfe_mae": r["mfe_mae"]["ratio"],
                    "events_per_30d": r["cadence"]["events_per_30d"],
                }
                for r in ranked_near
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/autonomous_edge_discovery_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | passed={len(report['summary']['passed'])} killed={len(report['summary']['killed'])}")
    for r in report["results"]:
        print(
            f"{r['name']}: {r['decision']} | events={r['events']} | "
            f"per30={r['cadence']['events_per_30d']:.2f} | "
            f"real={r['null']['real_mean_bps']:.2f} p90={r['null']['p90']:.2f} | "
            f"mfe/mae={r['mfe_mae']['ratio'] if r['mfe_mae']['ratio'] is not None else 'NA'} | "
            f"failed={','.join(r['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
