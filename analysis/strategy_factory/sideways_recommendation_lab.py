# -*- coding: utf-8 -*-
"""Single-run research lab for the four sideways-market recommendations.

This lab deliberately keeps every result research-only.  It compares:

1. the frozen 1h upper-range short baseline;
2. 5m execution triggers inside a 1h signal zone;
3. volume/tick-bar proxies built from 5m klines;
4. an order-book/depth proxy on the upper-range short; and
5. delayed sell-absorption LONG variants, including ETH.

Raw tick and order-queue replay are not available in the workspace.  The
report labels those experiments as proxies and never promotes them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.backtest_discipline import monte_carlo_trade_risk  # noqa: E402
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    cost_summary,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RECENT_DAYS = 180
HOLDOUT_FRACTION = 0.30
RANDOM_RUNS = 200


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _load(symbol: str, timeframe: str, root: str | Path = "data/historical") -> pd.DataFrame:
    path = Path(root) / f"{symbol.upper()}USDT_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    return frame.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()


def _recent(frame: pd.DataFrame, days: int = RECENT_DAYS) -> pd.DataFrame:
    end = frame.index.max()
    return frame.loc[frame.index >= end - pd.Timedelta(days=days)].copy()


def _upper_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [out["high"] - out["low"], (out["high"] - prev_close).abs(), (out["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.rolling(14, min_periods=14).mean()
    out["range"] = (out["high"] - out["low"]).replace(0.0, np.nan)
    out["close_location"] = ((out["close"] - out["low"]) / out["range"]).clip(0.0, 1.0).fillna(0.5)
    out["low20_prev"] = out["low"].rolling(20, min_periods=20).min().shift(1)
    out["high20_prev"] = out["high"].rolling(20, min_periods=20).max().shift(1)
    range_mean = out["range"].rolling(20, min_periods=5).mean().shift(1)
    out["range_expansion_ratio"] = (out["range"] / range_mean.replace(0.0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )
    mid20 = (out["high20_prev"] + out["low20_prev"]) / 2.0
    out["dist_mid_atr"] = (out["close"] - mid20) / out["atr14"].replace(0.0, np.nan)
    out["rvol20"] = (
        out["volume"] / out["volume"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    out["upper_signal"] = (
        out["low20_prev"].notna()
        & (out["dist_mid_atr"] >= 1.0)
        & (out["close_location"] <= 0.35)
    )
    return out


def _holdout_start(frame: pd.DataFrame) -> pd.Timestamp:
    return frame.index.min() + (frame.index.max() - frame.index.min()) * (1.0 - HOLDOUT_FRACTION)


def _pnl_series(frame: pd.DataFrame, signal: pd.Series, config: EventStudyConfig) -> pd.Series:
    events = event_index(frame, signal, config.horizon)
    values = pnl_for_events(frame, events, config)
    return pd.Series(values, index=events[: len(values)], dtype=float)


def _metrics(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    name: str,
    side: str,
    horizon: int,
    random_runs: int = RANDOM_RUNS,
) -> dict[str, Any]:
    signal = signal.reindex(frame.index).fillna(False).astype(bool)
    config = EventStudyConfig(
        horizon=horizon,
        side=side,
        cost_model="dynamic",
        random_runs=random_runs,
        random_seed=20260810,
    )
    events = event_index(frame, signal, horizon)
    pnl = _pnl_series(frame, signal, config)
    full = summarize_pnl(pnl.to_numpy(dtype=float))
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout = pnl[pnl.index >= _holdout_start(frame)]
    recent = pnl[pnl.index >= recent_start]
    randoms = random_controls(frame, signal, config)
    shifted = shifted_controls(frame, signal, config)
    real_total = full.get("total_pnl_bps")
    better_shifted = [
        key
        for key, value in shifted.items()
        if real_total is not None
        and value.get("total_pnl_bps") is not None
        and value["total_pnl_bps"] >= real_total
    ]
    random_p90 = (randoms.get("total_pnl_bps") or {}).get("p90")
    failed = []
    if full["trades"] < 80:
        failed.append("trades_below_80")
    if full["profit_factor"] is None or full["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    if real_total is None or real_total <= 0:
        failed.append("full_pnl_not_positive")
    if random_p90 is None or real_total <= random_p90:
        failed.append("random_p90_not_beaten")
    if len(better_shifted) > 1:
        failed.append("shifted_controls_competitive")
    if recent.empty or recent.sum() <= 0:
        failed.append("recent_180d_not_positive")
    if holdout.empty or holdout.sum() <= 0:
        failed.append("holdout_not_positive")
    return {
        "name": name,
        "side": side,
        "horizon_bars": int(horizon),
        "events": int(len(events)),
        "cost_model": cost_summary(frame, events, config),
        "full": full,
        "recent_180d": summarize_pnl(recent.to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(holdout.to_numpy(dtype=float)),
        "random_controls": randoms,
        "shifted_controls": shifted,
        "better_shifted": better_shifted,
        # These are deliberately narrower lab gates.  The project workbench
        # still requires a complete blueprint plus its full validation suite
        # (including walk-forward and stress checks) before any promotion path.
        "decision": "PASSING_LAB_GATES" if not failed else "RESEARCH_MORE",
        "failed": failed,
        "pnl_series": [{"timestamp": idx.isoformat(), "pnl_bps": float(value)} for idx, value in pnl.items()],
    }


def _build_mtf_triggers(hourly: pd.DataFrame, five_min: pd.DataFrame, source_signal: pd.Series, variant: str) -> tuple[pd.Series, list[dict[str, str]]]:
    five = five_min.copy()
    five["vwap12"] = (
        (five["close"] * five["volume"]).rolling(12, min_periods=4).sum()
        / five["volume"].rolling(12, min_periods=4).sum().replace(0.0, np.nan)
    )
    five["mss_short"] = five["close"] < five["low"].rolling(3, min_periods=3).min().shift(1)
    five["delta_reversal"] = (five.get("delta_ratio", 0.0) <= -0.10) & (five["close"] < five["vwap12"])
    triggers = pd.Series(False, index=five.index)
    sources: list[dict[str, str]] = []
    last_exit: pd.Timestamp | None = None
    for signal_time in hourly.index[source_signal.reindex(hourly.index).fillna(False).astype(bool)]:
        start = signal_time + pd.Timedelta(hours=1)
        end = start + pd.Timedelta(hours=1)
        window = five.loc[(five.index >= start) & (five.index < end)]
        if variant == "mss":
            condition = window["mss_short"]
        else:
            condition = window["mss_short"] & window["delta_reversal"]
        candidates = window.index[condition.fillna(False)]
        if len(candidates) == 0:
            continue
        trigger_time = candidates[0]
        entry_time = trigger_time + pd.Timedelta(minutes=5)
        exit_time = entry_time + pd.Timedelta(hours=24)
        if last_exit is not None and entry_time <= last_exit:
            continue
        if exit_time > five.index.max():
            continue
        triggers.loc[trigger_time] = True
        sources.append({"source_signal": signal_time.isoformat(), "trigger": trigger_time.isoformat()})
        last_exit = exit_time
    return triggers, sources


def _mtf_experiment(symbol: str, hourly: pd.DataFrame, five_min: pd.DataFrame) -> dict[str, Any]:
    base = _upper_features(hourly).loc[lambda f: f.index >= f.index.max() - pd.Timedelta(days=RECENT_DAYS)]
    five = five_min.loc[five_min.index >= base.index.min() - pd.Timedelta(hours=2)].copy()
    variants = []
    for name in ("mss", "mss_delta"):
        triggers, sources = _build_mtf_triggers(base, five, base["upper_signal"], name)
        metrics = _metrics(
            five,
            triggers,
            name=f"{symbol}_{name}_from_1h_upper_zone",
            side="SHORT",
            horizon=288,
        )
        source_controls = {}
        for shift in (-2, -1, 1, 2):
            shifted_source = base["upper_signal"].shift(shift).fillna(False).astype(bool)
            shifted_trigger, _ = _build_mtf_triggers(base, five, shifted_source, name)
            pnl = _pnl_series(
                five,
                shifted_trigger,
                EventStudyConfig(horizon=288, side="SHORT", cost_model="dynamic", random_runs=0),
            )
            source_controls[str(shift)] = summarize_pnl(pnl.to_numpy(dtype=float))
        real_total = metrics["full"].get("total_pnl_bps")
        source_better = [
            key
            for key, value in source_controls.items()
            if real_total is not None
            and value.get("total_pnl_bps") is not None
            and value["total_pnl_bps"] >= real_total
        ]
        metrics["source_hour_shifted_controls"] = source_controls
        metrics["source_hour_better_shifted"] = source_better
        if len(source_better) > 1:
            metrics["failed"].append("source_hour_shifted_controls_competitive")
            metrics["decision"] = "RESEARCH_MORE"
        metrics["trigger_source_count"] = len(sources)
        variants.append(metrics)
    return {
        "status": "TESTED",
        "symbol": symbol,
        "data": {
            "hourly_start": base.index.min(),
            "hourly_end": base.index.max(),
            "five_min_start": five.index.min(),
            "five_min_end": five.index.max(),
            "execution_contract": "1h closed zone -> first qualifying 5m closed trigger -> next 5m open",
        },
        "variants": variants,
    }


def _build_activity_bars(five: pd.DataFrame, metric: str, bars_per_hour: int = 12) -> tuple[pd.DataFrame, float, pd.Timestamp]:
    calibration_end = five.index.min() + pd.Timedelta(days=30)
    calibration = pd.to_numeric(five.loc[five.index < calibration_end, metric], errors="coerce").dropna()
    threshold = float(calibration.median() * bars_per_hour)
    rows = []
    bucket: list[pd.Series] = []
    total = 0.0
    for timestamp, row in five.iterrows():
        value = float(pd.to_numeric(row.get(metric), errors="coerce"))
        if not np.isfinite(value) or value <= 0:
            continue
        bucket.append(row)
        total += value
        if total < threshold:
            continue
        block = pd.DataFrame(bucket)
        volume = float(block["volume"].sum())
        delta = float(block.get("delta_volume", pd.Series(0.0, index=block.index)).sum())
        rows.append(
            {
                "timestamp": timestamp,
                "open": float(block["open"].iloc[0]),
                "high": float(block["high"].max()),
                "low": float(block["low"].min()),
                "close": float(block["close"].iloc[-1]),
                "volume": volume,
                "quote_volume": float(block.get("quote_volume", pd.Series(0.0, index=block.index)).sum()),
                "num_trades": float(block.get("num_trades", pd.Series(0.0, index=block.index)).sum()),
                "delta_volume": delta,
                "delta_ratio": delta / volume if volume else 0.0,
            }
        )
        bucket = []
        total = 0.0
    out = pd.DataFrame(rows)
    if out.empty:
        return out, threshold, calibration_end
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.set_index("timestamp").sort_index(), threshold, calibration_end


def _activity_experiment(symbol: str, five_min: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for label, metric in (("volume_bar_proxy", "quote_volume"), ("tick_bar_proxy", "num_trades")):
        bars, threshold, calibration_end = _build_activity_bars(five_min, metric)
        if bars.empty:
            rows.append({"name": f"{symbol}_{label}", "decision": "NOT_RUN", "failed": ["no_bars"]})
            continue
        bars = _upper_features(bars)
        bars = bars.loc[bars.index >= calibration_end]
        delta_hours = bars.index.to_series().diff().dt.total_seconds().median() / 3600.0
        horizon = max(4, int(round(24.0 / delta_hours))) if delta_hours and np.isfinite(delta_hours) else 24
        metrics = _metrics(
            bars,
            bars["upper_signal"],
            name=f"{symbol}_{label}",
            side="SHORT",
            horizon=horizon,
        )
        metrics.update(
            {
                "bar_type": label,
                "source_timeframe": "5m OHLCV proxy",
                "threshold_metric": metric,
                "threshold": threshold,
                "calibration_end": calibration_end,
                "bar_count": len(bars),
                "median_bar_duration_hours": delta_hours,
                "raw_tick_data_available": False,
                "execution_note": "Threshold crossing is observed at 5m candle boundaries; not raw tick reconstruction.",
            }
        )
        rows.append(metrics)
    return {"status": "TESTED_PROXY", "symbol": symbol, "variants": rows}


def _book_experiment(symbol: str, hourly: pd.DataFrame) -> dict[str, Any]:
    book_path = Path("data/orderbook_context") / f"{symbol}USDT_bookdepth_1h.parquet"
    if not book_path.exists():
        return {"status": "NOT_RUN", "symbol": symbol, "failed": ["bookdepth_file_missing"]}
    book = pd.read_parquet(book_path)
    book["timestamp"] = pd.to_datetime(book["timestamp"], errors="coerce")
    book = book.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    frame = _upper_features(hourly).join(book, how="left", rsuffix="_book")
    micro_path = Path("data/microstructure") / f"{symbol}USDT_aggtrades_1h.parquet"
    if micro_path.exists():
        micro = pd.read_parquet(micro_path)
        micro["timestamp"] = pd.to_datetime(micro["timestamp"], errors="coerce")
        micro = micro.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
        cols = ["agg_large_buy_quote_50k", "agg_large_sell_quote_50k", "agg_delta_ratio"]
        frame = frame.join(micro[[c for c in cols if c in micro.columns]], how="left", rsuffix="_micro")
    imbalance = frame["book_imbalance_1_0_last"]
    depletion = frame["book_bid_depletion_1_0"]
    buy_flow = frame.get("agg_large_buy_quote_50k", pd.Series(np.nan, index=frame.index))
    buy_q75 = buy_flow.rolling(240, min_periods=120).quantile(0.75).shift(1)
    imbalance_q25 = imbalance.rolling(240, min_periods=120).quantile(0.25).shift(1)
    depletion_q25 = depletion.rolling(240, min_periods=120).quantile(0.25).shift(1)
    proxy = (
        frame["upper_signal"]
        & (buy_flow > buy_q75)
        & (imbalance < imbalance_q25)
        & (depletion < depletion_q25)
    ).fillna(False)
    frame = _recent(frame)
    proxy = proxy.reindex(frame.index).fillna(False)
    metrics = _metrics(frame, proxy, name=f"{symbol}_upper_range_bookdepth_proxy_short", side="SHORT", horizon=24)
    return {
        "status": "TESTED_PROXY",
        "symbol": symbol,
        "data": {
            "book_start": book.index.min(),
            "book_end": book.index.max(),
            "snapshot_type": "cumulative_depth_bands",
            "queue_reconstruction": False,
            "open_interest_available": False,
            "true_footprint_available": False,
        },
        "metrics": metrics,
        "filter_definition": "upper range + large aggressive buy flow + lower-quartile 1% book imbalance + lower-quartile bid depletion",
    }


def _absorption_experiment() -> dict[str, Any]:
    asset_rows = []
    pnl_rows = []
    delays = {"SOL": 4, "BTC": 1, "ETH": 2}
    for symbol, delay in delays.items():
        frame = build_asset_frame(symbol)
        signal = _absorption_base_long(frame).shift(delay).fillna(False).astype(bool)
        metrics = _metrics(
            frame,
            signal,
            name=f"{symbol}_sell_absorption_reclaim_delay{delay}h_long",
            side="LONG",
            horizon=16,
        )
        for row in metrics["pnl_series"]:
            pnl_rows.append({"timestamp": pd.Timestamp(row["timestamp"]), "pnl_bps": row["pnl_bps"] / 3.0})
        asset_rows.append({"symbol": symbol, "delay_hours": delay, **metrics})
    portfolio_frame = pd.DataFrame(pnl_rows)
    if portfolio_frame.empty:
        return {"status": "NOT_RUN", "failed": ["no_absorption_events"]}
    portfolio_pnl = portfolio_frame.groupby("timestamp")["pnl_bps"].sum().sort_index()
    portfolio = summarize_pnl(portfolio_pnl.to_numpy(dtype=float))
    portfolio_trades = pd.DataFrame(
        {
            "entry_time": portfolio_pnl.index,
            "exit_time": portfolio_pnl.index + pd.Timedelta(hours=16),
            "side": "LONG",
            "entry_price": 1.0,
            "exit_price": 1.0,
            "size": 1.0,
            "pnl": portfolio_pnl.to_numpy(dtype=float),
            "reason": "FIXED_HORIZON",
            "capital_after": 10_000.0 + portfolio_pnl.cumsum().to_numpy(dtype=float),
        }
    )
    mc = monte_carlo_trade_risk(portfolio_trades, runs=500, seed=20260810, initial_capital=10_000.0)
    return {
        "status": "TESTED",
        "asset_results": asset_rows,
        "portfolio": portfolio,
        "portfolio_monte_carlo": mc,
        "decision": "RESEARCH_MORE_ETH_WALK_FORWARD" if any(
            row["symbol"] == "ETH" and "walk_forward" in row["failed"] for row in asset_rows
        ) else "RESEARCH_ONLY",
        "note": "ETH is compared with the delayed cross-asset absorption family; it is not promoted as a standalone strategy.",
    }


def build_report() -> dict[str, Any]:
    hourly = {symbol: _load(symbol, "1h") for symbol in SYMBOLS}
    five = {symbol: _load(symbol, "5m") for symbol in SYMBOLS}
    baseline = []
    mtf = []
    activity = []
    book = []
    for symbol in SYMBOLS:
        recent_hourly = _recent(_upper_features(hourly[symbol]))
        baseline.append(
            _metrics(
                recent_hourly,
                recent_hourly["upper_signal"],
                name=f"{symbol}_1h_upper_range_baseline",
                side="SHORT",
                horizon=24,
            )
        )
        mtf.append(_mtf_experiment(symbol, hourly[symbol], five[symbol]))
        activity.append(_activity_experiment(symbol, five[symbol]))
        book.append(_book_experiment(symbol, hourly[symbol]))
    return {
        "schema_version": "sideways_recommendation_lab_v1",
        "report": "SIDEWAYS_MARKET_FOUR_RECOMMENDATIONS_EXIT_REPORT",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "validation_scope": {
            "lab_gates": [
                "minimum 80 events",
                "full profit factor >= 1.20",
                "positive full/recent/holdout PnL",
                "random-control p90 beaten",
                "shifted controls not competitive",
            ],
            "standard_workbench_validation": "NOT_RUN",
            "walk_forward": "NOT_RUN",
            "blueprint_generation": False,
            "interpretation": "PASSING_LAB_GATES is research evidence only; it is not a project approval or live-trading decision.",
        },
        "data_contract": {
            "symbols": list(SYMBOLS),
            "hourly_source": "data/historical/*USDT_1h.parquet",
            "five_min_source": "data/historical/*USDT_5m.parquet",
            "recent_days": RECENT_DAYS,
            "entry_contract_1h": "closed signal N -> N+1 open",
            "entry_contract_5m": "closed trigger -> next 5m open",
            "raw_tick_data": False,
            "order_queue_replay": False,
            "open_interest_history": False,
        },
        "experiments": {
            "baseline_1h_upper_range": baseline,
            "mtf_execution": mtf,
            "volume_tick_bars": activity,
            "orderbook_footprint_proxy": book,
            "eth_absorption": _absorption_experiment(),
        },
        "exit_decision": {
            "monte_carlo_failed_variants": "Rejected from any promotion path; retained only as historical diagnostics.",
            "volume_tick": "Proxy only because source is 5m OHLCV, not raw tick stream.",
            "orderbook": "Proxy only because source is cumulative hourly depth bands without queue reconstruction or OI.",
            "mtf": "Candidate path only if source-hour shifted controls and standard gates pass.",
            "eth": "Compare against delayed cross-asset absorption; no standalone ETH promotion.",
            "standard_validation": "NOT_RUN in this single-run lab; no blueprint, workbench approval, or live configuration was created.",
            "live_status": "BLOCKED",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the four sideways-market recommendation experiments")
    parser.add_argument("--save", default="analysis/reports/sideways_recommendation_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for name, value in report["experiments"].items():
        if isinstance(value, list):
            print(f"{name}: {len(value)} rows")
        else:
            print(f"{name}: {value.get('status', value.get('decision', 'DONE'))}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
