# -*- coding: utf-8 -*-
"""Run a bounded, contract-native research matrix across regimes and coins.

This is deliberately a research command, not a promotion command.  It uses
the existing microstructure motifs as *hypotheses*, then evaluates each one in
an explicitly named regime, exit profile and symbol scope with the same replay
contract that a shadow bundle would carry.

Example::

    python analysis/strategy_factory/contextual_regime_research.py --symbols SOL BTC ETH

The output is a new immutable report.  It never writes a strategy pointer,
approved config or runtime state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.recent_regime_edge_search import _motifs
from analysis.strategy_factory.research_experiment import (
    ENGINE_ID,
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
    classify_regimes,
)


DEFAULT_SYMBOLS = ("SOL", "BTC", "ETH")
REGIME_BY_MOTIF = {
    "sell_absorption_reclaim_long": ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"),
    "buy_absorption_reject_short": ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"),
    "sell_acceptance_breakdown_short": ("HIGH_VOL_TREND", "SIDEWAYS_SHOCK"),
    "buy_acceptance_breakout_long": ("HIGH_VOL_TREND", "SIDEWAYS_SHOCK"),
    "deep_reclaim_no_asia_long": ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"),
    "upper_reject_no_asia_short": ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"),
}
HORIZON_BY_MOTIF = {
    "sell_absorption_reclaim_long": 16,
    "buy_absorption_reject_short": 16,
    "sell_acceptance_breakdown_short": 24,
    "buy_acceptance_breakout_long": 24,
    "deep_reclaim_no_asia_long": 16,
    "upper_reject_no_asia_short": 16,
}


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, pd.NA)).replace([float("inf"), float("-inf")], pd.NA)


def _fast_asset_frame_from_frames(
    ohlcv: pd.DataFrame,
    aggtrades: pd.DataFrame,
    symbol: str,
) -> pd.DataFrame:
    """Build motif features from already-loaded OHLCV and aggtrade tables."""

    frame = ohlcv.copy()
    micro = aggtrades.copy()
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame = frame.set_index("timestamp")
    else:
        frame.index = pd.to_datetime(frame.index, utc=True)
    if "timestamp" in micro.columns:
        micro["timestamp"] = pd.to_datetime(micro["timestamp"], utc=True)
        micro = micro.set_index("timestamp")
    else:
        micro.index = pd.to_datetime(micro.index, utc=True)
    frame = frame.sort_index()
    micro = micro.sort_index()
    cols = [
        "agg_trade_quote_volume",
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_delta_quote_10k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_large_delta_quote_50k",
    ]
    frame = frame.join(micro[cols], how="left")
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [frame["high"] - frame["low"], (frame["high"] - previous_close).abs(), (frame["low"] - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    frame["atr14"] = true_range.rolling(14, min_periods=14).mean()
    # Canonical regime volatility is normalized by price.  The old absolute
    # ATR rank made research labels differ from live runtime labels.
    frame["atr_rank_240"] = (frame["atr14"] / frame["close"].replace(0.0, float("nan"))).rolling(
        240, min_periods=120
    ).rank(pct=True)
    frame["range"] = (frame["high"] - frame["low"]).replace(0.0, pd.NA)
    frame["close_location"] = ((frame["close"] - frame["low"]) / frame["range"]).clip(0, 1).fillna(0.5)
    frame["rvol20"] = _safe_div(frame["volume"], frame["volume"].rolling(20, min_periods=5).mean()).fillna(0.0)
    frame["low20_prev"] = frame["low"].rolling(20, min_periods=20).min().shift(1)
    frame["high20_prev"] = frame["high"].rolling(20, min_periods=20).max().shift(1)
    frame["low50_prev"] = frame["low"].rolling(50, min_periods=50).min().shift(1)
    frame["date"] = frame.index.date
    previous_day = frame.groupby("date").agg(prev_low=("low", "min"), prev_high=("high", "max")).shift(1)
    frame = frame.join(previous_day, on="date")
    frame["hour"] = frame.index.hour
    frame["session"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    frame.loc[frame["hour"] < 8, "session"] = "Asia"
    frame.loc[(frame["hour"] >= 8) & (frame["hour"] < 16), "session"] = "Europe"
    frame.loc[frame["hour"] >= 16, "session"] = "US"
    notional = frame["agg_trade_quote_volume"]
    frame["large_delta_ratio_10k"] = _safe_div(frame["agg_large_delta_quote_10k"], notional).clip(-1.0, 1.0)
    frame["large_delta_ratio_50k"] = _safe_div(frame["agg_large_delta_quote_50k"], notional).clip(-1.0, 1.0)
    frame["large_sell_p95_240"] = frame["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["large_buy_p95_240"] = frame["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["sell_p90_10k_240"] = frame["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    frame.attrs["symbol"] = symbol
    frame.attrs["timeframe"] = "1h"
    return frame


def _fast_asset_frame(symbol: str, data_dir: str | Path, micro_dir: str | Path) -> pd.DataFrame:
    """Load only the motif features without the legacy Python rolling-rank loop."""

    key = f"{symbol.upper()}USDT"
    frame = pd.read_parquet(Path(data_dir) / f"{key}_1h.parquet")
    micro = pd.read_parquet(Path(micro_dir) / f"{key}_aggtrades_1h.parquet")
    return _fast_asset_frame_from_frames(frame, micro, symbol)


def _frame_snapshot_id(symbol: str, frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(symbol.encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame[["open", "high", "low", "close"]], index=True).to_numpy().tobytes())
    return f"{symbol.lower()}_ohlcv_{digest.hexdigest()[:16]}"


def _exit_profiles(horizon: int) -> tuple[ExitSpec, ...]:
    return (
        ExitSpec(name=f"fixed_{horizon}", horizon_bars=horizon),
        ExitSpec(name=f"protected_2atr_1r_{horizon}", horizon_bars=horizon, stop_atr_mult=2.0, target_rr=1.0),
        ExitSpec(name=f"protected_1p5atr_1r_{horizon}", horizon_bars=horizon, stop_atr_mult=1.5, target_rr=1.0),
    )


def build_matrix(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    random_runs: int = 100,
) -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        frame = _fast_asset_frame(symbol, data_dir, micro_dir)
        frame.attrs["_contract_regime_table"] = classify_regimes(frame, timeframe="1h")
        frames[symbol] = frame
    data_ids = {symbol: _frame_snapshot_id(symbol, frame) for symbol, frame in frames.items()}
    results: list[dict[str, Any]] = []
    for motif in _motifs():
        signal_by_symbol = {symbol: motif.fn(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
        regime_ids = REGIME_BY_MOTIF.get(motif.name, ("TRANSITION",))
        for regime_id in regime_ids:
            # Compare exits under the same entry and regime.  The report keeps
            # every profile; a later validation run may select one explicitly.
            for exit_spec in _exit_profiles(int(HORIZON_BY_MOTIF.get(motif.name, 16))):
                profile = ExecutionProfile(
                    profile_id="closed_candle_next_open_fixed_horizon_v1",
                    timeframe="1h",
                    horizon_bars=exit_spec.horizon_bars,
                    fee_bps_per_side=5.0,
                    slippage_bps_per_side=5.0,
                    stress_bps=0.0,
                    required_context=("ohlcv", "aggtrade_large_flow"),
                )
                spec = ExperimentSpec(
                    experiment_id=f"context_{motif.name}_{regime_id}_{exit_spec.name}",
                    candidate_id=f"CONTEXT_{motif.name.upper()}",
                    candidate_version="matrix_v1",
                    sleeve="contextual_research",
                    side=motif.side,
                    timeframe="1h",
                    regime_id=regime_id,
                    symbols=tuple(symbols),
                    execution_profile=profile,
                    exit_spec=exit_spec,
                    data_snapshot_id=canonical_hash(data_ids),
                    context_snapshot_id=canonical_hash({symbol: "aggtrade" for symbol in symbols}),
                    random_runs=random_runs,
                )
                report = evaluate_experiment(frames, signal_by_symbol, spec)
                # Keep the matrix compact while retaining full trades in the
                # standalone report for audit/reproducibility.
                results.append(report)
    status_counts: dict[str, int] = {}
    for report in results:
        status = str(report.get("status", "UNKNOWN"))
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "schema_version": "contextual_regime_research_v1",
        "report": "CONTEXTUAL_REGIME_RESEARCH_MATRIX",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "engine": ENGINE_ID,
        "symbols": list(symbols),
        "scope": {"pooled": True, "per_symbol": True, "recent_days": 120, "holdout_days": 54},
        "status_counts": status_counts,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/contextual_regime_research_matrix.json")
    args = parser.parse_args()
    report = build_matrix(
        symbols=tuple(str(symbol).upper() for symbol in args.symbols),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        random_runs=args.random_runs,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | experiments={len(report['results'])} | statuses={report['status_counts']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
