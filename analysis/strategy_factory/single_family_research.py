# -*- coding: utf-8 -*-
"""Per-coin research for one strategy family without pooled overfitting.

The first family is deliberately narrow:

``SIDEWAYS_LOWVOL + sell_absorption_reclaim_long``

Each symbol gets its own timing/exit selection.  A variant is selected only on
the chronological train/validation windows; the final 120-day holdout is
reported afterwards and never participates in ranking.  The output is a
research artifact, not a shadow bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.contextual_regime_research import _fast_asset_frame
from analysis.strategy_factory.recent_regime_edge_search import _motifs
from analysis.strategy_factory.research_experiment import (
    ENGINE_ID,
    ExperimentSpec,
    classify_regimes,
    evaluate_experiment,
    replay_events,
    save_report,
    summarize_rows,
)


FAMILY_ID = "SIDEWAYS_LOWVOL_SELL_ABSORPTION_RECLAIM_LONG"
REGIME_ID = "SIDEWAYS_LOWVOL"
MOTIF_NAME = "sell_absorption_reclaim_long"
HOLDOUT_DAYS = 120
VALIDATION_DAYS = 120
SYMBOLS = ("SOL", "BTC", "ETH")


@dataclass(frozen=True)
class FamilyVariant:
    latency_bars: int
    exit_name: str
    horizon_bars: int
    stop_atr_mult: float | None = None
    target_rr: float | None = None
    retrace_fraction: float | None = None
    timing_mode: str = "entry_latency"

    def exit_spec(self):
        from analysis.strategy_factory.research_experiment import ExitSpec

        return ExitSpec(
            name=self.exit_name,
            horizon_bars=self.horizon_bars,
            stop_atr_mult=self.stop_atr_mult,
            target_rr=self.target_rr,
            retrace_fraction=self.retrace_fraction,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def variant_grid() -> tuple[FamilyVariant, ...]:
    variants: list[FamilyVariant] = []
    horizons = (8, 12, 16, 24, 32)
    for latency in (0, 1, 2, 3, 4):
        for horizon in horizons:
            variants.append(FamilyVariant(latency, f"fixed_{horizon}", horizon))
        for horizon in (12, 16, 24):
            for stop, target in ((1.5, 1.0), (2.0, 1.0), (2.0, 1.5), (2.5, 1.5)):
                variants.append(FamilyVariant(latency, f"protected_{stop:g}atr_{target:g}r_{horizon}", horizon, stop, target))
            for retrace in (0.5, 0.75):
                variants.append(FamilyVariant(latency, f"retrace_{retrace:g}_{horizon}", horizon, retrace_fraction=retrace))
    # Confirmation variants turn the observed delay into a new causal signal
    # candle. They still enter N+1, so they are shadow-compatible with the
    # canonical execution profile once their rule is frozen.
    for confirmation_bars in (1, 2, 3, 4):
        for horizon in (8, 12, 16, 24):
            variants.append(FamilyVariant(confirmation_bars, f"confirm_fixed_{horizon}", horizon, timing_mode="event_confirmation"))
        for confirmation_exit in (12, 16):
            variants.append(FamilyVariant(confirmation_bars, f"confirm_retrace_0.5_{confirmation_exit}", confirmation_exit, retrace_fraction=0.5, timing_mode="event_confirmation"))
    return tuple(variants)


def _partition(rows: Iterable[Mapping[str, Any]], end: pd.Timestamp) -> dict[str, list[Mapping[str, Any]]]:
    holdout_start = end - pd.Timedelta(days=HOLDOUT_DAYS)
    validation_recent_start = holdout_start - pd.Timedelta(days=VALIDATION_DAYS)
    validation_prior_start = validation_recent_start - pd.Timedelta(days=VALIDATION_DAYS)
    result = {"train": [], "validation_prior": [], "validation_recent": [], "validation": [], "holdout": []}
    for row in rows:
        timestamp = pd.Timestamp(row["signal_time"])
        if timestamp >= holdout_start:
            result["holdout"].append(row)
        elif timestamp >= validation_recent_start:
            result["validation_recent"].append(row)
            result["validation"].append(row)  # backwards-compatible alias
        elif timestamp >= validation_prior_start:
            result["validation_prior"].append(row)
        else:
            result["train"].append(row)
    return result


def _preholdout_windows(rows: Iterable[Mapping[str, Any]], end: pd.Timestamp, *, windows: int = 6, window_days: int = 60) -> list[list[Mapping[str, Any]]]:
    """Return six chronological 60d windows immediately before holdout."""

    holdout_start = end - pd.Timedelta(days=HOLDOUT_DAYS)
    result: list[list[Mapping[str, Any]]] = []
    for offset in range(windows, 0, -1):
        start = holdout_start - pd.Timedelta(days=offset * window_days)
        stop = holdout_start - pd.Timedelta(days=(offset - 1) * window_days)
        result.append([row for row in rows if start <= pd.Timestamp(row["signal_time"]) < stop])
    return result


def _stress_rows(frame: pd.DataFrame, indices: list[int], *, side: str, profile: ExecutionProfile, exit_spec, latency: int) -> list[dict[str, Any]]:
    rows = replay_events(
        frame,
        indices,
        side=side,
        profile=profile,
        exit_spec=exit_spec,
        latency_bars=latency,
        scenario="stress",
        stress_bps_override=30.0,
        timeframe="1h",
    )
    return rows


def _selection_score(
    train: Mapping[str, Any],
    validation_prior: Mapping[str, Any],
    validation_recent: Mapping[str, Any],
    stress_prior: Mapping[str, Any],
    stress_recent: Mapping[str, Any],
    variant: Mapping[str, Any],
) -> tuple[float, ...]:
    """Rank only on pre-holdout data and penalize fragile validation paths."""

    train_net = float(train.get("net_return_bps", 0.0))
    windows = (validation_prior, validation_recent)
    stress_windows = (stress_prior, stress_recent)
    positive_windows = sum(float(row.get("net_return_bps", 0.0)) > 0 for row in windows)
    positive_stress_windows = sum(float(row.get("net_return_bps", 0.0)) > 0 for row in stress_windows)
    per_trade = [
        float(row.get("net_return_bps", 0.0)) / max(1, int(row.get("trade_count", 0)))
        for row in windows
        if int(row.get("trade_count", 0)) > 0
    ]
    median_per_trade = float(np.median(per_trade)) if per_trade else -1e9
    validation_net = float(validation_recent.get("net_return_bps", 0.0))
    pf = float(validation_recent.get("pf") or 0.0)
    dd = float(validation_recent.get("max_dd_bps", 0.0))
    complexity = (
        int(variant.get("stop_atr_mult") is not None)
        + int(variant.get("target_rr") is not None)
        + int(variant.get("retrace_fraction") is not None)
    )
    confirmation_bonus = float(variant.get("timing_mode") == "event_confirmation")
    # Consistency dominates. The holdout is intentionally absent from this
    # key, and complex exits lose ties against a simpler fixed exit.
    return (
        float(positive_windows),
        float(positive_stress_windows),
        float(train_net > 0),
        median_per_trade,
        min(pf, 5.0),
        validation_net / max(dd, 1.0),
        -float(complexity),
        confirmation_bonus,
        validation_net,
    )


def _eligible(frame: pd.DataFrame, motif_signal: pd.Series) -> list[int]:
    regime = frame[["regime_id"]] if "regime_id" in frame.columns else classify_regimes(frame, timeframe="1h")
    regime_mask = regime["regime_id"] == REGIME_ID
    mask = motif_signal.reindex(frame.index).fillna(False).astype(bool) & regime_mask
    # Replay already discards events without a complete future path. This list
    # retains all causal signal bars for a fair timing comparison.
    return [int(value) for value in np.flatnonzero(mask.to_numpy())]


def _confirmed_indices(frame: pd.DataFrame, event_indices: list[int], bars: int) -> list[int]:
    """Convert a sweep/reclaim event into a causal confirmation candle."""

    result: list[int] = []
    seen: set[int] = set()
    regime = frame[["regime_id"]] if "regime_id" in frame.columns else classify_regimes(frame, timeframe="1h")
    for event_index in event_indices:
        confirmation_index = int(event_index) + int(bars)
        if confirmation_index >= len(frame):
            continue
        if str(regime["regime_id"].iloc[confirmation_index]) != REGIME_ID:
            continue
        levels = []
        for column in ("low20_prev", "low50_prev", "prev_low"):
            if column in frame.columns and pd.notna(frame[column].iloc[event_index]):
                level = float(frame[column].iloc[event_index])
                if float(frame["low"].iloc[event_index]) < level and float(frame["close"].iloc[event_index]) > level:
                    levels.append(level)
        if not levels:
            continue
        reclaimed_level = max(levels)
        # Confirmation must hold above the reclaimed level and avoid a fresh
        # downside sweep. This condition only uses candles through the new
        # confirmation close.
        if (
            float(frame["close"].iloc[confirmation_index]) > reclaimed_level
            and float(frame["low"].iloc[confirmation_index]) >= reclaimed_level
            and float(frame["close"].iloc[confirmation_index]) >= float(frame["close"].iloc[event_index]) * 0.997
            and confirmation_index not in seen
        ):
            result.append(confirmation_index)
            seen.add(confirmation_index)
    return result


def _variant_result(frame: pd.DataFrame, indices: list[int], variant: FamilyVariant, *, symbol: str, end: pd.Timestamp) -> dict[str, Any]:
    exit_spec = variant.exit_spec()
    signal_indices = _confirmed_indices(frame, indices, variant.latency_bars) if variant.timing_mode == "event_confirmation" else indices
    execution_latency = 0 if variant.timing_mode == "event_confirmation" else variant.latency_bars
    profile = ExecutionProfile(
        profile_id="closed_candle_next_open_fixed_horizon_v1",
        timeframe="1h",
        horizon_bars=variant.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=execution_latency,
    )
    rows = replay_events(
        frame,
        signal_indices,
        side="LONG",
        profile=profile,
        exit_spec=exit_spec,
        latency_bars=execution_latency,
        scenario="base",
        timeframe="1h",
    )
    stress_rows = _stress_rows(frame, signal_indices, side="LONG", profile=profile, exit_spec=exit_spec, latency=execution_latency)
    for row in rows:
        row["symbol"] = symbol
    for row in stress_rows:
        row["symbol"] = symbol
    parts = _partition(rows, end)
    stress_parts = _partition(stress_rows, end)
    summaries = {name: summarize_rows(values) for name, values in parts.items()}
    stress_summaries = {name: summarize_rows(values) for name, values in stress_parts.items()}
    pre_windows = _preholdout_windows(rows, end)
    pre_stress_windows = _preholdout_windows(stress_rows, end)
    pre_window_summaries = [summarize_rows(values) for values in pre_windows]
    pre_stress_summaries = [summarize_rows(values) for values in pre_stress_windows]
    return {
        "variant": variant.to_dict(),
        "execution_profile": profile.to_dict(),
        "profile_hash": canonical_hash(profile.to_dict()),
        "symbol": symbol,
        "family_id": FAMILY_ID,
        "regime_id": REGIME_ID,
        "signal_indices_used": len(signal_indices),
        "execution_latency_bars": execution_latency,
        "train": summaries["train"],
        "validation_prior": summaries["validation_prior"],
        "validation_recent": summaries["validation_recent"],
        "validation": summaries["validation_recent"],
        "holdout": summaries["holdout"],
        "validation_prior_stress": stress_summaries["validation_prior"],
        "validation_stress": stress_summaries["validation"],
        "validation_recent_stress": stress_summaries["validation_recent"],
        "preholdout_windows": pre_window_summaries,
        "preholdout_stress_windows": pre_stress_summaries,
        "holdout_stress": stress_summaries["holdout"],
        "trade_count_full": len(rows),
        "trades": rows,
    }


def _select_variants(results: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    def key(row: dict[str, Any]) -> tuple[float, ...]:
        windows = row.get("preholdout_windows", [])
        stress_windows = row.get("preholdout_stress_windows", [])
        positive = sum(float(item.get("net_return_bps", 0.0)) > 0 for item in windows)
        stress_positive = sum(float(item.get("net_return_bps", 0.0)) > 0 for item in stress_windows)
        # Require a meaningful observation in at least four of six windows for
        # ranking; the actual shadow gate remains stricter and is evaluated
        # later by the native controls.
        active = sum(int(item.get("trade_count", 0)) > 0 for item in windows)
        base = _selection_score(
            row["train"],
            row["validation_prior"],
            row["validation_recent"],
            row["validation_prior_stress"],
            row["validation_recent_stress"],
            row["variant"],
        )
        return (float(positive), float(stress_positive), float(active >= 4), *base)
    ranked = sorted(
        results,
        key=key,
        reverse=True,
    )
    selected = ranked[0] if ranked else None
    return selected, ranked[:10]


def research_symbol(symbol: str, *, data_dir: str | Path, micro_dir: str | Path) -> dict[str, Any]:
    frame = _fast_asset_frame(symbol, data_dir, micro_dir)
    frame.attrs["symbol"] = symbol
    frame.attrs["timeframe"] = "1h"
    motif = next(item for item in _motifs() if item.name == MOTIF_NAME)
    signal = motif.fn(frame).fillna(False).astype(bool)
    indices = _eligible(frame, signal)
    end = frame.index.max()
    results = [_variant_result(frame, indices, variant, symbol=symbol, end=end) for variant in variant_grid()]
    selected, top10 = _select_variants(results)
    selected_controls: dict[str, Any] | None = None
    if selected:
        selected_variant = FamilyVariant(**selected["variant"])
        selected_signal_indices = (
            _confirmed_indices(frame, indices, selected_variant.latency_bars)
            if selected_variant.timing_mode == "event_confirmation"
            else indices
        )
        selected_signal = pd.Series(False, index=frame.index)
        if selected_signal_indices:
            selected_signal.iloc[selected_signal_indices] = True
        execution_latency = 0 if selected_variant.timing_mode == "event_confirmation" else selected_variant.latency_bars
        selected_profile = ExecutionProfile(
            profile_id="closed_candle_next_open_fixed_horizon_v1",
            timeframe="1h",
            horizon_bars=selected_variant.horizon_bars,
            fee_bps_per_side=5.0,
            slippage_bps_per_side=5.0,
            stress_bps=0.0,
            required_context=("ohlcv", "aggtrade_large_flow"),
            entry_latency_bars=execution_latency,
        )
        native_spec = ExperimentSpec(
            experiment_id=f"{FAMILY_ID}_{symbol}_selected",
            candidate_id=f"{FAMILY_ID}_{symbol}",
            candidate_version="family_v1",
            sleeve="sideways_long",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME_ID,
            symbols=(symbol,),
            execution_profile=selected_profile,
            exit_spec=selected_variant.exit_spec(),
            data_snapshot_id=f"{symbol}_{frame.index.min().isoformat()}_{frame.index.max().isoformat()}",
            context_snapshot_id=f"{symbol}_aggtrade_large_flow",
            base_latency_bars=execution_latency,
            latency_grid=tuple(sorted({0, 1, 2, 3, 4, execution_latency})),
            random_runs=200,
        )
        selected_controls = evaluate_experiment({symbol: frame}, {symbol: selected_signal}, native_spec)
    return {
        "symbol": symbol,
        "data": {"rows": len(frame), "start": frame.index.min().isoformat(), "end": end.isoformat()},
        "family_id": FAMILY_ID,
        "motif": MOTIF_NAME,
        "regime_id": REGIME_ID,
        "eligible_signal_count": len(indices),
        "selection": {
            "train_end": (end - pd.Timedelta(days=HOLDOUT_DAYS + 2 * VALIDATION_DAYS)).isoformat(),
            "validation_prior_start": (end - pd.Timedelta(days=HOLDOUT_DAYS + 2 * VALIDATION_DAYS)).isoformat(),
            "validation_prior_end": (end - pd.Timedelta(days=HOLDOUT_DAYS + VALIDATION_DAYS)).isoformat(),
            "validation_recent_start": (end - pd.Timedelta(days=HOLDOUT_DAYS + VALIDATION_DAYS)).isoformat(),
            "validation_recent_end": (end - pd.Timedelta(days=HOLDOUT_DAYS)).isoformat(),
            "holdout_start": (end - pd.Timedelta(days=HOLDOUT_DAYS)).isoformat(),
            "rule": "rank_on_six_60d_pre_holdout_windows_plus_train; holdout_is_unseen",
        },
        "selected": selected,
        "selected_native_controls": selected_controls,
        "top10_pre_holdout": top10,
    }


def build_report(*, symbols: tuple[str, ...] = SYMBOLS, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure") -> dict[str, Any]:
    per_symbol = {symbol: research_symbol(symbol, data_dir=data_dir, micro_dir=micro_dir) for symbol in symbols}
    return {
        "schema_version": "single_family_research_v1",
        "report": "SINGLE_FAMILY_SIDEWAYS_LOWVOL_ABSORPTION_LONG",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "engine": ENGINE_ID,
        "family_id": FAMILY_ID,
        "regime_id": REGIME_ID,
        "selection_contract": {
            "symbols_are_independent": True,
            "selection_uses_holdout": False,
            "holdout_days": HOLDOUT_DAYS,
            "validation_days": VALIDATION_DAYS,
            "variant_count_per_symbol": len(variant_grid()),
        },
        "per_symbol": per_symbol,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--save", default="analysis/reports/single_family_sideways_lowvol_absorption_long_20260813.json")
    args = parser.parse_args()
    report = build_report(
        symbols=tuple(str(symbol).upper() for symbol in args.symbols),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | symbols={list(report['per_symbol'])}")
    for symbol, value in report["per_symbol"].items():
        selected = value.get("selected") or {}
        print(symbol, selected.get("variant"), selected.get("validation"), selected.get("holdout"), selected.get("holdout_stress"))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
