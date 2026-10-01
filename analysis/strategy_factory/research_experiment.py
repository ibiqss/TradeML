# -*- coding: utf-8 -*-
"""Contract-native, causal research experiments.

This module is intentionally independent from the live runtime.  It is the
smallest common research layer that can be consumed by both a backtest and a
future shadow bundle.  In particular, it does not infer timing from a pandas
``shift`` or from a report filename:

* a signal is observed on closed candle ``N``;
* ``latency_bars=0`` means the next candle open (``N + 1``);
* the exit horizon is inclusive (``entry + horizon - 1``);
* regime features use only information available at ``N``;
* pooled and per-symbol results are emitted as separate objects.

The engine is deliberately conservative.  A data gap or profile mismatch is
``NON_COMPARABLE`` rather than silently producing a plausible-looking PF.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.event_study_core import non_overlapping_event_index
from analysis.strategy_factory.regime_contract import (
    DEFAULT_REGIME_CONFIG,
    RegimeConfig,
    build_regime_table,
)


SCHEMA_VERSION = "contract_native_research_experiment_v1"
ENGINE_ID = "contract_native_replay_v1"
# A validation result with only a handful of trades is useful as exploratory
# evidence, but it is not a durable strategy candidate.  Keep this threshold
# in the common evaluator so every research lab applies the same sample-size
# gate instead of relying on a caller-specific convention.
MINIMUM_CLOSED_TRADES = 80
TIMEFRAME_DELTAS = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}

CONTEXT_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "ohlcv": ("open", "high", "low", "close", "volume"),
    "aggtrade_large_flow": ("agg_large_sell_quote_10k", "agg_large_buy_quote_10k", "agg_large_delta_quote_10k"),
    "oi": ("open_interest",),
    "funding": ("funding_rate",),
    "orderbook": ("depth_imbalance",),
    "positioning": ("count_long_short_ratio", "sum_taker_long_short_vol_ratio"),
    "spot_basis": ("spot_close", "basis_bps"),
    "oi_intrahour": ("oi_intrahour_drop", "oi_intrahour_rebound"),
}


@dataclass(frozen=True)
class RegimeSpec:
    regime_id: str
    description: str
    efficiency_max: float | None = None
    efficiency_min: float | None = None
    atr_rank_max: float | None = None
    atr_rank_min: float | None = None
    shock_ratio_min: float | None = None


REGIME_SPECS: dict[str, RegimeSpec] = {
    # Explicit research scope for mechanisms whose event definition is the
    # state filter.  This is not emitted by the classifier and cannot be used
    # as a live promotion label; it only makes all-context experiments
    # contract-valid instead of smuggling the scope through TRANSITION.
    "ALL_CONTEXT": RegimeSpec(
        "ALL_CONTEXT",
        "mechanism-defined event evaluated across all declared regime labels",
    ),
    "BALANCE_ENVELOPE": RegimeSpec(
        "BALANCE_ENVELOPE",
        "wider mechanism-defined balance state: low efficiency, sub-extreme volatility, no shock bar",
    ),
    "PREFLUSH_BALANCE": RegimeSpec(
        "PREFLUSH_BALANCE",
        "mechanism-defined transition: the bar before the flush was low-efficiency and sub-extreme volatility",
    ),
    "SIDEWAYS_LOWVOL": RegimeSpec(
        "SIDEWAYS_LOWVOL",
        "low-efficiency range with below-normal realised volatility",
        efficiency_max=0.35,
        atr_rank_max=0.65,
    ),
    "SIDEWAYS_SHOCK": RegimeSpec(
        "SIDEWAYS_SHOCK",
        "low-efficiency range undergoing a volatility shock",
        efficiency_max=0.35,
        atr_rank_min=0.85,
        shock_ratio_min=1.5,
    ),
    # Research-only transition envelope.  The live classifier remains
    # intentionally strict (SIDEWAYS_SHOCK); this label lets a mechanism
    # study test a causal balance->expansion transition without relabelling
    # every high-volatility bar as a canonical shock regime.
    "SHOCK_TRANSITION": RegimeSpec(
        "SHOCK_TRANSITION",
        "prior balance followed by a controlled volatility expansion",
        efficiency_max=0.45,
        atr_rank_min=0.70,
        shock_ratio_min=1.20,
    ),
    "HIGH_VOL_TREND": RegimeSpec(
        "HIGH_VOL_TREND",
        "high-volatility directional expansion",
        efficiency_min=0.35,
        atr_rank_min=0.85,
    ),
    # Research-only wider trend envelope.  It is intentionally distinct from
    # the canonical live classifier so continuation studies can measure
    # whether the strict high-vol state is simply too sparse.
    "TREND_ENVELOPE": RegimeSpec(
        "TREND_ENVELOPE",
        "directional expansion with elevated, but not extreme, volatility",
        efficiency_min=0.25,
        atr_rank_min=0.70,
    ),
    "TRANSITION": RegimeSpec(
        "TRANSITION",
        "neither a clean low-vol range nor a clean high-vol trend",
    ),
}


@dataclass(frozen=True)
class ExitSpec:
    name: str
    horizon_bars: int
    stop_atr_mult: float | None = None
    target_rr: float | None = None
    retrace_fraction: float | None = None
    break_even_rr: float | None = None
    trailing_activation_rr: float | None = None
    trailing_atr_mult: float | None = None
    # Optional executable structural-plus-time protection.  Legacy exit specs
    # remain unchanged; when ``stop_policy`` is structural the fields below
    # are the single source of truth for backtest/shadow parity.
    stop_policy: str | None = None
    structural_level: str | None = None
    structural_buffer_atr: float | None = None
    structural_trigger: str = "intrabar"
    structural_activation_bars: int = 0
    catastrophic_stop_pct: float | None = None
    time_arm_bars: int | None = None
    time_confirm_bars: int | None = None
    time_persistence_bars: int | None = None
    time_arm_threshold_bps: float = 0.0
    time_confirm_threshold_bps: float = -100.0
    time_mode: str = "flow_neg"
    time_confirmation_mode: str = "checkpoint"
    # Optional fixed-price-distance profit protection.  Distances are in
    # unlevered price bps from entry (not margin/leveraged bps), so the same
    # values can be replayed by the shadow runtime.  The hard stop is armed
    # from the first entry bar; break-even and profit-lock levels are ratcheted
    # only after a closed candle has reached their trigger excursion and take
    # effect on the following bar.
    hard_stop_bps: float | None = None
    break_even_trigger_bps: float | None = None
    profit_lock_trigger_bps: float | None = None
    profit_lock_bps: float | None = None
    # Exit when a favorable excursion has gone stale and the trade has given
    # back most of its peak.  The condition is evaluated on a closed candle;
    # the exit is filled at the following open whenever one exists.
    stale_high_min_age_bars: int | None = None
    stale_high_bars: int | None = None
    stale_high_giveback_fraction: float | None = None
    stale_high_exit_floor_bps: float = 0.0
    # Optional causal MFE-to-stop ladder.  Each tuple is
    # ``(favorable_mfe_trigger_bps, signed_stop_from_entry_bps)``.  The
    # stop distance is expressed in unlevered price bps: e.g. ``(200, -300)``
    # means that once a closed candle has reached +200 bps MFE, the stop is
    # ratcheted to -300 bps from entry.  Stop levels are monotonic and take
    # effect on the following bar.
    mfe_stop_steps: tuple[tuple[float, float], ...] | None = None
    # Optional causal guard for the ladder: a rung is applied only when that
    # rung is first reached by this many bars of trade age or sooner.  If the
    # threshold is reached later, that rung is permanently skipped for this
    # trade rather than being applied retroactively.
    mfe_step_max_trigger_age_bars: int | None = None
    # Optional one-rung tightening when running MFE has gone stale.  This is
    # deliberately a risk update, never a direct exit.  It is armed once per
    # trade after ``stale_high_tighten_bars`` bars without a new MFE high.
    stale_high_tighten_bars: int | None = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.horizon_bars <= 0:
            errors.append("horizon_bars_invalid")
        structural = str(self.stop_policy or "").lower() in {"structural_plus_time", "structural_time", "structural"}
        if self.stop_atr_mult is not None and self.stop_atr_mult <= 0 and not structural:
            errors.append("stop_atr_mult_invalid")
        if self.target_rr is not None and self.target_rr <= 0:
            errors.append("target_rr_invalid")
        if self.retrace_fraction is not None and not 0 < self.retrace_fraction < 1:
            errors.append("retrace_fraction_invalid")
        for field in ("break_even_rr", "trailing_activation_rr", "trailing_atr_mult"):
            value = getattr(self, field)
            if value is not None and value <= 0:
                errors.append(f"{field}_invalid")
        if self.hard_stop_bps is not None and self.hard_stop_bps <= 0:
            errors.append("hard_stop_bps_invalid")
        for field in ("break_even_trigger_bps", "profit_lock_trigger_bps", "profit_lock_bps"):
            value = getattr(self, field)
            if value is not None and value <= 0:
                errors.append(f"{field}_invalid")
        if self.break_even_trigger_bps is not None and self.hard_stop_bps is None:
            errors.append("break_even_trigger_requires_hard_stop")
        if self.profit_lock_trigger_bps is not None and self.hard_stop_bps is None:
            errors.append("profit_lock_trigger_requires_hard_stop")
        if self.profit_lock_bps is not None and self.profit_lock_trigger_bps is None:
            errors.append("profit_lock_requires_trigger")
        if self.profit_lock_bps is not None and self.profit_lock_trigger_bps is not None and self.profit_lock_bps >= self.profit_lock_trigger_bps:
            errors.append("profit_lock_must_be_below_trigger")
        if self.mfe_stop_steps is not None:
            if self.hard_stop_bps is None:
                errors.append("mfe_stop_steps_requires_hard_stop")
            previous_trigger = 0.0
            previous_stop = -float(self.hard_stop_bps or 0.0)
            for step in self.mfe_stop_steps:
                if not isinstance(step, (tuple, list)) or len(step) != 2:
                    errors.append("mfe_stop_step_invalid")
                    continue
                try:
                    trigger, stop_bps = float(step[0]), float(step[1])
                except (TypeError, ValueError):
                    errors.append("mfe_stop_step_invalid")
                    continue
                if not math.isfinite(trigger) or not math.isfinite(stop_bps) or trigger <= 0:
                    errors.append("mfe_stop_step_invalid")
                if trigger <= previous_trigger:
                    errors.append("mfe_stop_triggers_not_increasing")
                if stop_bps <= previous_stop:
                    errors.append("mfe_stop_levels_not_tightening")
                previous_trigger, previous_stop = trigger, stop_bps
        if self.stale_high_tighten_bars is not None:
            if self.mfe_stop_steps is None:
                errors.append("stale_high_tighten_requires_mfe_steps")
            if self.stale_high_tighten_bars < 1:
                errors.append("stale_high_tighten_bars_invalid")
        if self.mfe_step_max_trigger_age_bars is not None:
            if self.mfe_stop_steps is None:
                errors.append("mfe_step_age_guard_requires_mfe_steps")
            if self.mfe_step_max_trigger_age_bars < 1:
                errors.append("mfe_step_max_trigger_age_bars_invalid")
        stale_fields = (self.stale_high_min_age_bars, self.stale_high_bars, self.stale_high_giveback_fraction)
        if any(value is not None for value in stale_fields):
            if self.stale_high_min_age_bars is None or self.stale_high_min_age_bars < 1:
                errors.append("stale_high_min_age_bars_invalid")
            if self.stale_high_bars is None or self.stale_high_bars < 1:
                errors.append("stale_high_bars_invalid")
            if self.stale_high_giveback_fraction is None or not 0 < self.stale_high_giveback_fraction <= 1:
                errors.append("stale_high_giveback_fraction_invalid")
            if not math.isfinite(float(self.stale_high_exit_floor_bps)):
                errors.append("stale_high_exit_floor_bps_invalid")
        if (self.break_even_rr is not None or self.trailing_activation_rr is not None or self.trailing_atr_mult is not None) and self.stop_atr_mult is None and not structural:
            errors.append("dynamic_exit_requires_initial_stop")
        if self.trailing_activation_rr is not None and self.trailing_atr_mult is None:
            errors.append("trailing_activation_requires_trailing_atr")
        if structural:
            if self.structural_level not in {
                "low", "signal_low", "local3_low", "prev_low", "low20_prev", "low48_prev", "low50_prev", "low96_prev",
                # SHORT invalidation levels.  These are deliberately
                # explicit so a structural stop cannot silently use a lower
                # support level for a short position.
                "high", "signal_high", "local3_high", "prev_high", "high20_prev", "high48_prev", "high50_prev", "high96_prev",
                # Explicit causal multi-bar setup ceiling supplied at signal time.
                "setup_high",
            }:
                errors.append("structural_level_invalid")
            if self.structural_buffer_atr is None or self.structural_buffer_atr < 0:
                errors.append("structural_buffer_atr_invalid")
            if self.structural_trigger not in {"intrabar", "close1", "close2"}:
                errors.append("structural_trigger_invalid")
            if self.structural_activation_bars < 0:
                errors.append("structural_activation_bars_invalid")
            if self.catastrophic_stop_pct is not None and self.catastrophic_stop_pct <= 0:
                errors.append("catastrophic_stop_pct_invalid")
            if self.time_arm_bars is None or self.time_arm_bars < 1:
                errors.append("time_arm_bars_invalid")
            if self.time_persistence_bars is None or self.time_persistence_bars < 1:
                errors.append("time_persistence_bars_invalid")
            if self.time_confirmation_mode not in {"checkpoint", "rolling"}:
                errors.append("time_confirmation_mode_invalid")
            if self.time_confirmation_mode == "checkpoint" and (self.time_confirm_bars is None or self.time_confirm_bars < 1):
                errors.append("time_confirm_bars_invalid")
            if self.time_mode not in {"flow_neg", "ema_flow_neg", "ema_and_flow"}:
                errors.append("time_mode_invalid")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    candidate_id: str
    candidate_version: str
    sleeve: str
    side: str
    timeframe: str
    regime_id: str
    symbols: tuple[str, ...]
    execution_profile: ExecutionProfile
    exit_spec: ExitSpec
    data_snapshot_id: str
    context_snapshot_id: str | None = None
    scenario: str = "base"
    engine: str = ENGINE_ID
    base_latency_bars: int = 0
    latency_grid: tuple[int, ...] = (0, 1, 2, 4)
    recent_days: int = 120
    holdout_days: int = 54
    random_runs: int = 500
    random_seed: int = 20260813
    # Some execution venues/coins may have a deliberately declared setup
    # confirmation delay.  This mapping is optional; when absent the single
    # ``base_latency_bars`` value remains the contract.  It is never inferred
    # from holdout/recent performance.
    symbol_latency_bars: Mapping[str, int] | None = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        profile_ok, profile_errors = self.execution_profile.validate()
        if not profile_ok:
            errors.extend(f"profile.{item}" for item in profile_errors)
        if self.execution_profile.timeframe != self.timeframe:
            errors.append("profile_timeframe_mismatch")
        if int(self.execution_profile.horizon_bars) != int(self.exit_spec.horizon_bars):
            errors.append("profile_horizon_mismatch")
        if self.regime_id not in REGIME_SPECS:
            errors.append("unknown_regime")
        if self.side not in {"LONG", "SHORT"}:
            errors.append("side_invalid")
        if self.base_latency_bars < 0:
            errors.append("base_latency_invalid")
        if int(self.execution_profile.entry_latency_bars) != int(self.base_latency_bars):
            errors.append("profile_entry_latency_mismatch")
        if any(int(value) < 0 for value in self.latency_grid):
            errors.append("latency_grid_invalid")
        if self.base_latency_bars not in self.latency_grid:
            errors.append("base_latency_not_in_latency_grid")
        if self.symbol_latency_bars is not None:
            for symbol, value in self.symbol_latency_bars.items():
                if str(symbol) not in self.symbols:
                    errors.append(f"symbol_latency_unknown_symbol:{symbol}")
                try:
                    if int(value) < 0:
                        errors.append(f"symbol_latency_invalid:{symbol}")
                except (TypeError, ValueError):
                    errors.append(f"symbol_latency_invalid:{symbol}")
        errors.extend(f"exit.{item}" for item in self.exit_spec.validate())
        if not self.symbols:
            errors.append("symbols_missing")
        return errors

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["symbols"] = list(self.symbols)
        value["latency_grid"] = list(self.latency_grid)
        value["execution_profile"] = self.execution_profile.to_dict()
        value["exit_spec"] = self.exit_spec.to_dict()
        value["schema_version"] = SCHEMA_VERSION
        value["experiment_hash"] = canonical_hash(value)
        return value


def _timeframe_delta(timeframe: str) -> timedelta:
    try:
        return TIMEFRAME_DELTAS[str(timeframe).lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported timeframe: {timeframe}") from exc


def normalize_frame(frame: pd.DataFrame, *, timeframe: str) -> pd.DataFrame:
    """Return a UTC, sorted OHLC frame without silently repairing duplicates."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    value = frame.copy()
    if "timestamp" in value.columns and not isinstance(value.index, pd.DatetimeIndex):
        value = value.set_index("timestamp")
    if not isinstance(value.index, pd.DatetimeIndex):
        raise ValueError("frame requires a DatetimeIndex or timestamp column")
    value.index = pd.to_datetime(value.index, utc=True, errors="raise")
    if value.index.has_duplicates:
        raise ValueError("duplicate candle timestamps")
    value = value.sort_index()
    required = {"open", "high", "low", "close"}
    missing = sorted(required.difference(value.columns))
    if missing:
        raise ValueError(f"missing OHLC columns: {missing}")
    for column in required:
        value[column] = pd.to_numeric(value[column], errors="coerce")
    if value[list(required)].isna().any().any():
        raise ValueError("OHLC contains non-numeric or missing values")
    value.attrs["timeframe"] = str(timeframe)
    value.attrs["expected_delta"] = _timeframe_delta(timeframe)
    return value


def frame_data_quality(frame: pd.DataFrame, *, timeframe: str) -> dict[str, Any]:
    """Describe continuity; gaps are a hard comparability issue, not a fill."""

    value = normalize_frame(frame, timeframe=timeframe)
    delta = _timeframe_delta(timeframe)
    diffs = value.index.to_series().diff().dropna()
    gap_mask = diffs > pd.Timedelta(delta)
    gaps = [
        {
            "after": value.index[pos].isoformat(),
            "before": value.index[pos + 1].isoformat(),
            "missing_bars": max(0, int(diffs.iloc[pos].total_seconds() / delta.total_seconds()) - 1),
        }
        for pos in np.flatnonzero(gap_mask.to_numpy())
    ]
    return {
        "rows": int(len(value)),
        "start": value.index.min().isoformat() if len(value) else None,
        "end": value.index.max().isoformat() if len(value) else None,
        "expected_delta": str(delta),
        "gap_count": len(gaps),
        "gaps": gaps[:50],
        "duplicate_count": int(value.index.duplicated().sum()),
    }


def _rolling_efficiency(close: pd.Series, window: int = 96) -> pd.Series:
    direction = (close - close.shift(window)).abs()
    travel = close.diff().abs().rolling(window, min_periods=window).sum()
    return (direction / travel.replace(0, np.nan)).clip(lower=0, upper=1)


def _atr_and_rank(frame: pd.DataFrame, atr_window: int = 14, rank_window: int = 240) -> tuple[pd.Series, pd.Series, pd.Series]:
    config = RegimeConfig(
        efficiency_window=DEFAULT_REGIME_CONFIG.efficiency_window,
        atr_window=atr_window,
        atr_rank_window=rank_window,
        atr_rank_min_periods=max(atr_window, rank_window // 2),
        min_dwell_bars=1,
    )
    table = build_regime_table(frame, config=config, stable=False)
    return table["atr_14"], table["atr_rank_240"], table["shock_ratio"]


def classify_regimes(frame: pd.DataFrame, *, timeframe: str = "1h") -> pd.DataFrame:
    """Create the canonical causal regime table from closed candles only."""

    value = normalize_frame(frame, timeframe=timeframe)
    return build_regime_table(value, config=DEFAULT_REGIME_CONFIG, stable=True)


def _signal_indices(frame: pd.DataFrame, signal: pd.Series | Sequence[bool], regime: pd.Series, *, timeframe: str) -> list[int]:
    signal_series = pd.Series(signal, index=frame.index) if not isinstance(signal, pd.Series) else signal.reindex(frame.index).fillna(False)
    mask = signal_series.astype(bool) & regime.reindex(frame.index).fillna(False) & frame.index.to_series().notna()
    return [int(i) for i in np.flatnonzero(mask.to_numpy())]


def _is_contiguous(index: pd.DatetimeIndex, start: int, end: int, delta: timedelta) -> bool:
    if start < 0 or end >= len(index) or start > end:
        return False
    if end - start < 1:
        return True
    diffs = index[start : end + 1].to_series().diff().dropna()
    return bool((diffs == pd.Timedelta(delta)).all())


def _atr_at(frame: pd.DataFrame, signal_index: int) -> float:
    for column in ("atr_14", "atr14"):
        if column not in frame.columns:
            continue
        candidate = frame[column].iloc[signal_index]
        if pd.notna(candidate) and float(candidate) > 0:
            return float(candidate)
    atr, _, _ = _atr_and_rank(frame)
    candidate = atr.iloc[signal_index]
    return float(candidate) if pd.notna(candidate) and float(candidate) > 0 else math.nan


def replay_events(
    frame: pd.DataFrame,
    signal_indices: Iterable[int],
    *,
    side: str,
    profile: ExecutionProfile,
    exit_spec: ExitSpec,
    latency_bars: int | None = None,
    scenario: str = "base",
    stress_bps_override: float | None = None,
    timeframe: str | None = None,
) -> list[dict[str, Any]]:
    """Replay events with explicit candle indices and causal protection levels."""

    tf = timeframe or str(frame.attrs.get("timeframe") or profile.timeframe)
    value = normalize_frame(frame, timeframe=tf)
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    if latency_bars is None:
        latency_bars = int(profile.entry_latency_bars)
    if latency_bars < 0:
        raise ValueError("latency_bars must be non-negative")
    if exit_spec.validate():
        raise ValueError(f"invalid exit spec: {exit_spec.validate()}")
    direction = 1.0 if side == "LONG" else -1.0
    delta = _timeframe_delta(tf)
    fee_bps = float(profile.fee_bps_per_side) * 2.0
    slip_bps = float(profile.slippage_bps_per_side) * 2.0
    stress_bps = float(stress_bps_override if stress_bps_override is not None else profile.stress_bps) if scenario == "stress" else 0.0
    index = value.index
    opens = value["open"].to_numpy(dtype=float)
    highs = value["high"].to_numpy(dtype=float)
    lows = value["low"].to_numpy(dtype=float)
    closes = value["close"].to_numpy(dtype=float)
    atr_values: np.ndarray | None = None
    for atr_column in ("atr_14", "atr14"):
        if atr_column in value.columns:
            atr_values = pd.to_numeric(value[atr_column], errors="coerce").to_numpy(dtype=float)
            break
    if atr_values is None:
        atr_values = _atr_and_rank(value)[0].to_numpy(dtype=float)
    execution_profile_hash = str(profile.to_dict().get("profile_hash") or "")

    def _stop_market_raw_price(bar_index: int, stop_price: float) -> float:
        """Use the adverse candle open when price gaps through a stop."""
        bar_open = float(opens[bar_index])
        if direction > 0 and bar_open <= float(stop_price):
            return bar_open
        if direction < 0 and bar_open >= float(stop_price):
            return bar_open
        return float(stop_price)

    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for raw_signal_index in signal_indices:
        signal_index = int(raw_signal_index)
        entry_index = signal_index + 1 + int(latency_bars)
        exit_deadline = entry_index + int(exit_spec.horizon_bars) - 1
        if (signal_index, entry_index) in seen:
            continue
        seen.add((signal_index, entry_index))
        if entry_index >= len(value) or exit_deadline >= len(value):
            continue
        if signal_index < 0 or not _is_contiguous(value.index, signal_index, exit_deadline, delta):
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        atr = float(atr_values[signal_index]) if signal_index < len(atr_values) else math.nan
        stop = target = None
        structural_stop = guard_stop = None
        stop_clamped_to_guard = False
        structural_policy = str(exit_spec.stop_policy or "").lower() in {"structural_plus_time", "structural_time", "structural"}
        if structural_policy:
            signal_row = value.iloc[signal_index]
            if exit_spec.structural_level == "local3_low":
                local_lows = pd.to_numeric(value["low"], errors="coerce").iloc[max(0, signal_index - 2): signal_index + 1]
                base = local_lows.min() if len(local_lows) else math.nan
            elif exit_spec.structural_level == "local3_high":
                local_highs = pd.to_numeric(value["high"], errors="coerce").iloc[max(0, signal_index - 2): signal_index + 1]
                base = local_highs.max() if len(local_highs) else math.nan
            else:
                level_name = {
                    "signal_low": "low",
                    "signal_high": "high",
                }.get(str(exit_spec.structural_level), str(exit_spec.structural_level))
                base = pd.to_numeric(signal_row.get(level_name), errors="coerce")
            buffer_atr = float(exit_spec.structural_buffer_atr or 0.0)
            if pd.notna(base) and math.isfinite(atr) and atr > 0:
                structural_stop = float(base) - direction * buffer_atr * atr
                if exit_spec.catastrophic_stop_pct is not None:
                    guard_stop = entry - direction * float(exit_spec.catastrophic_stop_pct) * entry
                    if direction > 0 and structural_stop < guard_stop:
                        stop, stop_clamped_to_guard = guard_stop, True
                    elif direction < 0 and structural_stop > guard_stop:
                        stop, stop_clamped_to_guard = guard_stop, True
                    else:
                        stop = structural_stop
                else:
                    stop = structural_stop
            if stop is None or (direction > 0 and stop >= entry) or (direction < 0 and stop <= entry):
                continue
        elif exit_spec.stop_atr_mult is not None and math.isfinite(atr):
            stop = entry - direction * float(exit_spec.stop_atr_mult) * atr
        elif exit_spec.hard_stop_bps is not None:
            # Fixed distance is expressed as a price excursion.  Do not
            # multiply here by leverage: leverage belongs to the explicit
            # margin projection fields, while the execution stop is a price.
            stop = entry - direction * (float(exit_spec.hard_stop_bps) / 10000.0) * entry
        initial_stop = stop
        if exit_spec.target_rr is not None and stop is not None:
            target = entry + direction * float(exit_spec.target_rr) * abs(entry - stop)
        exit_index = exit_deadline
        exit_reason = "MAX_TIME"
        stop_reason = "STOP"
        peak_favorable_bps = 0.0
        bars_since_high = 0
        favorable_values: list[float] = []
        adverse_values: list[float] = []
        structural_close_streak = 0
        time_armed = False
        time_arm_index: int | None = None
        time_failure_streak = 0
        # ``mfe_step_index`` starts below the first ladder rung.  It is
        # advanced only after the current candle has been tested, making every
        # ratchet effective from the next candle and preserving causal parity.
        mfe_step_index = -1
        mfe_step_seen = [False] * len(exit_spec.mfe_stop_steps or ())
        stale_tighten_applied = False
        stale_tighten_moved = False
        for current_index in range(entry_index, exit_deadline + 1):
            high = float(highs[current_index])
            low = float(lows[current_index])
            close = float(closes[current_index])
            bars_held = current_index - entry_index + 1
            if direction > 0:
                current_favorable_bps = (high - entry) / entry * 10000.0
                favorable_values.append(current_favorable_bps)
                adverse_values.append((low - entry) / entry * 10000.0)
                default_stop_hit = stop is not None and low <= stop
                target_hit = target is not None and high >= target
            else:
                current_favorable_bps = (entry - low) / entry * 10000.0
                favorable_values.append(current_favorable_bps)
                adverse_values.append((entry - high) / entry * 10000.0)
                default_stop_hit = stop is not None and high >= stop
                target_hit = target is not None and low <= target
            new_high = current_favorable_bps > peak_favorable_bps
            if new_high:
                peak_favorable_bps = current_favorable_bps
                bars_since_high = 0
            else:
                bars_since_high += 1
            structural_close_hit = False
            if structural_policy:
                # The catastrophic guard remains intrabar regardless of the
                # structural trigger.  A structure stop may be intrabar or a
                # one/two-close confirmation, with the latter filled at the
                # next open to avoid same-bar look-ahead.
                guard_hit = guard_stop is not None and ((direction > 0 and low <= guard_stop) or (direction < 0 and high >= guard_stop))
                structure_active = bars_held >= int(exit_spec.structural_activation_bars)
                if guard_hit:
                    stop_hit, exit_stop, stop_reason = True, guard_stop, "CATASTROPHIC_GUARD"
                elif structure_active and exit_spec.structural_trigger == "intrabar":
                    stop_hit, exit_stop, stop_reason = default_stop_hit, stop, "STRUCTURAL_STOP"
                else:
                    stop_hit, exit_stop = False, stop
                    if structure_active and exit_spec.structural_trigger in {"close1", "close2"}:
                        below = (close <= float(structural_stop)) if direction > 0 else (close >= float(structural_stop))
                        structural_close_streak = structural_close_streak + 1 if below else 0
                        required = 2 if exit_spec.structural_trigger == "close2" else 1
                        structural_close_hit = structural_close_streak >= required
            else:
                stop_hit, exit_stop = default_stop_hit, stop
            # The common contract is deliberately explicit for a candle that
            # touches both levels: protective stop wins over target.
            if stop_hit:
                exit_index, exit_reason = current_index, stop_reason
                exit_price = _stop_market_raw_price(current_index, float(exit_stop))
                break
            if structural_close_hit:
                exit_index = min(current_index + 1, exit_deadline)
                exit_price = float(opens[exit_index]) if exit_index > current_index else close
                exit_reason = "STRUCTURAL_CLOSE_STOP"
                break
            if target_hit:
                exit_index, exit_reason = current_index, "TARGET"
                exit_price = float(target)
                break
            if exit_spec.retrace_fraction is not None and current_index > entry_index and peak_favorable_bps > 0:
                current_close_favorable = direction * (close - entry) / entry * 10000.0
                retrace_floor = peak_favorable_bps * (1.0 - float(exit_spec.retrace_fraction))
                if current_close_favorable <= retrace_floor:
                    exit_index, exit_reason = current_index, "RETRACE"
                    exit_price = close
                    break
            # A stale-high exit is intentionally based on the running MFE,
            # not the final ``time_to_mfe`` diagnostic.  It can therefore be
            # evaluated live without future leakage: once the minimum age and
            # stale-bar count are satisfied, the closed-candle giveback is
            # checked and the next open is used for the fill.
            if (
                exit_spec.stale_high_min_age_bars is not None
                and exit_spec.stale_high_bars is not None
                and exit_spec.stale_high_giveback_fraction is not None
                and bars_held >= int(exit_spec.stale_high_min_age_bars)
                and bars_since_high >= int(exit_spec.stale_high_bars)
                and peak_favorable_bps > 0.0
            ):
                current_close_favorable = direction * (close - entry) / entry * 10000.0
                giveback = (peak_favorable_bps - current_close_favorable) / peak_favorable_bps
                if (
                    giveback >= float(exit_spec.stale_high_giveback_fraction)
                    and current_close_favorable <= float(exit_spec.stale_high_exit_floor_bps)
                ):
                    exit_index = min(current_index + 1, exit_deadline)
                    exit_price = float(opens[exit_index]) if exit_index > current_index else close
                    exit_reason = "STALE_CONTINUATION"
                    break
            # Position-management updates are effective from the next bar.
            # This mirrors the live paper broker: first test the existing
            # protective levels, then ratchet a break-even/trailing stop using
            # information known at this candle close.
            if initial_stop is not None and math.isfinite(initial_stop):
                risk_bps = abs(entry - float(initial_stop)) / entry * 10000.0
                if exit_spec.break_even_rr is not None and peak_favorable_bps >= risk_bps * float(exit_spec.break_even_rr):
                    if direction > 0:
                        if stop is None or stop < entry:
                            stop = entry
                            stop_reason = "BREAK_EVEN"
                    else:
                        if stop is None or stop > entry:
                            stop = entry
                            stop_reason = "BREAK_EVEN"
                # Fixed-bps protection is deliberately separate from the
                # ATR/RR controls above.  It is updated only after this bar's
                # stop/target tests, so an intrabar trigger cannot look into
                # the remainder of the same candle.
                if exit_spec.break_even_trigger_bps is not None and peak_favorable_bps >= float(exit_spec.break_even_trigger_bps):
                    if direction > 0:
                        if stop is None or stop < entry:
                            stop = entry
                            stop_reason = "BREAK_EVEN"
                    else:
                        if stop is None or stop > entry:
                            stop = entry
                            stop_reason = "BREAK_EVEN"
                if (
                    exit_spec.profit_lock_trigger_bps is not None
                    and exit_spec.profit_lock_bps is not None
                    and peak_favorable_bps >= float(exit_spec.profit_lock_trigger_bps)
                ):
                    lock_price = entry + direction * (float(exit_spec.profit_lock_bps) / 10000.0) * entry
                    if direction > 0:
                        if stop is None or lock_price > stop:
                            stop = lock_price
                            stop_reason = "PROFIT_LOCK"
                    else:
                        if stop is None or lock_price < stop:
                            stop = lock_price
                            stop_reason = "PROFIT_LOCK"
                # MFE ladder protection is separate from fixed BE/lock.  The
                # ladder is monotonic: once a favorable trigger is reached,
                # the corresponding stop can only tighten.  Values are signed
                # bps from entry, so +50/+150 are profitable stops and -300 is
                # a reduced-loss stop.
                if exit_spec.mfe_stop_steps:
                    eligible_step = mfe_step_index
                    for step_index, step in enumerate(exit_spec.mfe_stop_steps):
                        if not mfe_step_seen[step_index] and peak_favorable_bps >= float(step[0]):
                            # The first closed candle reaching a rung is the
                            # only moment at which its age guard can pass.
                            # Future bars cannot retroactively activate it.
                            mfe_step_seen[step_index] = True
                            if (
                                exit_spec.mfe_step_max_trigger_age_bars is None
                                or bars_held <= int(exit_spec.mfe_step_max_trigger_age_bars)
                            ):
                                eligible_step = max(eligible_step, step_index)
                    if eligible_step > mfe_step_index:
                        mfe_step_index = eligible_step
                        signed_stop_bps = float(exit_spec.mfe_stop_steps[mfe_step_index][1])
                        ladder_stop = entry + direction * (signed_stop_bps / 10000.0) * entry
                        if direction > 0:
                            if stop is None or ladder_stop > stop:
                                stop = ladder_stop
                                stop_reason = "MFE_STEP"
                        else:
                            if stop is None or ladder_stop < stop:
                                stop = ladder_stop
                                stop_reason = "MFE_STEP"
                    # A stale high tightens exactly one additional rung.  It
                    # does not close the position and never moves a stop
                    # backwards.  The running-MFE counter is known at this
                    # closed candle, so the update becomes live next bar.
                    if (
                        exit_spec.stale_high_tighten_bars is not None
                        and not stale_tighten_applied
                        and peak_favorable_bps > 0.0
                        and bars_held >= int(exit_spec.stale_high_tighten_bars)
                        and bars_since_high >= int(exit_spec.stale_high_tighten_bars)
                    ):
                        next_step = min(mfe_step_index + 1, len(exit_spec.mfe_stop_steps) - 1)
                        if next_step > mfe_step_index:
                            mfe_step_index = next_step
                            stale_tighten_moved = True
                            signed_stop_bps = float(exit_spec.mfe_stop_steps[mfe_step_index][1])
                            ladder_stop = entry + direction * (signed_stop_bps / 10000.0) * entry
                            if direction > 0:
                                if stop is None or ladder_stop > stop:
                                    stop = ladder_stop
                                    stop_reason = "STALE_TIGHTEN"
                            else:
                                if stop is None or ladder_stop < stop:
                                    stop = ladder_stop
                                    stop_reason = "STALE_TIGHTEN"
                        stale_tighten_applied = True
                if exit_spec.trailing_activation_rr is not None and exit_spec.trailing_atr_mult is not None and peak_favorable_bps >= risk_bps * float(exit_spec.trailing_activation_rr):
                    current_atr = float(atr_values[current_index]) if current_index < len(atr_values) else math.nan
                    if not math.isfinite(current_atr) or current_atr <= 0:
                        current_atr = atr
                    if math.isfinite(current_atr) and current_atr > 0:
                        candidate_stop = (close - float(exit_spec.trailing_atr_mult) * current_atr) if direction > 0 else (close + float(exit_spec.trailing_atr_mult) * current_atr)
                        if direction > 0:
                            if stop is None or candidate_stop > stop:
                                stop = candidate_stop
                                stop_reason = "TRAIL"
                        else:
                            if stop is None or candidate_stop < stop:
                                stop = candidate_stop
                                stop_reason = "TRAIL"
            if exit_spec.time_arm_bars is not None and exit_spec.time_persistence_bars is not None and bars_held >= int(exit_spec.time_arm_bars):
                def _time_predicate(threshold_bps: float) -> bool:
                    flow_value = pd.to_numeric(value.iloc[current_index].get("flow_delta"), errors="coerce")
                    if pd.isna(flow_value):
                        return False
                    current_signed_return = direction * (close - entry) / entry * 10000.0
                    if current_signed_return > float(threshold_bps):
                        return False
                    flow_adverse = float(flow_value) < 0.0 if direction > 0 else float(flow_value) > 0.0
                    if not flow_adverse:
                        return False
                    if exit_spec.time_mode == "flow_neg":
                        return True
                    ema_value = pd.to_numeric(value.iloc[current_index].get("ema24"), errors="coerce")
                    if pd.isna(ema_value):
                        return False
                    return (close <= float(ema_value) if direction > 0 else close >= float(ema_value)) and flow_adverse

                if not time_armed and _time_predicate(exit_spec.time_arm_threshold_bps):
                    time_armed = True
                    time_arm_index = current_index
                    time_failure_streak = 0
                if time_armed:
                    time_failure_streak = time_failure_streak + 1 if _time_predicate(exit_spec.time_confirm_threshold_bps) else 0
                    checkpoint_ready = exit_spec.time_confirmation_mode == "rolling" or (exit_spec.time_confirm_bars is not None and bars_held == int(exit_spec.time_confirm_bars))
                    if checkpoint_ready and time_failure_streak >= int(exit_spec.time_persistence_bars):
                        exit_index = min(current_index + 1, exit_deadline)
                        exit_price = float(opens[exit_index]) if exit_index > current_index else close
                        exit_reason = "TIME_THESIS_CONFIRM"
                        break
        else:
            exit_price = float(closes[exit_deadline])
        gross_bps = direction * (exit_price - entry) / entry * 10000.0
        net_bps = gross_bps - fee_bps - slip_bps - stress_bps
        leverage = float(getattr(profile, "leverage", 1.0) or 1.0)
        rows.append(
            {
                "symbol": str(value.attrs.get("symbol", "UNKNOWN")),
                "side": side,
                "signal_time": index[signal_index].isoformat(),
                "entry_time": index[entry_index].isoformat(),
                "exit_time": index[exit_index].isoformat(),
                # Legacy time fields are candle-open labels, not observation
                # times. Intrabar outcomes are conservatively available at
                # that candle's close when only OHLC is known.
                "signal_available_at": (index[signal_index] + delta).isoformat(),
                "outcome_available_at": (index[exit_index] + delta).isoformat(),
                "timestamp_basis": "candle_open_labels_with_explicit_availability",
                "signal_index": signal_index,
                "entry_index": entry_index,
                "exit_index": exit_index,
                "entry_latency_bars": int(latency_bars),
                "bars_held": int(exit_index - entry_index + 1),
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_return_bps": float(gross_bps),
                "net_return_bps": float(net_bps),
                # Price-return fields remain unlevered and are the canonical
                # alpha metrics.  Margin fields are explicit projections for
                # the selected execution profile; consumers must not confuse
                # them with a new signal edge.
                "leverage": leverage,
                "margin_gross_return_bps": float(gross_bps * leverage),
                "margin_return_bps": float(net_bps * leverage),
                "margin_return_pct": float(net_bps * leverage / 100.0),
                "fees_bps": fee_bps,
                "slippage_bps": slip_bps,
                "stress_bps": stress_bps,
                "exit_reason": exit_reason,
                "initial_stop_price": float(initial_stop) if initial_stop is not None else None,
                "final_stop_price": float(stop) if stop is not None else None,
                "structural_stop_price": float(structural_stop) if structural_stop is not None else None,
                "catastrophic_guard_price": float(guard_stop) if guard_stop is not None else None,
                "stop_clamped_to_guard": bool(stop_clamped_to_guard),
                "structural_trigger": exit_spec.structural_trigger if structural_policy else None,
                "structural_activation_bars": int(exit_spec.structural_activation_bars) if structural_policy else None,
                "time_armed": bool(time_armed),
                "time_arm_index": int(time_arm_index - entry_index + 1) if time_arm_index is not None else None,
                "time_failure_streak": int(time_failure_streak),
                "mfe_bps": float(max(favorable_values) if favorable_values else 0.0),
                "mae_bps": float(min(adverse_values) if adverse_values else 0.0),
                "time_to_mfe_bars": int(np.argmax(favorable_values)) + 1 if favorable_values else None,
                "time_to_mae_bars": int(np.argmin(adverse_values)) + 1 if adverse_values else None,
                "bars_since_high_at_exit": int(bars_since_high),
                "mfe_step_index_at_exit": int(mfe_step_index),
                "mfe_step_trigger_ages": [
                    int(index + 1) if seen else None for index, seen in enumerate(mfe_step_seen)
                ],
                "stale_tighten_applied": bool(stale_tighten_applied),
                "stale_tighten_moved": bool(stale_tighten_moved),
                "scenario": scenario,
                "engine": ENGINE_ID,
                "execution_profile_id": profile.profile_id,
                "execution_profile_hash": execution_profile_hash,
                "exit_spec": exit_spec.name,
            }
        )
    return rows


def _profit_factor(returns: Sequence[float]) -> float | None:
    values = np.asarray(list(returns), dtype=float)
    if len(values) == 0:
        return None
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    if negative == 0:
        return float("inf") if positive > 0 else None
    return positive / negative


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    # Realized equity follows outcome chronology, not input order or symbol
    # concatenation. Keep synthetic timestamp-less unit examples supported.
    if rows and all(row.get("exit_time") is not None for row in rows):
        rows = sorted(rows, key=lambda row: (pd.to_datetime(row.get("outcome_available_at", row["exit_time"]), utc=True), str(row.get("symbol", "")), str(row.get("signal_time", ""))))
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("non-finite trade returns")
    equity = np.concatenate(([0.0], np.cumsum(values))) if len(values) else np.asarray([], dtype=float)
    if len(equity):
        peak = np.maximum.accumulate(equity)
        drawdown = equity - peak
        max_dd = float(abs(drawdown.min()))
    else:
        max_dd = 0.0
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "gross_return_bps": float(sum(float(row.get("gross_return_bps", 0.0)) for row in rows)),
        "pf": _profit_factor(values),
        "max_dd_bps": max_dd,
        "positive_trades": int((values > 0).sum()),
        "negative_trades": int((values < 0).sum()),
        "avg_mfe_bps": float(np.mean([float(row.get("mfe_bps", 0.0)) for row in rows])) if rows else 0.0,
        "avg_mae_bps": float(np.mean([float(row.get("mae_bps", 0.0)) for row in rows])) if rows else 0.0,
        "exit_reasons": {
            str(reason): sum(1 for row in rows if row.get("exit_reason") == reason)
            for reason in sorted({str(row.get("exit_reason")) for row in rows})
        },
    }


def _period_rows(rows: Sequence[Mapping[str, Any]], *, end: pd.Timestamp | None, days: int) -> list[Mapping[str, Any]]:
    if not rows or end is None:
        return []
    start = end - pd.Timedelta(days=int(days))
    return [
        row
        for row in rows
        if start <= pd.Timestamp(row["signal_time"]) <= end
    ]


def _bounded_period_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[Mapping[str, Any]]:
    """Select a half-open calendar window so adjacent windows cannot overlap."""

    return [
        row
        for row in rows
        if start <= pd.Timestamp(row["signal_time"]) < end
    ]


def _monte_carlo(rows: Sequence[Mapping[str, Any]], runs: int, seed: int) -> dict[str, Any]:
    returns = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    if len(returns) < 2:
        return {"status": "INSUFFICIENT", "p05_final_bps": None, "runs": int(runs)}
    rng = np.random.default_rng(int(seed))
    paths = rng.choice(returns, size=(max(1, int(runs)), len(returns)), replace=True).sum(axis=1)
    return {
          "status": "NOT_VALIDATED",
          "diagnostic_status": "PASS" if float(np.percentile(paths, 5)) > 0 else "FAIL",
          "method": "iid_trade_sum_diagnostic_not_portfolio_bootstrap",
        "p05_final_bps": float(np.percentile(paths, 5)),
        "p50_final_bps": float(np.percentile(paths, 50)),
        "runs": int(runs),
        "seed": int(seed),
    }


def _walk_forward(rows: Sequence[Mapping[str, Any]], windows: int = 6) -> dict[str, Any]:
    if len(rows) < windows:
        return {"status": "INSUFFICIENT", "positive_windows": 0, "windows": windows}
    ordered = sorted(rows, key=lambda row: row["signal_time"])
    chunks = np.array_split(np.arange(len(ordered)), windows)
    positives = sum(float(sum(float(ordered[int(i)].get("net_return_bps", 0.0)) for i in chunk)) > 0 for chunk in chunks if len(chunk))
    required = max(1, windows - 1)
    return {"status": "NOT_VALIDATED", "diagnostic_status": "PASS" if positives >= required else "FAIL", "method": "equal_trade_count_temporal_slices_no_refit", "positive_windows": int(positives), "windows": int(windows), "required_positive": int(required), "warning": "Temporal consistency is not purged rolling model refitting."}


def _lineage_frame(frame: pd.DataFrame, signal: pd.Series) -> dict[str, Any]:
    values = normalize_frame(frame, timeframe=str(frame.attrs.get("timeframe", "1h")))
    signal_series = signal.reindex(values.index).fillna(False).astype(bool)
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(values[["open", "high", "low", "close"]], index=True).to_numpy().tobytes())
    signal_hash = hashlib.sha256(pd.util.hash_pandas_object(signal_series, index=True).to_numpy().tobytes()).hexdigest()
    return {
        "rows": int(len(values)),
        "start": values.index.min().isoformat() if len(values) else None,
        "end": values.index.max().isoformat() if len(values) else None,
        "ohlc_hash": digest.hexdigest(),
        "signal_hash": signal_hash,
    }


def _missing_context(frame: pd.DataFrame, requirements: Iterable[str]) -> list[str]:
    missing: list[str] = []
    for requirement in requirements:
        columns = CONTEXT_REQUIREMENTS.get(str(requirement), ())
        if columns and not set(columns).issubset(frame.columns):
            missing.append(str(requirement))
    return missing


def _latency_control(
    frame: pd.DataFrame,
    signal_indices: Sequence[int],
    *,
    spec: ExperimentSpec,
    regime_id: str,
    base_latency_bars: int | None = None,
) -> dict[str, Any]:
    controls: dict[str, Any] = {}
    base_latency = int(spec.base_latency_bars if base_latency_bars is None else base_latency_bars)
    base_rows = replay_events(frame, signal_indices, side=spec.side, profile=spec.execution_profile, exit_spec=spec.exit_spec, latency_bars=base_latency, scenario=spec.scenario, timeframe=spec.timeframe)
    base = summarize_rows(base_rows)
    expected_count = len(signal_indices)
    base_coverage_valid = len(base_rows) == expected_count
    for latency in spec.latency_grid:
        rows = replay_events(frame, signal_indices, side=spec.side, profile=spec.execution_profile, exit_spec=spec.exit_spec, latency_bars=int(latency), scenario=spec.scenario, timeframe=spec.timeframe)
        summary = summarize_rows(rows)
        coverage_valid = len(rows) == expected_count
        controls[str(latency)] = {
            "summary": summary,
            "requested_signal_count": int(expected_count),
            "evaluated_trade_count": int(len(rows)),
            "non_comparable_count": int(max(0, expected_count - len(rows))),
            "coverage_valid": coverage_valid,
            "better_than_base": bool(
                latency != base_latency
                and base_coverage_valid
                and coverage_valid
                and len(rows) == len(base_rows)
                and summary["net_return_bps"] > base["net_return_bps"]
            ),
        }
    better = [key for key, value in controls.items() if value["better_than_base"]]
    return {
        "base_latency_bars": base_latency,
        "base": base,
        "base_requested_signal_count": int(expected_count),
        "base_evaluated_trade_count": int(len(base_rows)),
        "base_coverage_valid": base_coverage_valid,
        "by_latency": controls,
        "better_latency_bars": [int(item) for item in better],
        "coverage_valid": base_coverage_valid and all(item["coverage_valid"] for item in controls.values()),
    }


def _non_overlapping_signal_indices(
    frame: pd.DataFrame,
    signal_indices: Sequence[int],
    *,
    horizon_bars: int,
) -> list[int]:
    """Apply the execution contract's first-signal-wins policy.

    ``replay_events`` is intentionally a low-level event-study primitive and
    keeps every supplied event.  A strategy experiment must model one open
    position per symbol, however, so the evaluator filters the signal stream
    before replay.  The helper in ``event_study_core`` works with timestamps;
    this adapter keeps the evaluator's row-position representation explicit.
    """

    if not signal_indices:
        return []
    signal = pd.Series(False, index=frame.index)
    for position in signal_indices:
        if 0 <= int(position) < len(signal):
            signal.iloc[int(position)] = True
    selected = non_overlapping_event_index(frame, signal, int(horizon_bars))
    return [int(frame.index.get_loc(timestamp)) for timestamp in selected]


def _sample_exact_non_overlapping_indices(
    frame: pd.DataFrame,
    universe_indices: Sequence[int],
    *,
    count: int,
    horizon_bars: int,
    rng: np.random.Generator,
    attempts: int,
) -> list[int] | None:
    """Sample exactly ``count`` events while preserving the lifecycle.

    Sampling an oversized roster and filtering it is not an exact-count
    null: sparse candidates all survive the filter and produce too many
    events, while clustered candidates can produce too few.  Try direct
    equal-count subsets first, then draw from a deterministic maximal
    independent set as a guaranteed fallback when that set is large enough.
    """

    candidates = sorted({int(value) for value in universe_indices if 0 <= int(value) < len(frame)})
    if count < 1 or len(candidates) < count:
        return None
    candidate_array = np.asarray(candidates, dtype=int)
    for _ in range(max(1, attempts)):
        sampled = rng.choice(candidate_array, size=count, replace=False)
        selected = _non_overlapping_signal_indices(
            frame,
            sampled.tolist(),
            horizon_bars=horizon_bars,
        )
        if len(selected) == count:
            return selected
    maximal = _non_overlapping_signal_indices(frame, candidates, horizon_bars=horizon_bars)
    if len(maximal) < count:
        return None
    selected = rng.choice(np.asarray(maximal, dtype=int), size=count, replace=False)
    return sorted(int(value) for value in selected.tolist())


def _random_timing_control(
    frame: pd.DataFrame,
    eligible_indices: Sequence[int],
    *,
    universe_indices: Sequence[int] | None = None,
    spec: ExperimentSpec,
    base_latency_bars: int | None = None,
) -> dict[str, Any]:
    if len(eligible_indices) < 2:
        return {"status": "INSUFFICIENT", "p90_net_bps": None, "runs": spec.random_runs}
    rng = np.random.default_rng(int(spec.random_seed))
    # Replay each eligible event once.  The random control draws the same
    # number of events from *all eligible regime bars*, not from the signal
    # events themselves (sampling the latter makes every no-replacement sum
    # identical and falsely turns the control into a guaranteed failure).
    base_latency = int(spec.base_latency_bars if base_latency_bars is None else base_latency_bars)
    actual_rows = replay_events(
        frame,
        eligible_indices,
        side=spec.side,
        profile=spec.execution_profile,
        exit_spec=spec.exit_spec,
        latency_bars=base_latency,
        scenario=spec.scenario,
        timeframe=spec.timeframe,
    )
    actual_returns = np.asarray([float(row.get("net_return_bps", 0.0)) for row in actual_rows], dtype=float)
    universe = list(universe_indices if universe_indices is not None else eligible_indices)
    if len(actual_returns) < 2 or len(universe) < len(actual_returns):
        return {"status": "INSUFFICIENT", "p90_net_bps": None, "runs": spec.random_runs}
    values: list[float] = []
    count = len(actual_returns)
    lifecycle_horizon = int(spec.exit_spec.horizon_bars) + base_latency
    max_attempts = max(50, min(500, int(spec.random_runs) * 5))
    for _ in range(max(1, int(spec.random_runs))):
        selected_indices = _sample_exact_non_overlapping_indices(
            frame,
            universe,
            count=count,
            horizon_bars=lifecycle_horizon,
            rng=rng,
            attempts=max_attempts,
        )
        if selected_indices is None:
            return {
                "status": "INSUFFICIENT",
                "actual_net_bps": float(summarize_rows(actual_rows)["net_return_bps"]),
                "p90_net_bps": None,
                "real_event_count": int(count),
                "random_event_count": int(len(selected_indices or [])),
                "universe_event_count": int(len(universe)),
                "lifecycle": "first_signal_wins_non_overlapping",
                "sampling": "same_count_random_regime_bars_then_first_signal_wins",
                "runs": spec.random_runs,
                "seed": spec.random_seed,
                "valid_replications": len(values),
            }
        random_rows = replay_events(
            frame,
            selected_indices,
            side=spec.side,
            profile=spec.execution_profile,
            exit_spec=spec.exit_spec,
            latency_bars=base_latency,
            scenario=spec.scenario,
            timeframe=spec.timeframe,
        )
        if len(random_rows) != count:
            return {
                "status": "INSUFFICIENT",
                "actual_net_bps": float(summarize_rows(actual_rows)["net_return_bps"]),
                "p90_net_bps": None,
                "real_event_count": int(count),
                "random_event_count": int(len(random_rows)),
                "universe_event_count": int(len(universe)),
                "lifecycle": "first_signal_wins_non_overlapping",
                "sampling": "same_count_random_regime_bars_then_first_signal_wins",
                "runs": spec.random_runs,
                "seed": spec.random_seed,
                "valid_replications": len(values),
            }
        values.append(float(summarize_rows(random_rows)["net_return_bps"]))
    p90 = float(np.percentile(values, 90)) if values else None
    actual = float(summarize_rows(actual_rows)["net_return_bps"])
    return {
        "status": "PASS" if p90 is not None and actual > p90 else "FAIL",
        "actual_net_bps": actual,
        "p90_net_bps": p90,
        "real_event_count": int(len(actual_returns)),
        "random_event_count": int(count),
        "universe_event_count": int(len(universe)),
        "lifecycle": "first_signal_wins_non_overlapping",
        "sampling": "same_count_random_regime_bars_then_first_signal_wins",
        "runs": spec.random_runs,
        "seed": spec.random_seed,
        "valid_replications": len(values),
    }


def evaluate_experiment(
    frames: Mapping[str, pd.DataFrame],
    signals: Mapping[str, pd.Series],
    spec: ExperimentSpec,
) -> dict[str, Any]:
    """Evaluate one declared mechanism and emit a lineage-rich report."""

    errors = spec.validate()
    if errors:
        return {"schema_version": SCHEMA_VERSION, "status": "NON_COMPARABLE", "errors": errors, "spec": spec.to_dict()}
    selected_frames: dict[str, pd.DataFrame] = {}
    selected_signals: dict[str, pd.Series] = {}
    quality: dict[str, Any] = {}
    regimes: dict[str, Any] = {}
    for symbol in spec.symbols:
        if symbol not in frames or symbol not in signals:
            errors.append(f"missing_symbol:{symbol}")
            continue
        value = normalize_frame(frames[symbol], timeframe=spec.timeframe)
        value.attrs["symbol"] = symbol
        selected_frames[symbol] = value
        missing_context = _missing_context(value, spec.execution_profile.required_context)
        if missing_context:
            errors.extend(f"context_missing:{symbol}:{item}" for item in missing_context)
        signal = pd.Series(signals[symbol], index=signals[symbol].index).reindex(value.index).fillna(False).astype(bool)
        cached_regime = value.attrs.get("_contract_regime_table")
        regime_table = cached_regime if isinstance(cached_regime, pd.DataFrame) and cached_regime.index.equals(value.index) else classify_regimes(value, timeframe=spec.timeframe)
        regimes[symbol] = {
            "counts": regime_table["regime_id"].value_counts(dropna=False).to_dict(),
            "signal_count": int(signal.sum()),
        }
        selected_signals[symbol] = signal
        quality[symbol] = frame_data_quality(value, timeframe=spec.timeframe)
        if quality[symbol]["gap_count"]:
            errors.append(f"data_gap:{symbol}")
    if errors:
        return {"schema_version": SCHEMA_VERSION, "status": "NON_COMPARABLE", "errors": errors, "spec": spec.to_dict(), "quality": quality}
    pooled_rows: list[dict[str, Any]] = []
    per_symbol: dict[str, Any] = {}
    latency_controls: dict[str, Any] = {}
    random_controls: dict[str, Any] = {}
    for symbol, frame in selected_frames.items():
        symbol_latency = int((spec.symbol_latency_bars or {}).get(symbol, spec.base_latency_bars))
        cached_regime = frame.attrs.get("_contract_regime_table")
        regime_table = cached_regime if isinstance(cached_regime, pd.DataFrame) and cached_regime.index.equals(frame.index) else classify_regimes(frame, timeframe=spec.timeframe)
        # ``ALL_CONTEXT`` is an explicit research scope, not a classifier
        # label.  Treating it as an ordinary regime silently produced zero
        # trades for mechanism studies that intentionally span every regime.
        # Keep the broad scope opt-in and auditable through the spec field.
        regime_mask = (
            pd.Series(True, index=frame.index)
            if str(spec.regime_id).upper() == "ALL_CONTEXT"
            else regime_table["regime_id"] == spec.regime_id
        )
        raw_eligible = _signal_indices(frame, selected_signals[symbol], regime_mask, timeframe=spec.timeframe)
        eligible = _non_overlapping_signal_indices(
            frame,
            raw_eligible,
            horizon_bars=int(spec.exit_spec.horizon_bars) + symbol_latency,
        )
        regime_positions = np.flatnonzero(regime_mask.fillna(False).to_numpy())
        last_signal_index = len(frame) - symbol_latency - int(spec.exit_spec.horizon_bars) - 1
        universe = [int(item) for item in regime_positions if int(item) <= last_signal_index]
        # Keep the timing-null distribution bounded for long histories while
        # preserving the full real signal sample. The subsample is evenly
        # spaced, deterministic and still much broader than the signal set.
        universe_limit = max(300, min(1200, max(1, len(eligible)) * 3))
        if len(universe) > universe_limit:
            picks = np.linspace(0, len(universe) - 1, num=universe_limit, dtype=int)
            universe = [universe[int(item)] for item in picks]
        rows = replay_events(frame, eligible, side=spec.side, profile=spec.execution_profile, exit_spec=spec.exit_spec, latency_bars=symbol_latency, scenario=spec.scenario, timeframe=spec.timeframe)
        for row in rows:
            row["symbol"] = symbol
            row["candidate_id"] = spec.candidate_id
            row["candidate_version"] = spec.candidate_version
            row["regime_id"] = spec.regime_id
            row["sleeve"] = spec.sleeve
        pooled_rows.extend(rows)
        per_symbol[symbol] = {
            "raw_signal_count": len(raw_eligible),
            "eligible_signal_count": len(eligible),
            "overlap_removed": max(0, len(raw_eligible) - len(eligible)),
            "summary": summarize_rows(rows),
            "trades": rows,
        }
        latency_controls[symbol] = _latency_control(frame, eligible, spec=spec, regime_id=spec.regime_id, base_latency_bars=symbol_latency)
        random_controls[symbol] = _random_timing_control(frame, eligible, universe_indices=universe, spec=spec, base_latency_bars=symbol_latency)
    pooled_rows.sort(key=lambda row: row["signal_time"])
    if not pooled_rows:
        return {"schema_version": SCHEMA_VERSION, "status": "RESEARCH_MORE", "spec": spec.to_dict(), "quality": quality, "regimes": regimes, "pooled": summarize_rows([]), "per_symbol": per_symbol, "trades": []}
    # Anchor recency to the common data end, not to the last emitted signal.
    # A sparse strategy can legitimately have no signal for weeks; anchoring
    # to its last trade would silently move the "recent" window backwards and
    # report stale performance as current.  The common end is the latest
    # timestamp available across all selected symbols, preserving a comparable
    # calendar window for pooled and per-symbol research.
    end = min(pd.Timestamp(frame.index.max()) for frame in selected_frames.values() if len(frame.index))
    holdout_start = end - pd.Timedelta(days=int(spec.holdout_days))
    recent_end = holdout_start
    recent_start = recent_end - pd.Timedelta(days=int(spec.recent_days))
    recent_rows = _bounded_period_rows(pooled_rows, start=recent_start, end=recent_end)
    holdout_rows = _period_rows(pooled_rows, end=end, days=spec.holdout_days)
    pooled = summarize_rows(pooled_rows)
    recent = summarize_rows(recent_rows)
    holdout = summarize_rows(holdout_rows)
    # Stress is replayed for the same eligible signal set, not a different
    # sample.  This keeps cost stress a cost-only perturbation.
    stressed_rows = []
    for symbol, frame in selected_frames.items():
        symbol_latency = int((spec.symbol_latency_bars or {}).get(symbol, spec.base_latency_bars))
        cached_regime = frame.attrs.get("_contract_regime_table")
        regime_table = cached_regime if isinstance(cached_regime, pd.DataFrame) and cached_regime.index.equals(frame.index) else classify_regimes(frame, timeframe=spec.timeframe)
        regime_mask = (
            pd.Series(True, index=frame.index)
            if str(spec.regime_id).upper() == "ALL_CONTEXT"
            else regime_table["regime_id"] == spec.regime_id
        )
        raw_eligible = _signal_indices(frame, selected_signals[symbol], regime_mask, timeframe=spec.timeframe)
        eligible = _non_overlapping_signal_indices(
            frame,
            raw_eligible,
            horizon_bars=int(spec.exit_spec.horizon_bars) + symbol_latency,
        )
        rows = replay_events(
            frame,
            eligible,
            side=spec.side,
            profile=spec.execution_profile,
            exit_spec=spec.exit_spec,
            latency_bars=symbol_latency,
            scenario="stress",
            stress_bps_override=max(30.0, float(spec.execution_profile.stress_bps)),
            timeframe=spec.timeframe,
        )
        for row in rows:
            row["symbol"] = symbol
            row["candidate_id"] = spec.candidate_id
            row["candidate_version"] = spec.candidate_version
            row["regime_id"] = spec.regime_id
            row["sleeve"] = spec.sleeve
        stressed_rows.extend(rows)
    stress = summarize_rows(stressed_rows)
    wf = _walk_forward(recent_rows)
    mc = _monte_carlo(recent_rows, spec.random_runs, spec.random_seed)
    all_latency_better = sorted({latency for item in latency_controls.values() for latency in item["better_latency_bars"]})
    latency_coverage_valid = all(item.get("coverage_valid") is True for item in latency_controls.values())
    random_pass = all(item.get("status") == "PASS" for item in random_controls.values())
    gates = {
        "contract_valid": {"status": "PASS", "details": spec.execution_profile.to_dict()},
        "minimum_closed_trades": {
            "status": "PASS" if int(pooled["trade_count"]) >= MINIMUM_CLOSED_TRADES else "FAIL",
            "value": int(pooled["trade_count"]),
            "required": MINIMUM_CLOSED_TRADES,
        },
        "full_pf": {"status": "PASS" if (pooled["pf"] is not None and pooled["pf"] >= 1.2) else "FAIL", "value": pooled["pf"]},
        "recent_positive": {"status": "PASS" if recent["net_return_bps"] > 0 else "FAIL", "value": recent["net_return_bps"]},
        "holdout_positive": {"status": "PASS" if holdout["net_return_bps"] > 0 else "FAIL", "value": holdout["net_return_bps"]},
        "stress_positive": {"status": "PASS" if stress["net_return_bps"] > 0 else "FAIL", "value": stress["net_return_bps"]},
        "no_better_explicit_latency": {
            "status": "PASS" if latency_coverage_valid and not all_latency_better else "FAIL" if latency_coverage_valid else "NON_COMPARABLE",
            "better_latency_bars": all_latency_better,
            "coverage_valid": latency_coverage_valid,
        },
        "random_p90_beaten": {"status": "PASS" if random_pass else "FAIL", "by_symbol": random_controls},
        "walk_forward": wf,
        "monte_carlo": mc,
    }
    hard_failures = [key for key, value in gates.items() if isinstance(value, dict) and value.get("status") == "FAIL"]
    # Unknown/missing diagnostics must not disappear at the report boundary.
    status = "PASS" if gates and all(value.get("status") == "PASS" for value in gates.values()) else "RESEARCH_MORE"
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "spec": spec.to_dict(),
        "lineage": {
            "engine": ENGINE_ID,
            "execution_profile_id": spec.execution_profile.profile_id,
            "execution_profile_hash": canonical_hash(spec.execution_profile.to_dict()),
            "data_snapshot_id": spec.data_snapshot_id,
            "context_snapshot_id": spec.context_snapshot_id,
            "input_by_symbol": {symbol: _lineage_frame(selected_frames[symbol], selected_signals[symbol]) for symbol in selected_frames},
            "regime_id": spec.regime_id,
        },
        "quality": quality,
        "regimes": regimes,
        "pooled": {"full": pooled, "recent_120d": recent, "holdout": holdout, "stress": stress},
        "evaluation_anchor": {
            "kind": "common_data_end",
            "end": end.isoformat(),
            "recent_start": recent_start.isoformat(),
            "recent_end_exclusive": recent_end.isoformat(),
            "holdout_start": holdout_start.isoformat(),
            "holdout_end_inclusive": end.isoformat(),
            "recent_days": int(spec.recent_days),
            "holdout_days": int(spec.holdout_days),
            "windows_overlap": False,
        },
        "per_symbol": per_symbol,
        "latency_controls": latency_controls,
        "random_controls": random_controls,
        "walk_forward": wf,
        "monte_carlo": mc,
        "gates": gates,
        "hard_failures": hard_failures,
        "trades": pooled_rows,
    }


def save_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Write a report atomically without touching any canonical ledger."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(report)
    payload["report_hash"] = canonical_hash(payload)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(target)
    return target
