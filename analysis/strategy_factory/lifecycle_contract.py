# -*- coding: utf-8 -*-
"""Causal execution contract for research lifecycle overlays.

The frozen parent signal is deliberately *not* defined here.  This module
defines how a parent or add leg may be managed once it exists.  It is shared
research infrastructure for the LONG lifecycle work and has four non-
negotiable rules:

* decisions use only a fully closed bar;
* a discretionary close, trim, extension or re-add is filled on the next bar
  open, never at an unobservable intra-bar MFE;
* a protective stop is active intra-bar and gap fills at the bar open;
* every leg is independent: parent and add return, horizon, stop and exit
  reason are kept separately.

It intentionally produces no strategy candidate, shadow bundle or live
order.  A research runner must validate the resulting ledger separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Iterable, Mapping, Sequence
import weakref

import numpy as np
import pandas as pd


EPSILON = 1e-12

# ``DataFrame.attrs`` deep-copies nested dictionaries in pandas.  Keeping
# full-column numpy arrays there makes a 700k-candle replay quadratic in
# accidental copies, so lifecycle caches live at module scope instead.
_NUMERIC_CACHE: dict[int, tuple[weakref.ReferenceType[pd.DataFrame], dict[str, np.ndarray]]] = {}
_VALIDATED_FRAMES: dict[int, weakref.ReferenceType[pd.DataFrame]] = {}


def _frame_cache(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    key = id(frame)
    cached = _NUMERIC_CACHE.get(key)
    if cached is not None and cached[0]() is frame:
        return cached[1]
    values: dict[str, np.ndarray] = {}
    _NUMERIC_CACHE[key] = (weakref.ref(frame), values)
    return values


def _is_validated(frame: pd.DataFrame) -> bool:
    reference = _VALIDATED_FRAMES.get(id(frame))
    return reference is not None and reference() is frame


class LifecycleDataError(ValueError):
    """Raised when a path cannot support a fail-closed lifecycle replay."""


@dataclass(frozen=True)
class ExtensionRule:
    """Closed-bar continuation test at a scheduled horizon checkpoint."""

    extension_bars: int = 0
    min_return_bps: float = 0.0
    max_bars_since_high: int = 3
    min_efficiency: float = 0.15
    min_momentum_bps: float = 0.0
    require_flow_non_negative: bool = False
    require_oi_non_negative: bool = False


@dataclass(frozen=True)
class DeRiskRule:
    """A conservative, closed-bar partial reduction rule.

    This is an overlay primitive, not an accepted alpha rule.  It waits for a
    meaningful high-water mark, a giveback, stale continuation and weak recent
    momentum before reducing only the requested fraction of the *current leg*.
    """

    enabled: bool = False
    activation_mfe_bps: float = 300.0
    stale_bars: int = 12
    giveback_fraction: float = 0.70
    max_recent_momentum_bps: float = 0.0
    reduce_fraction: float = 0.50
    allow_second_reduction: bool = False


@dataclass(frozen=True)
class LegSpec:
    """Execution and risk parameters for exactly one position leg."""

    leg_id: str
    max_horizon_bars: int
    hard_stop_bps: float
    fees_bps: float = 20.0
    slippage_bps: float = 0.0
    decision_lookback_bars: int = 6
    extension_rule: ExtensionRule | None = None
    max_extensions: int = 0
    de_risk_rule: DeRiskRule = field(default_factory=DeRiskRule)

    def __post_init__(self) -> None:
        if not self.leg_id:
            raise ValueError("leg_id is required")
        if self.max_horizon_bars < 1:
            raise ValueError("max_horizon_bars must be >= 1")
        if self.hard_stop_bps <= 0:
            raise ValueError("hard_stop_bps must be positive")
        if self.decision_lookback_bars < 1:
            raise ValueError("decision_lookback_bars must be >= 1")
        if self.max_extensions < 0:
            raise ValueError("max_extensions cannot be negative")
        if self.extension_rule and self.extension_rule.extension_bars < 1:
            raise ValueError("extension_bars must be positive when an extension rule is set")
        if not 0.0 < self.de_risk_rule.reduce_fraction <= 1.0:
            raise ValueError("reduce_fraction must be in (0, 1]")


@dataclass(frozen=True)
class PathState:
    """State observable after the close of a single bar."""

    index: int
    age_bars: int
    close_return_bps: float
    running_mfe_bps: float
    running_mae_bps: float
    bars_since_high: int
    efficiency: float
    recent_momentum_bps: float
    giveback_fraction: float
    flow_value: float | None
    oi_value: float | None
    new_high: bool


@dataclass(frozen=True)
class LifecycleAction:
    """An action decided at a bar close and executable at the next open."""

    decision_index: int
    execution_index: int
    action: str
    fraction: float
    reason: str
    state: PathState


@dataclass(frozen=True)
class LegResult:
    leg_id: str
    entry_index: int
    entry_time: str
    entry_price: float
    exit_index: int | None
    exit_time: str | None
    exit_price: float | None
    exit_reason: str
    gross_return_bps: float | None
    net_return_bps: float | None
    realized_fraction: float
    holding_bars: int | None
    scheduled_horizon_bars: int
    extension_count: int
    partial_exits: tuple[dict[str, Any], ...]
    actions: tuple[dict[str, Any], ...]
    status: str
    incomplete_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AddAllocationRule:
    """Maps causal continuation state to a risk-capped add size."""

    overlay_risk_budget_pct: float = 0.025
    add_stop_bps: float = 1000.0
    cost_buffer_bps: float = 40.0
    maximum_parent_notional_fraction: float = 0.75
    minimum_parent_return_bps: float = 0.0
    score_to_fraction: tuple[tuple[int, float], ...] = (
        (0, 0.0),
        (2, 0.25),
        (3, 0.50),
        (4, 0.75),
    )

    def __post_init__(self) -> None:
        if self.overlay_risk_budget_pct <= 0.0:
            raise ValueError("overlay_risk_budget_pct must be positive")
        if self.add_stop_bps <= 0.0:
            raise ValueError("add_stop_bps must be positive")
        if self.maximum_parent_notional_fraction <= 0.0:
            raise ValueError("maximum_parent_notional_fraction must be positive")
        previous = -1
        for score, fraction in self.score_to_fraction:
            if score < previous or not 0.0 <= fraction <= self.maximum_parent_notional_fraction:
                raise ValueError("score_to_fraction must be ordered and capped")
            previous = score


@dataclass(frozen=True)
class AddAllocation:
    eligible: bool
    reason: str
    score: int
    requested_parent_notional_fraction: float
    actual_parent_notional_fraction: float
    risk_fraction: float
    notional_usd: float


@dataclass(frozen=True)
class PortfolioCandidate:
    """One independently valid order competing for shared portfolio risk."""

    candidate_id: str
    symbol: str
    side: str
    risk_fraction: float
    expected_edge_score: float
    correlation_group: str | None = None


@dataclass(frozen=True)
class PortfolioSelection:
    accepted: tuple[PortfolioCandidate, ...]
    rejected: tuple[dict[str, str], ...]
    total_risk_fraction: float


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    cached = _frame_cache(frame)
    if name in cached:
        return cached[name]
    if name not in frame.columns:
        values = np.full(len(frame), np.nan, dtype=float)
    else:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    cached[name] = values
    return values


def _first_available(frame: pd.DataFrame, names: Iterable[str]) -> np.ndarray:
    for name in names:
        if name in frame.columns:
            return _numeric(frame, name)
    return np.full(len(frame), np.nan, dtype=float)


def validate_ohlcv(frame: pd.DataFrame) -> None:
    """Fail closed on malformed OHLCV paths rather than inventing fills."""

    if _is_validated(frame):
        return
    required = ("open", "high", "low", "close")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise LifecycleDataError(f"missing OHLC columns: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise LifecycleDataError("frame index must be a DatetimeIndex")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise LifecycleDataError("frame index must be strictly increasing and unique")
    for name in required:
        values = _numeric(frame, name)
        if not np.isfinite(values).all() or (values <= 0.0).any():
            raise LifecycleDataError(f"invalid {name} values")
    high, low = _numeric(frame, "high"), _numeric(frame, "low")
    opening, close = _numeric(frame, "open"), _numeric(frame, "close")
    if (high + EPSILON < low).any() or (high + EPSILON < np.maximum(opening, close)).any() or (low - EPSILON > np.minimum(opening, close)).any():
        raise LifecycleDataError("OHLC ordering invalid")
    _VALIDATED_FRAMES[id(frame)] = weakref.ref(frame)


def path_state(frame: pd.DataFrame, *, entry_index: int, index: int, lookback_bars: int = 6) -> PathState:
    """Compute only information available after ``index`` has closed."""

    validate_ohlcv(frame)
    if entry_index < 0 or index < entry_index or index >= len(frame):
        raise LifecycleDataError("invalid entry/index for path state")
    opening, high, low, close = (_numeric(frame, name) for name in ("open", "high", "low", "close"))
    entry = float(opening[entry_index])
    highs = high[entry_index : index + 1]
    lows = low[entry_index : index + 1]
    closes = close[entry_index : index + 1]
    running_high = float(np.max(highs))
    last_high_offset = int(np.flatnonzero(np.isclose(highs, running_high, rtol=0.0, atol=EPSILON))[-1])
    age = int(index - entry_index)
    start = max(entry_index, index - int(lookback_bars))
    step_closes = close[start : index + 1]
    path_length = float(np.abs(np.diff(step_closes)).sum())
    net_path = float(close[index] - close[start])
    efficiency = net_path / path_length if path_length > EPSILON else 0.0
    reference = float(close[index - int(lookback_bars)]) if index - int(lookback_bars) >= entry_index else entry
    recent_momentum = (float(close[index]) / reference - 1.0) * 10000.0
    running_mfe = (running_high / entry - 1.0) * 10000.0
    running_mae = (float(np.min(lows)) / entry - 1.0) * 10000.0
    current = (float(close[index]) / entry - 1.0) * 10000.0
    giveback = (running_mfe - current) / max(abs(running_mfe), EPSILON) if running_mfe > 0.0 else 0.0
    flow = _first_available(frame, ("flow_delta", "flow_z48", "delta_ratio_1h", "delta_ratio", "agg_delta_ratio"))[index]
    oi = _first_available(frame, ("oi_pct_6", "oi_pct_24", "open_interest_change"))[index]
    return PathState(
        index=int(index),
        age_bars=age,
        close_return_bps=float(current),
        running_mfe_bps=float(running_mfe),
        running_mae_bps=float(running_mae),
        bars_since_high=int(age - last_high_offset),
        efficiency=float(efficiency),
        recent_momentum_bps=float(recent_momentum),
        giveback_fraction=float(max(0.0, giveback)),
        flow_value=float(flow) if math.isfinite(float(flow)) else None,
        oi_value=float(oi) if math.isfinite(float(oi)) else None,
        new_high=bool(last_high_offset == age),
    )


def continuation_ok(state: PathState, rule: ExtensionRule) -> bool:
    """Causal extension test; no terminal return or future MFE is consulted."""

    if state.close_return_bps < rule.min_return_bps:
        return False
    if state.bars_since_high > rule.max_bars_since_high:
        return False
    if state.efficiency < rule.min_efficiency or state.recent_momentum_bps < rule.min_momentum_bps:
        return False
    if rule.require_flow_non_negative and (state.flow_value is None or state.flow_value < 0.0):
        return False
    if rule.require_oi_non_negative and (state.oi_value is None or state.oi_value < 0.0):
        return False
    return True


def de_risk_required(state: PathState, rule: DeRiskRule, *, reductions_done: int) -> bool:
    """Return true only for a state-confirmed failure, never for MFE alone."""

    if not rule.enabled:
        return False
    if reductions_done and not rule.allow_second_reduction:
        return False
    return bool(
        state.running_mfe_bps >= rule.activation_mfe_bps
        and state.bars_since_high >= rule.stale_bars
        and state.giveback_fraction >= rule.giveback_fraction
        and state.recent_momentum_bps <= rule.max_recent_momentum_bps
    )


def continuation_score(state: PathState) -> int:
    """Small transparent score for allocation, intentionally not an optimizer."""

    return sum(
        (
            int(state.close_return_bps > 0.0),
            int(state.new_high),
            int(state.bars_since_high <= 2),
            int(state.recent_momentum_bps > 0.0),
            int(state.flow_value is not None and state.flow_value >= 0.0),
            int(state.oi_value is not None and state.oi_value >= 0.0),
            int(state.efficiency >= 0.25),
        )
    )


def allocate_add(
    state: PathState,
    *,
    parent_notional_usd: float,
    parent_wallet_usd: float,
    rule: AddAllocationRule,
) -> AddAllocation:
    """Risk-first, causal add sizing.

    A losing/flat parent cannot receive an add.  The requested score fraction
    is capped both by the parent-notional ceiling and by the separate overlay
    risk budget measured using the add stop plus costs.
    """

    if parent_notional_usd <= 0.0 or parent_wallet_usd <= 0.0:
        return AddAllocation(False, "INVALID_PARENT_NOTIONAL", 0, 0.0, 0.0, 0.0, 0.0)
    if state.close_return_bps <= rule.minimum_parent_return_bps:
        return AddAllocation(False, "PARENT_NOT_POSITIVE", 0, 0.0, 0.0, 0.0, 0.0)
    score = continuation_score(state)
    requested = 0.0
    for minimum, fraction in rule.score_to_fraction:
        if score >= minimum:
            requested = float(fraction)
    if requested <= 0.0:
        return AddAllocation(False, "CONTINUATION_SCORE_TOO_LOW", score, 0.0, 0.0, 0.0, 0.0)
    stop_distance = (rule.add_stop_bps + rule.cost_buffer_bps) / 10000.0
    risk_budget_usd = parent_wallet_usd * rule.overlay_risk_budget_pct
    risk_capped_notional = risk_budget_usd / max(stop_distance, EPSILON)
    notional_ceiling = parent_notional_usd * min(requested, rule.maximum_parent_notional_fraction)
    notional = min(risk_capped_notional, notional_ceiling)
    fraction = notional / parent_notional_usd if parent_notional_usd > 0.0 else 0.0
    risk_fraction = notional / parent_wallet_usd * stop_distance
    if notional <= EPSILON:
        return AddAllocation(False, "OVERLAY_RISK_CAP", score, requested, 0.0, 0.0, 0.0)
    return AddAllocation(True, "OK", score, requested, float(fraction), float(risk_fraction), float(notional))


def select_portfolio_candidates(
    candidates: Sequence[PortfolioCandidate],
    *,
    global_risk_cap: float,
    max_per_correlation_group: int = 1,
) -> PortfolioSelection:
    """Allocate a shared risk budget by marginal edge per unit risk.

    The function is deterministic.  It is deliberately a scheduler, not a
    return forecaster: ``expected_edge_score`` must itself come from a causal,
    independently validated research model.
    """

    if global_risk_cap <= 0.0:
        raise ValueError("global_risk_cap must be positive")
    if max_per_correlation_group < 1:
        raise ValueError("max_per_correlation_group must be >= 1")
    accepted: list[PortfolioCandidate] = []
    rejected: list[dict[str, str]] = []
    group_count: dict[str, int] = {}
    used = 0.0
    order = sorted(
        candidates,
        key=lambda item: (
            -(float(item.expected_edge_score) / max(float(item.risk_fraction), EPSILON)),
            item.candidate_id,
        ),
    )
    for item in order:
        if item.risk_fraction <= 0.0 or not math.isfinite(item.risk_fraction):
            rejected.append({"candidate_id": item.candidate_id, "reason": "INVALID_RISK"})
            continue
        group = item.correlation_group or f"__{item.candidate_id}"
        if group_count.get(group, 0) >= max_per_correlation_group:
            rejected.append({"candidate_id": item.candidate_id, "reason": "CORRELATION_GROUP_CAP"})
            continue
        if used + item.risk_fraction > global_risk_cap + EPSILON:
            rejected.append({"candidate_id": item.candidate_id, "reason": "GLOBAL_RISK_CAP"})
            continue
        accepted.append(item)
        group_count[group] = group_count.get(group, 0) + 1
        used += float(item.risk_fraction)
    return PortfolioSelection(tuple(accepted), tuple(rejected), float(used))


def replay_long_leg(
    frame: pd.DataFrame,
    *,
    entry_index: int,
    spec: LegSpec,
    forced_exit_index: int | None = None,
    forced_exit_price: float | None = None,
    forced_exit_reason: str = "PARENT_EXIT",
) -> LegResult:
    """Replay one executable LONG leg on a complete 5m (or finer) path.

    The caller supplies a frame whose index represents candle opening times.
    A decision after bar ``t`` closes can execute from bar ``t + 1`` open.
    Protective stops have priority at the execution open and fill conservatively
    on gaps.  This is intentionally stricter than an OHLC MFE backtest.
    """

    validate_ohlcv(frame)
    if entry_index < 0 or entry_index >= len(frame):
        raise LifecycleDataError("entry_index is outside frame")
    if forced_exit_index is not None:
        if forced_exit_index < entry_index or forced_exit_index >= len(frame):
            raise LifecycleDataError("forced_exit_index is outside the leg path")
        if forced_exit_price is None or not math.isfinite(float(forced_exit_price)) or float(forced_exit_price) <= 0.0:
            raise LifecycleDataError("forced_exit_price must be a positive finite number")
    opening, high, low, close = (_numeric(frame, name) for name in ("open", "high", "low", "close"))
    entry_price = float(opening[entry_index])
    stop_price = entry_price * (1.0 - spec.hard_stop_bps / 10000.0)
    deadline = int(entry_index + spec.max_horizon_bars - 1)
    if deadline + 1 >= len(frame):
        return LegResult(
            leg_id=spec.leg_id,
            entry_index=entry_index,
            entry_time=str(frame.index[entry_index]),
            entry_price=entry_price,
            exit_index=None,
            exit_time=None,
            exit_price=None,
            exit_reason="INCOMPLETE_DATA",
            gross_return_bps=None,
            net_return_bps=None,
            realized_fraction=0.0,
            holding_bars=None,
            scheduled_horizon_bars=spec.max_horizon_bars,
            extension_count=0,
            partial_exits=(),
            actions=(),
            status="INCOMPLETE",
            incomplete_reason="insufficient_closed_bars_for_horizon_and_next_open",
        )

    remaining_fraction = 1.0
    realized_gross_weighted = 0.0
    partials: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    pending: LifecycleAction | None = None
    extensions = 0
    reductions_done = 0
    index = int(entry_index)
    running_high = float(high[entry_index])
    running_low = float(low[entry_index])
    last_high_index = int(entry_index)

    def close_result(exit_index: int, exit_price: float, reason: str) -> LegResult:
        nonlocal remaining_fraction, realized_gross_weighted
        gross = (float(exit_price) / entry_price - 1.0) * 10000.0
        realized_gross_weighted += remaining_fraction * gross
        realized_fraction = sum(float(item["fraction"]) for item in partials) + remaining_fraction
        net = realized_gross_weighted - spec.fees_bps - spec.slippage_bps
        return LegResult(
            leg_id=spec.leg_id,
            entry_index=entry_index,
            entry_time=str(frame.index[entry_index]),
            entry_price=entry_price,
            exit_index=int(exit_index),
            exit_time=str(frame.index[exit_index]),
            exit_price=float(exit_price),
            exit_reason=reason,
            gross_return_bps=float(realized_gross_weighted),
            net_return_bps=float(net),
            realized_fraction=float(realized_fraction),
            holding_bars=int(exit_index - entry_index),
            scheduled_horizon_bars=int(deadline - entry_index + 1),
            extension_count=extensions,
            partial_exits=tuple(partials),
            actions=tuple(actions),
            status="CLOSED",
        )

    # The common baseline path has neither an extension nor a de-risk action.
    # Resolve its protective stop vectorially instead of iterating 576 five
    # minute candles in Python for every leg.  This does not change execution
    # order: the first touched stop still wins and a gap still fills at open.
    if not spec.de_risk_rule.enabled and spec.extension_rule is None:
        terminal = min(deadline, forced_exit_index) if forced_exit_index is not None else deadline
        stop_hits = np.flatnonzero(low[entry_index : terminal + 1] <= stop_price + EPSILON)
        if len(stop_hits):
            hit_index = int(entry_index + int(stop_hits[0]))
            fill = float(opening[hit_index]) if opening[hit_index] <= stop_price + EPSILON else float(stop_price)
            reason = "HARD_STOP_GAP" if opening[hit_index] <= stop_price + EPSILON else "HARD_STOP"
            return close_result(hit_index, fill, reason)
        if forced_exit_index is not None and forced_exit_index <= deadline:
            if forced_exit_price is None:
                raise LifecycleDataError("forced_exit_price is required with forced_exit_index")
            return close_result(int(forced_exit_index), float(forced_exit_price), forced_exit_reason)
        scheduled_open = float(opening[deadline + 1])
        if scheduled_open <= stop_price + EPSILON:
            return close_result(deadline + 1, scheduled_open, "HARD_STOP_GAP")
        return close_result(deadline + 1, scheduled_open, "MAX_TIME")

    # Parent extension checks happen only at a small number of horizon
    # checkpoints.  Vectorize the protective-stop scan between checkpoints;
    # iterating every 5m candle would make a 250-trade 48->72->96 study slow
    # without adding any decision points.
    if not spec.de_risk_rule.enabled and spec.extension_rule is not None and forced_exit_index is None:
        scan_start = int(entry_index)
        extension = spec.extension_rule
        while True:
            stop_hits = np.flatnonzero(low[scan_start : deadline + 1] <= stop_price + EPSILON)
            if len(stop_hits):
                hit_index = int(scan_start + int(stop_hits[0]))
                fill = float(opening[hit_index]) if opening[hit_index] <= stop_price + EPSILON else float(stop_price)
                reason = "HARD_STOP_GAP" if opening[hit_index] <= stop_price + EPSILON else "HARD_STOP"
                return close_result(hit_index, fill, reason)
            state = path_state(frame, entry_index=entry_index, index=deadline, lookback_bars=spec.decision_lookback_bars)
            if extensions < spec.max_extensions and continuation_ok(state, extension):
                extensions += 1
                scan_start = deadline + 1
                deadline += int(extension.extension_bars)
                if deadline + 1 >= len(frame):
                    return LegResult(
                        leg_id=spec.leg_id,
                        entry_index=entry_index,
                        entry_time=str(frame.index[entry_index]),
                        entry_price=entry_price,
                        exit_index=None,
                        exit_time=None,
                        exit_price=None,
                        exit_reason="INCOMPLETE_DATA",
                        gross_return_bps=None,
                        net_return_bps=None,
                        realized_fraction=0.0,
                        holding_bars=None,
                        scheduled_horizon_bars=int(deadline - entry_index + 1),
                        extension_count=extensions,
                        partial_exits=(),
                        actions=(),
                        status="INCOMPLETE",
                        incomplete_reason="extension_requires_unavailable_next_open",
                    )
                continue
            scheduled_open = float(opening[deadline + 1])
            if scheduled_open <= stop_price + EPSILON:
                return close_result(deadline + 1, scheduled_open, "HARD_STOP_GAP")
            return close_result(deadline + 1, scheduled_open, "MAX_TIME")

    while index < len(frame):
        # An action decided at the prior closed bar is executable at this open.
        # The exchange stop has priority if the market gapped through it.
        if opening[index] <= stop_price + EPSILON:
            return close_result(index, float(opening[index]), "HARD_STOP_GAP")
        # A parent closing is an external safety event for an add.  It is not
        # known when the add is entered; the replay reaches it only when the
        # parent path reaches the same timestamp.  The add's own protective
        # stop still gets priority if it was touched in this bar.
        if forced_exit_index is not None and index == forced_exit_index:
            if low[index] <= stop_price + EPSILON:
                return close_result(index, float(stop_price), "HARD_STOP")
            return close_result(index, float(forced_exit_price), forced_exit_reason)
        if pending is not None and pending.execution_index == index:
            action = pending
            action_record = {
                "decision_index": action.decision_index,
                "execution_index": action.execution_index,
                "action": action.action,
                "fraction": action.fraction,
                "reason": action.reason,
                "fill_price": float(opening[index]),
                "state": asdict(action.state),
            }
            actions.append(action_record)
            if action.action == "FULL_EXIT":
                return close_result(index, float(opening[index]), action.reason)
            if action.action == "PARTIAL_EXIT":
                fraction = min(max(float(action.fraction), 0.0), remaining_fraction)
                if fraction > EPSILON:
                    gross = (float(opening[index]) / entry_price - 1.0) * 10000.0
                    realized_gross_weighted += fraction * gross
                    remaining_fraction -= fraction
                    partials.append({**action_record, "fraction": fraction, "gross_return_bps": gross})
                    reductions_done += 1
                pending = None

        # Protective stop is active for the entire candle after any open fill.
        if low[index] <= stop_price + EPSILON:
            return close_result(index, float(stop_price), "HARD_STOP")

        if spec.de_risk_rule.enabled:
            if high[index] >= running_high - EPSILON:
                if high[index] > running_high + EPSILON:
                    running_high = float(high[index])
                last_high_index = int(index)
            running_low = min(running_low, float(low[index]))

        if index == deadline:
            # At this point the deadline bar has just closed.  It can either
            # extend based on closed information or schedule a next-open exit.
            state = path_state(frame, entry_index=entry_index, index=index, lookback_bars=spec.decision_lookback_bars)
            extension = spec.extension_rule
            if extension is not None and extensions < spec.max_extensions and continuation_ok(state, extension):
                extensions += 1
                deadline += int(extension.extension_bars)
                if deadline + 1 >= len(frame):
                    return LegResult(
                        leg_id=spec.leg_id,
                        entry_index=entry_index,
                        entry_time=str(frame.index[entry_index]),
                        entry_price=entry_price,
                        exit_index=None,
                        exit_time=None,
                        exit_price=None,
                        exit_reason="INCOMPLETE_DATA",
                        gross_return_bps=None,
                        net_return_bps=None,
                        realized_fraction=0.0,
                        holding_bars=None,
                        scheduled_horizon_bars=int(deadline - entry_index + 1),
                        extension_count=extensions,
                        partial_exits=tuple(partials),
                        actions=tuple(actions),
                        status="INCOMPLETE",
                        incomplete_reason="extension_requires_unavailable_next_open",
                    )
            else:
                pending = LifecycleAction(index, index + 1, "FULL_EXIT", remaining_fraction, "MAX_TIME", state)

        # A management rule can only schedule an action after this bar closes.
        if pending is None and spec.de_risk_rule.enabled and index >= entry_index + 1:
            age = int(index - entry_index)
            mfe_bps = (running_high / entry_price - 1.0) * 10000.0
            current_bps = (float(close[index]) / entry_price - 1.0) * 10000.0
            giveback = (mfe_bps - current_bps) / max(abs(mfe_bps), EPSILON) if mfe_bps > 0.0 else 0.0
            reference_index = index - spec.decision_lookback_bars
            reference_price = float(close[reference_index]) if reference_index >= entry_index else entry_price
            recent_momentum = (float(close[index]) / reference_price - 1.0) * 10000.0
            rule = spec.de_risk_rule
            state_candidate = bool(
                rule.enabled
                and (not reductions_done or rule.allow_second_reduction)
                and mfe_bps >= rule.activation_mfe_bps
                and age - (last_high_index - entry_index) >= rule.stale_bars
                and giveback >= rule.giveback_fraction
                and recent_momentum <= rule.max_recent_momentum_bps
            )
            if state_candidate:
                # Build the complete audit state only for an actual candidate;
                # checking it on every five minute candle makes a 700k-bar
                # research replay needlessly slow without changing decisions.
                state = path_state(
                    frame,
                    entry_index=entry_index,
                    index=index,
                    lookback_bars=spec.decision_lookback_bars,
                )
            else:
                state = None
            if state is not None and de_risk_required(state, rule, reductions_done=reductions_done):
                pending = LifecycleAction(
                    index,
                    index + 1,
                    "PARTIAL_EXIT",
                    remaining_fraction * spec.de_risk_rule.reduce_fraction,
                    "ADD_FAILURE_DE_RISK",
                    state,
                )
        index += 1

    raise LifecycleDataError("unreachable replay state")
