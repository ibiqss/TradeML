# -*- coding: utf-8 -*-
"""Research conditional delayed exits for the selected LONG signal set.

The LONG mechanism is intentionally frozen.  This lab answers a narrow
question: does a move arriving late justify keeping a position past the
baseline 48 one-hour bars, and can an early weakness check protect the
give-back losses?  Decisions use only the closed candle available at the
checkpoint and fill at the next open.  No candidate, shadow bundle or live
configuration is written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402
from analysis.pipeline_contracts import ExecutionProfile  # noqa: E402


BASELINE_HORIZON = 48
ENTRY_LATENCY = 2
FEE_BPS = 10.0
SLIPPAGE_BPS = 10.0
STRESS_EXTRA_BPS = 30.0
LEVERAGE = 10.0


@dataclass(frozen=True)
class DelayedPolicy:
    name: str
    early_checkpoint: int | None
    early_rule: str
    early_threshold_bps: float
    extension_horizon: int
    extension_rule: str
    extension_threshold_bps: float
    extension_mfe_bps: float
    late_invalidation: str
    guard_bps: float | None = 730.0


def _policy_grid() -> tuple[DelayedPolicy, ...]:
    """Pre-declared, interpretable policies; no data-dependent optimization."""

    policies: list[DelayedPolicy] = [
        DelayedPolicy("baseline_fixed48", None, "none", 0.0, 48, "none", 0.0, 0.0, "none", None),
        # A fair comparator for every protective policy below.  The guard is
        # the conservative 10x survival boundary used by those policies; it
        # is not an exchange liquidation quote.
        DelayedPolicy("baseline_fixed48_guard730", None, "none", 0.0, 48, "none", 0.0, 0.0, "none", 730.0),
    ]
    for checkpoint in (24, 36):
        for rule in ("deep_negative", "thesis_fail", "thesis_or_deep_negative"):
            # Thresholds are gross close-to-entry bps at the checkpoint.  The
            # wider values are included to test whether only a genuinely
            # damaged position should be cut; they are not tuned to a single
            # trade or to the final result.
            for threshold in (0.0, -100.0, -200.0, -300.0, -400.0, -500.0, -600.0):
                policies.append(
                    DelayedPolicy(
                        f"early{checkpoint}_{rule}_{int(threshold)}",
                        checkpoint,
                        rule,
                        threshold,
                        BASELINE_HORIZON,
                        "none",
                        0.0,
                        0.0,
                        "none",
                        730.0,
                    )
                )
    # Extension is only permitted when the closed H48 candle still supports
    # the original acceptance thesis.  The different gates test whether
    # "late movement" is a real conditional effect rather than a blanket
    # longer hold.
    for horizon in (72, 96):
        for rule in ("thesis_intact", "positive_and_thesis", "mfe_and_thesis"):
            for threshold in (0.0, 50.0, 100.0):
                for mfe in (0.0, 100.0, 200.0):
                    policies.append(
                        DelayedPolicy(
                            f"extend{horizon}_{rule}_ret{int(threshold)}_mfe{int(mfe)}",
                            None,
                            "none",
                            0.0,
                            horizon,
                            rule,
                            threshold,
                            mfe,
                            "ema_or_flow",
                            730.0,
                        )
                    )
    # Combined policies are the most realistic production-shaped hypothesis:
    # cut an unmistakably broken thesis early, then extend only if H48 remains
    # structurally healthy.
    for checkpoint in (24, 36):
        for horizon in (72, 96):
            for rule in ("deep_negative", "thesis_or_deep_negative"):
                policies.append(
                    DelayedPolicy(
                        f"early{checkpoint}_{rule}_then_extend{horizon}",
                        checkpoint,
                        rule,
                        -100.0,
                        horizon,
                        "positive_and_thesis",
                        50.0,
                        100.0,
                        "ema_or_flow",
                        730.0,
                    )
                )
    return tuple(policies)


def _finite(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _thesis_ok(close: float, ema: float, flow: float) -> bool:
    c, e, f = _finite(close), _finite(ema), _finite(flow)
    return c is not None and e is not None and f is not None and c > e and f >= 0.0


def _invalidation(close: float, ema: float, flow: float, mode: str) -> bool:
    if mode == "none":
        return False
    c, e, f = _finite(close), _finite(ema), _finite(flow)
    if c is None or e is None or f is None:
        return True
    ema_fail = c <= e
    flow_fail = f < 0.0
    if mode == "ema":
        return ema_fail
    if mode == "flow":
        return flow_fail
    if mode == "ema_or_flow":
        return ema_fail or flow_fail
    if mode == "ema_and_flow":
        return ema_fail and flow_fail
    raise ValueError(f"unknown invalidation mode: {mode}")


def _guard_hit(entry: float, high: float, low: float, guard_bps: float | None) -> tuple[bool, float | None]:
    if guard_bps is None:
        return False, None
    stop = entry * (1.0 - float(guard_bps) / 10000.0)
    return low <= stop, stop


def _guard_fill(bar_open: float, stop: float) -> float:
    return bar_open if bar_open <= stop else stop


def _short_score_at(frame: pd.DataFrame, index: int) -> int:
    """Count the frozen SHORT setup components on a closed candle."""

    row = frame.iloc[index]
    def finite(name: str) -> float | None:
        return _finite(row.get(name))

    close, ema = finite("close"), finite("ema24")
    flags = (
        finite("range_position48") is not None and finite("range_position48") <= 0.40,
        finite("return24") is not None and finite("return24") <= 0.0,
        close is not None and ema is not None and close < ema,
        finite("flow_delta") is not None and finite("flow_delta") <= -0.05,
        finite("rvol20") is not None and finite("rvol20") >= 1.20,
        finite("compression_ratio96") is not None and finite("compression_ratio96") <= 1.0,
        finite("efficiency_96") is not None and finite("efficiency_96") >= 0.10,
        finite("shock_ratio") is not None and finite("shock_ratio") >= 1.0,
        finite("atr_rank_240") is not None and finite("atr_rank_240") <= 0.65,
        finite("peer_basket_return_24") is not None and finite("peer_basket_return_24") <= 0.0,
    )
    return int(sum(flags))


def _long_score_at(frame: pd.DataFrame, index: int) -> int:
    """Count the frozen LONG setup components on a closed candle."""

    row = frame.iloc[index]
    def finite(name: str) -> float | None:
        return _finite(row.get(name))

    close, ema = finite("close"), finite("ema24")
    prior_ema = _finite(frame.iloc[max(0, index - 12)].get("ema24"))
    slope = (ema / prior_ema - 1.0) if ema is not None and prior_ema not in (None, 0.0) else None
    flags = (
        finite("range_position48") is not None and finite("range_position48") >= 0.60,
        finite("return24") is not None and finite("return24") >= 0.0,
        close is not None and ema is not None and close > ema,
        finite("flow_delta") is not None and finite("flow_delta") >= 0.02,
        finite("rvol20") is not None and finite("rvol20") >= 1.0,
        finite("peer_basket_return_24") is not None and finite("peer_basket_return_24") >= 0.0,
        slope is not None and slope >= 0.005,
    )
    return int(sum(flags))


def _early_exit(policy: DelayedPolicy, *, close: float, ema: float, flow: float, current_return_bps: float, short_score: int | None = None, long_score: int | None = None, large_delta: float | None = None) -> bool:
    if policy.early_rule == "none":
        return False
    thesis_failed = not _thesis_ok(close, ema, flow)
    deep_negative = current_return_bps <= policy.early_threshold_bps
    if policy.early_rule == "deep_negative":
        return deep_negative
    if policy.early_rule == "thesis_fail":
        return thesis_failed
    if policy.early_rule == "thesis_or_deep_negative":
        return thesis_failed or deep_negative
    if policy.early_rule == "deep_negative_and_thesis":
        # A targeted diagnostic for trades that are both materially adverse
        # and no longer satisfy the entry thesis.  This deliberately avoids
        # cutting a checkpoint-negative trade solely because it is late: the
        # late-winner class can remain below breakeven before recovering by
        # H48.  The rule is research-only until paired/rolling validation.
        return deep_negative and thesis_failed
    if policy.early_rule == "deep_negative_and_ema":
        c, e = _finite(close), _finite(ema)
        return deep_negative and (c is not None and e is not None and c <= e)
    if policy.early_rule == "deep_negative_and_flow":
        f = _finite(flow)
        return deep_negative and (f is not None and f < 0.0)
    if policy.early_rule == "deep_negative_and_short":
        return deep_negative and short_score is not None and short_score >= 6
    if policy.early_rule == "deep_negative_and_transition":
        return deep_negative and short_score is not None and short_score >= 5 and long_score is not None and long_score <= 2
    if policy.early_rule == "deep_negative_and_ema_flow_large":
        c, e, f, large = _finite(close), _finite(ema), _finite(flow), _finite(large_delta)
        return deep_negative and c is not None and e is not None and c <= e and f is not None and f < 0.0 and large is not None and large < 0.0
    raise ValueError(f"unknown early rule: {policy.early_rule}")


def _should_extend(policy: DelayedPolicy, *, close: float, ema: float, flow: float, current_return_bps: float, peak_mfe_bps: float) -> bool:
    if policy.extension_rule == "none" or policy.extension_horizon <= BASELINE_HORIZON:
        return False
    thesis = _thesis_ok(close, ema, flow)
    if policy.extension_rule == "thesis_intact":
        return thesis
    if policy.extension_rule == "positive_and_thesis":
        return thesis and current_return_bps >= policy.extension_threshold_bps
    if policy.extension_rule == "mfe_and_thesis":
        return thesis and peak_mfe_bps >= policy.extension_mfe_bps
    raise ValueError(f"unknown extension rule: {policy.extension_rule}")


def _replay_one(
    frame: pd.DataFrame,
    signal_indices: list[int],
    *,
    policy: DelayedPolicy,
    stress_bps: float = 0.0,
) -> tuple[list[dict[str, Any]], int]:
    index = frame.index
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    ema = frame["ema24"].to_numpy(dtype=float)
    flow = frame["flow_delta"].to_numpy(dtype=float)
    large_delta = frame["large_delta_ratio_50k"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    overlap_blocked = 0
    previous_exit = -1
    # The signal set is already sorted and baseline non-overlapping.  An
    # extension can create a real position overlap; block that next signal
    # instead of allowing impossible simultaneous same-sleeve positions.
    for raw_signal in sorted(int(v) for v in signal_indices):
        signal_index = raw_signal
        entry_index = signal_index + 1 + ENTRY_LATENCY
        baseline_deadline = entry_index + BASELINE_HORIZON - 1
        max_deadline = entry_index + max(BASELINE_HORIZON, policy.extension_horizon) - 1
        if entry_index >= len(frame) or baseline_deadline >= len(frame):
            continue
        if entry_index <= previous_exit:
            overlap_blocked += 1
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        exit_index = baseline_deadline
        exit_price = float(closes[baseline_deadline])
        exit_reason = "MAX_TIME"
        peak_mfe = 0.0
        extended = False
        for current in range(entry_index, min(max_deadline, len(frame) - 1) + 1):
            high, low, close = float(highs[current]), float(lows[current]), float(closes[current])
            favorable = (high - entry) / entry * 10000.0
            peak_mfe = max(peak_mfe, favorable)
            hit, stop = _guard_hit(entry, high, low, policy.guard_bps)
            if hit:
                exit_index, exit_price, exit_reason = current, _guard_fill(float(opens[current]), float(stop)), "CATASTROPHIC_GUARD"
                break
            current_return = (close - entry) / entry * 10000.0
            if policy.early_checkpoint is not None and current - entry_index + 1 == policy.early_checkpoint:
                if _early_exit(
                    policy,
                    close=close,
                    ema=float(ema[current]),
                    flow=float(flow[current]),
                    current_return_bps=current_return,
                    short_score=_short_score_at(frame, current),
                    long_score=_long_score_at(frame, current),
                    large_delta=float(large_delta[current]),
                ):
                    exit_index = min(current + 1, baseline_deadline)
                    exit_price = float(opens[exit_index]) if exit_index > current else close
                    exit_reason = "EARLY_WEAKNESS"
                    break
            bars = current - entry_index + 1
            if bars == BASELINE_HORIZON:
                if _should_extend(policy, close=close, ema=float(ema[current]), flow=float(flow[current]), current_return_bps=current_return, peak_mfe_bps=peak_mfe):
                    extended = True
                    continue
                exit_index, exit_price = current, close
                break
            if extended and _invalidation(close, float(ema[current]), float(flow[current]), policy.late_invalidation):
                exit_index = min(current + 1, max_deadline)
                exit_price = float(opens[exit_index]) if exit_index > current else close
                exit_reason = "LATE_THESIS_INVALIDATION"
                break
            if extended and bars >= policy.extension_horizon:
                exit_index, exit_price = current, close
                break
        else:
            # Data can end after the baseline window.  The baseline exit is
            # known and is used as a conservative fallback for that trade.
            exit_index = baseline_deadline
            exit_price = float(closes[baseline_deadline])
            exit_reason = "DATA_END_BASELINE_FALLBACK"
        if exit_index > previous_exit:
            previous_exit = exit_index
        gross = (exit_price - entry) / entry * 10000.0
        net = gross - FEE_BPS - SLIPPAGE_BPS - stress_bps
        rows.append(
            {
                "symbol": str(frame.attrs.get("symbol", "UNKNOWN")),
                "side": "LONG",
                "signal_time": index[signal_index].isoformat(),
                "entry_time": index[entry_index].isoformat(),
                "exit_time": index[exit_index].isoformat(),
                "signal_index": signal_index,
                "entry_index": entry_index,
                "exit_index": exit_index,
                "bars_held": int(exit_index - entry_index + 1),
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_return_bps": float(gross),
                "net_return_bps": float(net),
                "leverage": LEVERAGE,
                "margin_return_bps": float(net * LEVERAGE),
                "margin_return_pct": float(net * LEVERAGE / 100.0),
                "fees_bps": FEE_BPS,
                "slippage_bps": SLIPPAGE_BPS,
                "stress_bps": float(stress_bps),
                "exit_reason": exit_reason,
                "peak_favorable_bps": float(peak_mfe),
                "extended_after_h48": bool(extended),
                "scenario": "stress" if stress_bps else "base",
                "policy": policy.name,
            }
        )
    return rows, overlap_blocked


def _period(rows: list[dict[str, Any]], end: pd.Timestamp | None, days: int) -> list[dict[str, Any]]:
    if end is None:
        return []
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _controls(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], policy: DelayedPolicy, base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    latency_controls: dict[str, Any] = {}
    for latency in (0, 1, 2, 4):
        # Entry-latency controls are reported with the same policy but are
        # deliberately evaluated only as diagnostics; the frozen LONG uses 2.
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            adjusted = [int(i) - ENTRY_LATENCY + latency for i in eligible[symbol]]
            old = frame.attrs.get("symbol")
            frame.attrs["symbol"] = symbol
            replay, _ = _replay_one(frame, adjusted, policy=policy)
            frame.attrs["symbol"] = old
            rows.extend(replay)
        latency_controls[str(latency)] = summarize_rows(rows)
    shifted_controls: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        rows = []
        for symbol, frame in frames.items():
            shifted = [i + shift for i in eligible[symbol] if 0 <= i + shift < len(frame)]
            frame.attrs["symbol"] = symbol
            replay, _ = _replay_one(frame, shifted, policy=policy)
            rows.extend(replay)
        shifted_controls[str(shift)] = summarize_rows(rows)
    ordered = sorted(base_rows, key=lambda row: row["signal_time"])
    chunks = np.array_split(np.arange(len(ordered)), 6) if ordered else []
    wf = [float(sum(float(ordered[int(i)]["net_return_bps"]) for i in chunk)) for chunk in chunks if len(chunk)]
    values = np.asarray([float(row["net_return_bps"]) for row in ordered], dtype=float)
    if len(values) >= 2:
        rng = np.random.default_rng(20260827)
        paths = rng.choice(values, size=(500, len(values)), replace=True).sum(axis=1)
        mc = {"status": "PASS" if float(np.percentile(paths, 5)) > 0 else "FAIL", "p05_final_bps": float(np.percentile(paths, 5)), "p50_final_bps": float(np.percentile(paths, 50)), "runs": 500, "seed": 20260827}
    else:
        mc = {"status": "INSUFFICIENT", "p05_final_bps": None, "runs": 500, "seed": 20260827}
    base_net = float(summarize_rows(ordered).get("net_return_bps") or 0.0)
    return {
        "latency_controls": latency_controls,
        "shifted_controls": shifted_controls,
        "better_shifted_bars": [int(k) for k, v in shifted_controls.items() if float(v.get("net_return_bps") or -1e18) > base_net],
        "walk_forward": {"status": "PASS" if sum(v > 0 for v in wf) >= 5 else "FAIL", "positive_windows": int(sum(v > 0 for v in wf)), "windows": len(wf), "window_net_return_bps": wf},
        "monte_carlo": mc,
    }


def _baseline_parity(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]]) -> dict[str, Any]:
    """Compare this lab's fixed-48 replay with the canonical execution engine."""

    profile = ExecutionProfile(
        profile_id="long_delayed_exit_parity_10x_v1",
        timeframe="1h",
        horizon_bars=BASELINE_HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )
    custom: list[dict[str, Any]] = []
    canonical: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows, _ = _replay_one(frame, eligible[symbol], policy=DelayedPolicy("baseline_fixed48", None, "none", 0.0, 48, "none", 0.0, 0.0, "none", None))
        custom.extend(rows)
        canonical.extend(
            replay_events(
                frame,
                eligible[symbol],
                side="LONG",
                profile=profile,
                exit_spec=ExitSpec("fixed_48", BASELINE_HORIZON),
                latency_bars=ENTRY_LATENCY,
                timeframe="1h",
            )
        )
    custom.sort(key=lambda row: (row["symbol"], row["signal_time"], row["entry_time"]))
    canonical.sort(key=lambda row: (row["symbol"], row["signal_time"], row["entry_time"]))
    mismatch = 0
    max_abs_net = 0.0
    for left, right in zip(custom, canonical):
        if left["symbol"] != right["symbol"] or left["signal_time"] != right["signal_time"] or left["entry_time"] != right["entry_time"]:
            mismatch += 1
            continue
        difference = abs(float(left["net_return_bps"]) - float(right["net_return_bps"]))
        max_abs_net = max(max_abs_net, difference)
        mismatch += int(difference > 1e-8 or left["exit_index"] != right["exit_index"])
    return {
        "status": "PASS" if len(custom) == len(canonical) and mismatch == 0 else "FAIL",
        "custom_trade_count": len(custom),
        "canonical_trade_count": len(canonical),
        "mismatch_count": int(mismatch),
        "max_abs_net_return_bps": float(max_abs_net),
        "custom_summary": summarize_rows(custom),
        "canonical_summary": summarize_rows(canonical),
    }


def _timing_diagnostics(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]]) -> dict[str, Any]:
    """Quantify late winners versus profitable-at-checkpoint give-backs."""

    profile = ExecutionProfile(
        profile_id="long_delayed_exit_timing_10x_v1",
        timeframe="1h",
        horizon_bars=BASELINE_HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )
    key = lambda row: (str(row["symbol"]), str(row["signal_time"]), str(row["entry_time"]))
    by_horizon: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {}
    by_symbol: dict[str, dict[int, dict[tuple[str, str, str], dict[str, Any]]]] = {s: {} for s in frames}
    for horizon in (24, 36, 48):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=profile,
                    exit_spec=ExitSpec(f"timing_{horizon}", horizon),
                    latency_bars=ENTRY_LATENCY,
                    timeframe="1h",
                )
            )
        by_horizon[horizon] = {key(row): row for row in rows}
    baseline = by_horizon[48]
    checkpoint_summary: dict[str, Any] = {}
    for horizon in (24, 36):
        late_winners = [k for k, row in baseline.items() if row["net_return_bps"] > 0 and by_horizon[horizon].get(k, {}).get("net_return_bps", 0.0) <= 0.0]
        givebacks = [k for k, row in baseline.items() if row["net_return_bps"] <= 0 and by_horizon[horizon].get(k, {}).get("net_return_bps", 0.0) > 0.0]
        checkpoint_summary[str(horizon)] = {
            "checkpoint_net_return_bps": float(sum(float(row["net_return_bps"]) for row in by_horizon[horizon].values())),
            "late_winner_count_checkpoint_nonpositive_to_h48_positive": len(late_winners),
            "giveback_count_checkpoint_positive_to_h48_nonpositive": len(givebacks),
            "late_winner_rate_of_h48_winners_pct": float(len(late_winners) / sum(row["net_return_bps"] > 0 for row in baseline.values()) * 100.0),
            "giveback_rate_of_h48_losses_pct": float(len(givebacks) / sum(row["net_return_bps"] <= 0 for row in baseline.values()) * 100.0),
        }
    winners = [row for row in baseline.values() if row["net_return_bps"] > 0]
    losses = [row for row in baseline.values() if row["net_return_bps"] <= 0]
    bins = (("1-12", 1, 12), ("13-24", 13, 24), ("25-36", 25, 36), ("37-48", 37, 48))
    def bin_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {name: sum(lo <= int(row.get("time_to_mfe_bars") or 0) <= hi for row in rows) for name, lo, hi in bins}
    per_symbol: dict[str, Any] = {}
    for symbol in frames:
        sb = {k: row for k, row in baseline.items() if k[0] == symbol}
        per_symbol[symbol] = {
            "trade_count": len(sb),
            "net_return_bps": float(sum(float(row["net_return_bps"]) for row in sb.values())),
            "positive_trades": int(sum(float(row["net_return_bps"]) > 0 for row in sb.values())),
            "negative_trades": int(sum(float(row["net_return_bps"]) <= 0 for row in sb.values())),
            "mfe_time_bins_winners": bin_counts([row for row in sb.values() if row["net_return_bps"] > 0]),
            "mfe_time_bins_losses": bin_counts([row for row in sb.values() if row["net_return_bps"] <= 0]),
        }
    return {
        "baseline_horizon_bars": BASELINE_HORIZON,
        "checkpoint_summary": checkpoint_summary,
        "mfe_time_bins_winners": bin_counts(winners),
        "mfe_time_bins_losses": bin_counts(losses),
        "winner_mfe_after_24_bars_count": int(sum(int(row.get("time_to_mfe_bars") or 0) > 24 for row in winners)),
        "loss_mfe_after_24_bars_count": int(sum(int(row.get("time_to_mfe_bars") or 0) > 24 for row in losses)),
        "per_symbol": per_symbol,
        "interpretation": "Late movement exists mainly inside the original 48-bar window. A checkpoint-negative trade that becomes positive by H48 is a late winner; a checkpoint-positive trade that becomes negative by H48 is a give-back. Neither observation alone justifies holding beyond H48.",
    }


def run(*, scope_days: int = 730, top_n: int = 12) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    parity = _baseline_parity(frames, eligible)
    timing = _timing_diagnostics(frames, eligible)
    results: list[dict[str, Any]] = []
    for policy in _policy_grid():
        base: list[dict[str, Any]] = []
        stress: list[dict[str, Any]] = []
        overlap = 0
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows, blocked = _replay_one(frame, eligible[symbol], policy=policy)
            srows, _ = _replay_one(frame, eligible[symbol], policy=policy, stress_bps=STRESS_EXTRA_BPS)
            base.extend(rows)
            stress.extend(srows)
            overlap += blocked
        base.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        stress.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        end = pd.Timestamp(max(row["signal_time"] for row in base)) if base else None
        result = {
            "policy": asdict(policy),
            "full": summarize_rows(base),
            "recent_120d": summarize_rows(_period(base, end, 120)),
            "holdout": summarize_rows(_period(base, end, max(1, int(round(scope_days * 0.30))))),
            "stress": summarize_rows(stress),
            "overlap_blocked_signals": int(overlap),
            "data_end_fallback_count": sum(row["exit_reason"] == "DATA_END_BASELINE_FALLBACK" for row in base),
            "trades": base,
        }
        results.append(result)
    results.sort(key=lambda r: (
        float(r["stress"].get("net_return_bps") or -1e18) > 0 and float(r["holdout"].get("net_return_bps") or -1e18) > 0,
        0.4 * float(r["recent_120d"].get("net_return_bps") or -1e18) + 0.3 * float(r["holdout"].get("net_return_bps") or -1e18) + 0.3 * float(r["stress"].get("net_return_bps") or -1e18),
        -float(r["full"].get("max_dd_bps") or 1e18),
        float(r["full"].get("pf") or -1e18),
    ), reverse=True)
    for result in results[: max(1, int(top_n))]:
        result["controls"] = _controls(frames, eligible, DelayedPolicy(**result["policy"]), result["trades"])
    for result in results:
        result.pop("trades", None)
    return {
        "schema_version": "long_delayed_exit_research_v1",
        "report": "LONG_CONDITIONAL_DELAYED_EXIT_RESEARCH",
        "scope_days": int(scope_days),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": regime,
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "assumptions": {
            "baseline_horizon_bars": BASELINE_HORIZON,
            "entry_latency_bars": ENTRY_LATENCY,
            "fee_bps_round_trip": FEE_BPS,
            "slippage_bps_round_trip": SLIPPAGE_BPS,
            "stress_extra_bps": STRESS_EXTRA_BPS,
            "leverage": LEVERAGE,
            "checkpoint_decisions_use_closed_candle": True,
            "checkpoint_exit_fills_next_open": True,
            "extension_overlap_is_blocked": True,
            "data_end_uses_baseline_fallback": True,
        },
        "policies_tested": len(results),
        "baseline_parity": parity,
        "timing_diagnostics": timing,
        "results": results[: max(1, int(top_n))],
        "interpretation": "Conditional delayed exits are diagnostics. A late MFE inside the original 48-bar window does not justify blanket extension; any shadow candidate still requires independent parity and the project validation contract.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--save", default="analysis/reports/long_delayed_exit_research_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_n=max(1, int(args.top_n)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | policies={report['policies_tested']}")
    for row in report["results"][:8]:
        p = row["policy"]
        print(f"{p['name']} | n={row['full']['trade_count']} net={row['full']['net_return_bps']:.1f} pf={row['full']['pf'] or 0:.3f} recent={row['recent_120d']['net_return_bps']:.1f} holdout={row['holdout']['net_return_bps']:.1f} stress={row['stress']['net_return_bps']:.1f} overlap={row['overlap_blocked_signals']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
