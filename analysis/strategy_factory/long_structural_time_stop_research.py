# -*- coding: utf-8 -*-
"""Research a real structural stop plus a causal time-based invalidation.

The loss autopsy showed that a 10x catastrophic guard is only an account
firewall: it does not exit a position that drifts down 100--300 bps for hours.
This lab evaluates explicit initial stops derived from the closed signal
candle's structure, optionally combined with the pre-declared H18 -> H36
persistent thesis-failure exit.  Every stop is checked intrabar and every
time decision is made on a closed candle and filled at the next open.

Research-only.  No candidate, shadow, live or runtime configuration is
created or modified.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_delayed_exit_research import (  # noqa: E402
    BASELINE_HORIZON,
    ENTRY_LATENCY,
    _finite,
    _long_score_at,
    _short_score_at,
)
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402
from analysis.strategy_factory.risk_contract import (  # noqa: E402
    DEFAULT_COST_BUFFER_PCT,
    DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    DEFAULT_WALLET_UTILIZATION,
    apply_risk_sizing,
)


FEE_BPS = 10.0
SLIPPAGE_BPS = 10.0
STRESS_EXTRA_BPS = 30.0
LEVERAGE = 10.0
# Keep the catastrophic guard aligned with the 10x/5% active safety profile;
# the old 730 bps guard could exceed the risk contract's 6.5% stop ceiling.
GUARD_BPS = 650.0
RISK_BUDGET_PCT = DEFAULT_RESEARCH_RISK_BUDGET_PCT
TIME_MODE = "flow_neg"


@dataclass(frozen=True)
class StructuralTimePolicy:
    name: str
    structure_level: str
    buffer_atr: float
    arm_bars: int | None
    confirm_bars: int | None
    arm_threshold_bps: float
    confirm_threshold_bps: float
    persistence_bars: int
    time_mode: str
    guard_bps: float | None = GUARD_BPS
    confirmation_mode: str = "checkpoint"
    structure_trigger: str = "intrabar"
    structure_activation_bars: int = 0


def _policies() -> tuple[StructuralTimePolicy, ...]:
    policies: list[StructuralTimePolicy] = [
        StructuralTimePolicy("baseline_guard_only", "none", 0.0, None, None, 0.0, 0.0, 0, "none"),
        StructuralTimePolicy("time_only_arm18_confirm36_flow_deep100_3bar", "none", 0.0, 18, 36, 0.0, -100.0, 3, TIME_MODE),
        # Rolling confirmation is a separate, pre-declared state-machine
        # control: after H18 the adverse thesis must persist for 3 closed
        # candles, then the next open is used.  It is not a one-bar H36 peek.
        StructuralTimePolicy("time_only_arm18_rolling_flow_deep100_3bar", "none", 0.0, 18, None, 0.0, -100.0, 3, TIME_MODE, GUARD_BPS, "rolling"),
    ]
    # The initial stop levels are intentionally structural alternatives, not
    # a result-selected threshold.  The signal candle and prior closed range
    # are both causal; a small ATR buffer avoids stopping on a one-tick wick.
    levels = ("signal_low", "local3_low", "prev_low", "low20_prev", "low48_prev", "low50_prev", "low96_prev")
    buffers = (0.0, 0.25, 0.50)
    for level in levels:
        for buffer in buffers:
            tag = str(buffer).replace(".", "p")
            policies.append(StructuralTimePolicy(f"struct_{level}_buf{tag}", level, buffer, None, None, 0.0, 0.0, 0, "none"))
            policies.append(StructuralTimePolicy(f"struct_{level}_buf{tag}_then_time", level, buffer, 18, 36, 0.0, -100.0, 3, TIME_MODE))
            policies.append(StructuralTimePolicy(f"struct_{level}_buf{tag}_then_time_rolling", level, buffer, 18, None, 0.0, -100.0, 3, TIME_MODE, GUARD_BPS, "rolling"))
            policies.append(StructuralTimePolicy(f"struct_{level}_buf{tag}_close1_then_time", level, buffer, 18, 36, 0.0, -100.0, 3, TIME_MODE, GUARD_BPS, "checkpoint", "close1"))
            policies.append(StructuralTimePolicy(f"struct_{level}_buf{tag}_close2_then_time", level, buffer, 18, 36, 0.0, -100.0, 3, TIME_MODE, GUARD_BPS, "checkpoint", "close2"))
            for activation in (6, 12, 18):
                policies.append(StructuralTimePolicy(f"struct_{level}_buf{tag}_close1_act{activation}_then_time", level, buffer, 18, 36, 0.0, -100.0, 3, TIME_MODE, GUARD_BPS, "checkpoint", "close1", activation))
    # A later confirmation is included as a causal control for the case where
    # a real structural break only becomes clear after the first checkpoint.
    policies.extend(
        (
            StructuralTimePolicy("struct_signal_low_buf0_then_transition", "signal_low", 0.0, 18, 36, 0.0, -100.0, 3, "transition"),
            StructuralTimePolicy("struct_local3_low_buf0_then_transition", "local3_low", 0.0, 18, 36, 0.0, -100.0, 3, "transition"),
        )
    )
    return tuple(policies)


def _profile():
    from analysis.pipeline_contracts import ExecutionProfile

    return ExecutionProfile(
        profile_id="long_structural_time_stop_canonical_10x_v1",
        timeframe="1h",
        horizon_bars=BASELINE_HORIZON,
        fee_bps_per_side=FEE_BPS / 2.0,
        slippage_bps_per_side=SLIPPAGE_BPS / 2.0,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("symbol", "")), str(row.get("signal_time", "")), str(row.get("entry_time", "")))


def _canonical_rows(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], horizon: int) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows.extend(replay_events(frame, eligible[symbol], side="LONG", profile=_profile(), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), latency_bars=ENTRY_LATENCY, timeframe="1h"))
    return {_key(row): row for row in rows}


def _structure_stop(frame: pd.DataFrame, signal_index: int, entry: float, level: str, buffer_atr: float, guard_bps: float | None) -> tuple[float | None, float | None, bool]:
    if level == "none":
        guard = entry * (1.0 - float(guard_bps) / 10000.0) if guard_bps is not None else None
        return guard, None, False
    signal = frame.iloc[signal_index]
    signal_low = _finite(signal.get("low"))
    if level == "signal_low":
        base = signal_low
    elif level == "local3_low":
        lows = pd.to_numeric(frame["low"], errors="coerce").iloc[max(0, signal_index - 2): signal_index + 1]
        base = float(lows.min()) if len(lows) and pd.notna(lows.min()) else None
    elif level in {"prev_low", "low20_prev", "low48_prev", "low50_prev", "low96_prev"}:
        base = _finite(signal.get(level))
    else:
        raise ValueError(f"unknown structure level: {level}")
    atr = _finite(signal.get("atr_14")) or _finite(signal.get("atr14"))
    if base is None or atr is None or atr <= 0:
        return None, None, False
    structural = float(base) - float(buffer_atr) * float(atr)
    guard = entry * (1.0 - float(guard_bps) / 10000.0) if guard_bps is not None else None
    # The guard is an absolute maximum adverse distance.  If the chosen
    # structure is wider, clamp the executable stop to the safety ceiling and
    # expose that fact rather than silently accepting a 10x-wide stop.
    clamped = False
    effective = structural
    if guard is not None and effective < guard:
        effective = guard
        clamped = True
    if effective >= entry or not math.isfinite(effective):
        return None, structural, clamped
    return effective, structural, clamped


def _time_predicate(frame: pd.DataFrame, index: int, mode: str, threshold_bps: float, entry: float) -> bool:
    row = frame.iloc[index]
    close = _finite(row.get("close"))
    ema = _finite(row.get("ema24"))
    flow = _finite(row.get("flow_delta"))
    if close is None or ema is None or flow is None:
        return False
    current_return = (close - entry) / entry * 10000.0
    if current_return > threshold_bps or flow >= 0.0:
        return False
    if mode == "flow_neg":
        return True
    if mode == "ema_flow_neg":
        return close <= ema
    if mode == "transition":
        return close <= ema and _long_score_at(frame, index) <= 2 and _short_score_at(frame, index) >= 5
    raise ValueError(f"unknown time mode: {mode}")


def _replay_one(frame: pd.DataFrame, signal_indices: list[int], policy: StructuralTimePolicy, stress_bps: float = 0.0) -> list[dict[str, Any]]:
    index = frame.index
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    out: list[dict[str, Any]] = []
    previous_exit = -1
    for raw_signal in sorted(int(value) for value in signal_indices):
        signal_index = raw_signal
        entry_index = signal_index + 1 + ENTRY_LATENCY
        deadline = entry_index + BASELINE_HORIZON - 1
        if entry_index >= len(frame) or deadline >= len(frame) or entry_index <= previous_exit:
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        stop_price, raw_structural_stop, clamped = _structure_stop(frame, signal_index, entry, policy.structure_level, policy.buffer_atr, policy.guard_bps)
        if stop_price is None:
            continue
        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        armed = False
        arm_index: int | None = None
        confirm_index: int | None = None
        for current in range(entry_index, deadline + 1):
            current_low = float(lows[current])
            current_open = float(opens[current])
            bars = current - entry_index + 1
            structure_active = bars >= max(0, int(policy.structure_activation_bars))
            if clamped or (structure_active and policy.structure_trigger == "intrabar"):
                structure_hit = current_low <= stop_price
            elif structure_active and policy.structure_trigger == "close1":
                structure_hit = float(closes[current]) <= stop_price
            elif structure_active and policy.structure_trigger == "close2":
                structure_hit = current > entry_index and float(closes[current]) <= stop_price and float(closes[current - 1]) <= stop_price
            else:
                structure_hit = False
            if structure_hit:
                exit_index = current
                if clamped or policy.structure_trigger == "intrabar":
                    exit_price = current_open if current_open <= stop_price else stop_price
                    exit_reason = "CATASTROPHIC_GUARD" if clamped else "STRUCTURAL_STOP"
                else:
                    # A close-confirmed break is decided at the close and is
                    # filled at the following open (never at a future bar's
                    # low, which would introduce look-ahead bias).
                    exit_index = min(current + 1, deadline)
                    exit_price = float(opens[exit_index]) if exit_index > current else float(closes[current])
                    exit_reason = "STRUCTURAL_CLOSE_STOP"
                break
            current_return = (float(closes[current]) - entry) / entry * 10000.0
            # The arm is allowed from the declared checkpoint onward.  A
            # transient failure at exactly H18 must not make the state machine
            # blind forever, but every predicate remains causal (closed bar).
            if policy.arm_bars is not None and bars >= policy.arm_bars and not armed:
                if _time_predicate(frame, current, policy.time_mode, policy.arm_threshold_bps, entry):
                    armed = True
                    arm_index = current
            if armed:
                if policy.confirmation_mode == "rolling":
                    enough_bars = arm_index is not None and current - arm_index + 1 >= max(1, policy.persistence_bars)
                    start = max(entry_index, current - max(1, policy.persistence_bars) + 1)
                    persistence = enough_bars and all(_time_predicate(frame, j, policy.time_mode, policy.confirm_threshold_bps, entry) for j in range(start, current + 1))
                elif policy.confirm_bars is not None and bars == policy.confirm_bars:
                    start = max(entry_index, current - max(1, policy.persistence_bars) + 1)
                    persistence = all(_time_predicate(frame, j, policy.time_mode, policy.confirm_threshold_bps, entry) for j in range(start, current + 1))
                else:
                    persistence = False
                if persistence:
                    confirm_index = current
                    exit_index = min(current + 1, deadline)
                    exit_price = float(opens[exit_index]) if exit_index > current else float(closes[current])
                    exit_reason = "TIME_THESIS_CONFIRM"
                    break
        previous_exit = max(previous_exit, exit_index)
        gross = (exit_price - entry) / entry * 10000.0
        net = gross - FEE_BPS - SLIPPAGE_BPS - stress_bps
        out.append(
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
                "structure_level": policy.structure_level,
                "buffer_atr": float(policy.buffer_atr),
                "raw_structural_stop_price": raw_structural_stop,
                "initial_stop_price": float(stop_price),
                "stop_clamped_to_guard": bool(clamped),
                "time_armed": bool(armed),
                "arm_index": arm_index,
                "confirm_index": confirm_index,
                "scenario": "stress" if stress_bps else "base",
                "policy": policy.name,
            }
        )
    return out


def _path_label(h24: float, h48: float) -> str:
    if h24 > 0 and h48 > 0:
        return "fast_win"
    if h24 <= 0 and h48 > 0:
        return "late_win"
    if h24 > 0 and h48 <= 0:
        return "giveback"
    return "failure"


def _paired(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], h24: dict[tuple[str, str, str], dict[str, Any]], h48: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, Any]:
    base = {_key(row): row for row in baseline}
    cand = {_key(row): row for row in candidate}
    by_path: dict[str, Any] = {}
    for path in ("fast_win", "late_win", "giveback", "failure"):
        keys = [key for key in base if key in cand and key in h24 and key in h48 and _path_label(float(h24[key].get("net_return_bps", 0)), float(h48[key].get("net_return_bps", 0))) == path]
        base_sum = sum(float(base[key].get("net_return_bps", 0)) for key in keys)
        cand_sum = sum(float(cand[key].get("net_return_bps", 0)) for key in keys)
        exits = {reason: sum(cand[key].get("exit_reason") == reason for key in keys) for reason in ("STRUCTURAL_STOP", "STRUCTURAL_CLOSE_STOP", "CATASTROPHIC_GUARD", "TIME_THESIS_CONFIRM")}
        by_path[path] = {"count": len(keys), "baseline_net_bps": float(base_sum), "candidate_net_bps": float(cand_sum), "delta_bps": float(cand_sum - base_sum), "exit_reasons": exits}
    return {"by_path": by_path, "all_trade_delta_bps": float(sum(float(row.get("net_return_bps", 0)) for row in candidate) - sum(float(row.get("net_return_bps", 0)) for row in baseline))}


def _controls(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], policy: StructuralTimePolicy, base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run timing, walk-forward and bootstrap controls for a selected policy.

    These controls are deliberately outside the policy grid.  They describe
    whether a structural/time stop is stable, rather than selecting a stop
    from a favourable result.
    """

    base = summarize_rows(base_rows)
    base_net = float(base.get("net_return_bps") or 0.0)
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            shifted_indices = [i + shift for i in eligible[symbol] if 0 <= i + shift < len(frame)]
            rows.extend(_replay_one(frame, shifted_indices, policy))
        shifted[str(shift)] = summarize_rows(rows)

    ordered = sorted(base_rows, key=lambda row: str(row.get("signal_time", "")))
    chunks = np.array_split(np.arange(len(ordered)), 6) if ordered else []
    wf_values = [float(sum(float(ordered[int(i)].get("net_return_bps", 0.0)) for i in chunk)) for chunk in chunks if len(chunk)]
    returns = np.asarray([float(row.get("net_return_bps", 0.0)) for row in ordered], dtype=float)
    if len(returns) >= 2:
        rng = np.random.default_rng(20260827)
        paths = rng.choice(returns, size=(500, len(returns)), replace=True).sum(axis=1)
        mc = {
            "status": "PASS" if float(np.percentile(paths, 5)) > 0 else "FAIL",
            "p05_final_bps": float(np.percentile(paths, 5)),
            "p50_final_bps": float(np.percentile(paths, 50)),
            "runs": 500,
            "seed": 20260827,
        }
    else:
        mc = {"status": "INSUFFICIENT", "p05_final_bps": None, "p50_final_bps": None, "runs": 500, "seed": 20260827}
    better_shifts = [int(key) for key, value in shifted.items() if float(value.get("net_return_bps") or -1e18) > base_net]
    return {
        "base_net_return_bps": base_net,
        "better_shifted_bars": better_shifts,
        "shifted_controls": shifted,
        "walk_forward": {
            "status": "PASS" if len(wf_values) >= 6 and sum(value > 0 for value in wf_values) >= 5 else "FAIL",
            "positive_windows": int(sum(value > 0 for value in wf_values)),
            "windows": len(wf_values),
            "window_net_return_bps": wf_values,
        },
        "monte_carlo": mc,
        "timing_gate": {"status": "PASS" if not better_shifts else "FAIL", "better_shifted_bars": better_shifts},
    }


def run(*, scope_days: int = 730, top_n: int = 8, focus: bool = False, only: set[str] | None = None, raw_export_dir: Path | None = None, risk_budget_pct: float = RISK_BUDGET_PCT) -> dict[str, Any]:
    risk_budget = float(risk_budget_pct)
    if not math.isfinite(risk_budget) or not 0.0 < risk_budget <= 0.05:
        raise ValueError("risk_budget_pct must be in (0, 0.05]")
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    h24 = _canonical_rows(frames, eligible, 24)
    h48 = _canonical_rows(frames, eligible, 48)
    policies = _policies()
    if focus:
        wanted = {
            "baseline_guard_only",
            "time_only_arm18_confirm36_flow_deep100_3bar",
            "time_only_arm18_rolling_flow_deep100_3bar",
            "struct_low20_prev_buf0p25_then_time",
            "struct_low20_prev_buf0p5_then_time",
            "struct_low20_prev_buf0p25_then_time_rolling",
            "struct_low20_prev_buf0p5_then_time_rolling",
            "struct_low20_prev_buf0p25_close1_then_time",
            "struct_low20_prev_buf0p5_close1_then_time",
            "struct_low20_prev_buf0p25_close2_then_time",
            "struct_low20_prev_buf0p5_close2_then_time",
            "struct_low20_prev_buf0p25_close1_act6_then_time",
            "struct_low20_prev_buf0p25_close1_act12_then_time",
            "struct_low20_prev_buf0p25_close1_act18_then_time",
            "struct_low20_prev_buf0p5_close1_act6_then_time",
            "struct_low20_prev_buf0p5_close1_act12_then_time",
            "struct_low20_prev_buf0p5_close1_act18_then_time",
            "struct_low48_prev_buf0p25_then_time",
            "struct_low48_prev_buf0p5_then_time",
            "struct_low48_prev_buf0p25_then_time_rolling",
            "struct_low48_prev_buf0p5_then_time_rolling",
            "struct_low50_prev_buf0p25_then_time",
            "struct_low50_prev_buf0p5_then_time",
            "struct_low50_prev_buf0p25_then_time_rolling",
            "struct_low50_prev_buf0p5_then_time_rolling",
        }
        policies = tuple(policy for policy in policies if policy.name in wanted)
    if only:
        policies = tuple(policy for policy in policies if policy.name in only)
    if not policies:
        raise ValueError("no structural/time policy matched the requested filter")
    raw_export_root = Path(raw_export_dir) if raw_export_dir is not None else None
    if raw_export_root is not None:
        raw_export_root.mkdir(parents=True, exist_ok=True)
    baseline_policy = next(policy for policy in _policies() if policy.name == "baseline_guard_only")
    baseline: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows = _replay_one(frame, eligible[symbol], baseline_policy)
        baseline.extend(rows)
    baseline.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    results: list[dict[str, Any]] = []
    for policy in policies:
        rows: list[dict[str, Any]] = []
        stress: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows.extend(_replay_one(frame, eligible[symbol], policy))
            stress.extend(_replay_one(frame, eligible[symbol], policy, stress_bps=STRESS_EXTRA_BPS))
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        stress.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        raw_trade_artifact: str | None = None
        raw_trade_csv_artifact: str | None = None
        risk_trade_artifact: str | None = None
        risk_trade_csv_artifact: str | None = None
        if raw_export_root is not None:
            # Persist the unscaled price-return ledger used by the risk view.
            # Base and stress scenarios remain separate rows so later 0.5%
            # sizing cannot be confused with the raw mechanism result.
            raw_frame = pd.DataFrame(rows + stress)
            raw_frame.insert(0, "raw_view", "price_return_unscaled")
            parquet_path = raw_export_root / f"{policy.name}__raw_trades.parquet"
            csv_path = raw_export_root / f"{policy.name}__raw_trades.csv"
            raw_frame.to_csv(csv_path, index=False)
            raw_trade_csv_artifact = str(csv_path)
            try:
                raw_frame.to_parquet(parquet_path, index=False)
                raw_trade_artifact = str(parquet_path)
            except (ImportError, ModuleNotFoundError, ValueError):
                # CSV above is the dependency-free fallback and is always
                # emitted even when parquet support is unavailable.
                raw_trade_artifact = raw_trade_csv_artifact
        end = pd.Timestamp(max(row["signal_time"] for row in rows)) if rows else None
        period = lambda values, days: [row for row in values if end is not None and end - pd.Timedelta(days=days) <= pd.Timestamp(row["signal_time"]) <= end]
        # Keep the price-return result for mechanism attribution, but also
        # publish the actual 10x wallet-risk view.  The latter is sized from
        # each trade's protective stop at the active 5% budget and is what the
        # shadow/runtime profile will consume.
        risk_rows, risk_metrics, risk_gates = apply_risk_sizing(
            rows,
            leverage=LEVERAGE,
            risk_budget_pct=risk_budget,
            wallet_utilization=DEFAULT_WALLET_UTILIZATION,
            cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
            max_stop_pct=0.065,
        )
        risk_recent_rows, risk_recent_metrics, _ = apply_risk_sizing(
            period(rows, 120),
            leverage=LEVERAGE,
            risk_budget_pct=risk_budget,
            wallet_utilization=DEFAULT_WALLET_UTILIZATION,
            cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
            max_stop_pct=0.065,
        )
        risk_holdout_rows, risk_holdout_metrics, _ = apply_risk_sizing(
            period(rows, max(1, int(round(scope_days * 0.30)))),
            leverage=LEVERAGE,
            risk_budget_pct=risk_budget,
            wallet_utilization=DEFAULT_WALLET_UTILIZATION,
            cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
            max_stop_pct=0.065,
        )
        risk_stress_rows, risk_stress_metrics, risk_stress_gates = apply_risk_sizing(
            stress,
            leverage=LEVERAGE,
            risk_budget_pct=risk_budget,
            wallet_utilization=DEFAULT_WALLET_UTILIZATION,
            cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
            max_stop_pct=0.065,
        )
        risk_label = f"risk_{risk_budget * 100.0:g}pct".replace(".", "p")
        if raw_export_root is not None:
            risk_frame = pd.DataFrame(risk_rows + risk_stress_rows)
            risk_frame.insert(0, "risk_view", risk_label)
            risk_parquet_path = raw_export_root / f"{policy.name}__{risk_label}_trades.parquet"
            risk_csv_path = raw_export_root / f"{policy.name}__{risk_label}_trades.csv"
            risk_frame.to_csv(risk_csv_path, index=False)
            risk_trade_csv_artifact = str(risk_csv_path)
            try:
                risk_frame.to_parquet(risk_parquet_path, index=False)
                risk_trade_artifact = str(risk_parquet_path)
            except (ImportError, ModuleNotFoundError, ValueError):
                risk_trade_artifact = risk_trade_csv_artifact
        risk_payload = {
            "risk_sized": risk_metrics,
            "risk_sized_recent_120d": risk_recent_metrics,
            "risk_sized_holdout": risk_holdout_metrics,
            "risk_sized_stress": risk_stress_metrics,
            "risk_sized_gates": risk_gates,
            "risk_sized_stress_gates": risk_stress_gates,
            "risk_loss_control": {
                "budget_pct": risk_budget,
                "breach_count": int(risk_metrics.get("risk_budget_breach_count", 0)),
                "compound": risk_metrics.get("compound"),
                "drawdown_halt": risk_metrics.get("drawdown_halt"),
                "worst_trade_bps": risk_metrics.get("full", {}).get("worst_trade_bps"),
                "max_compound_drawdown_pct": (risk_metrics.get("compound") or {}).get("max_compound_drawdown_pct"),
            },
        }
        # Keep the historical 5% field names for backwards compatibility;
        # non-5% runs use explicit generic/dynamic names instead of falsely
        # labelling a 0.5% result as risk_5pct.
        risk_payload.update(
            {
                risk_label: risk_metrics,
                f"{risk_label}_recent_120d": risk_recent_metrics,
                f"{risk_label}_holdout": risk_holdout_metrics,
                f"{risk_label}_stress": risk_stress_metrics,
                f"{risk_label}_gates": risk_gates,
                f"{risk_label}_stress_gates": risk_stress_gates,
                f"{risk_label}_loss_control": risk_payload["risk_loss_control"],
            }
        )
        results.append(
            {
                "policy": asdict(policy),
                "full": summarize_rows(rows),
                "recent_120d": summarize_rows(period(rows, 120)),
                "holdout": summarize_rows(period(rows, max(1, int(round(scope_days * 0.30))))),
                "stress": summarize_rows(stress),
                **risk_payload,
                "paired_effect_vs_baseline": _paired(baseline, rows, h24, h48),
                "exit_reason_counts": {reason: sum(row.get("exit_reason") == reason for row in rows) for reason in ("STRUCTURAL_STOP", "STRUCTURAL_CLOSE_STOP", "CATASTROPHIC_GUARD", "TIME_THESIS_CONFIRM", "MAX_TIME")},
                "guard_clamped_count": int(sum(bool(row.get("stop_clamped_to_guard")) for row in rows)),
                "stop_distance_pct_median": float(pd.Series([abs(float(row["entry_price"]) - float(row["initial_stop_price"])) / float(row["entry_price"]) for row in rows]).median()) if rows else None,
                "raw_trade_artifact": raw_trade_artifact,
                "raw_trade_csv_artifact": raw_trade_csv_artifact,
                "risk_trade_artifact": risk_trade_artifact,
                "risk_trade_csv_artifact": risk_trade_csv_artifact,
            }
        )
    results.sort(key=lambda item: (
        float(item["stress"].get("net_return_bps") or -1e18) > 0 and float(item["holdout"].get("net_return_bps") or -1e18) > 0,
        0.4 * float(item["recent_120d"].get("net_return_bps") or -1e18) + 0.3 * float(item["holdout"].get("net_return_bps") or -1e18) + 0.3 * float(item["stress"].get("net_return_bps") or -1e18),
        float(item["full"].get("pf") or -1e18),
    ), reverse=True)
    # Controls are expensive but are attached to only the declared top-N
    # diagnostics.  Every policy still receives the same full/recent/holdout/
    # stress accounting above.
    if int(top_n) > 0:
        for item in results[: int(top_n)]:
            policy = StructuralTimePolicy(**item["policy"])
            policy_rows: list[dict[str, Any]] = []
            for symbol, frame in frames.items():
                frame.attrs["symbol"] = symbol
                policy_rows.extend(_replay_one(frame, eligible[symbol], policy))
            item["controls"] = _controls(frames, eligible, policy, policy_rows)
    return {
        "schema_version": "long_structural_time_stop_research_v1",
        "report": "LONG_STRUCTURAL_TIME_STOP_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "regime": regime},
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "assumptions": {"baseline_horizon_bars": BASELINE_HORIZON, "entry_latency_bars": ENTRY_LATENCY, "leverage": LEVERAGE, "risk_budget_pct": risk_budget, "guard_bps": GUARD_BPS, "closed_bar_time_decision": True, "next_open_time_fill": True, "intrabar_stop_before_time_exit": True, "same_signal_keys": True},
        "policies": [asdict(policy) for policy in policies],
        "results": results,
        "interpretation": "A real stop must bound adverse price risk while the time state handles a slower thesis decay. The risk_5pct view applies 10x stop-based sizing and the account drawdown circuit breaker; it is intentionally separate from raw price-return bps. A policy is not promotion-ready unless structural stop distance, late-winner sacrifice, stress and timing controls survive separate validation.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--focus", action="store_true", help="run the compact structural/time policy set")
    parser.add_argument("--only", default="", help="comma-separated policy names for a narrow run")
    parser.add_argument("--raw-export-dir", default="", help="optional directory for unscaled base+stress trade ledgers")
    parser.add_argument("--risk-budget-pct", type=float, default=RISK_BUDGET_PCT, help="wallet risk fraction per trade (0.005 = 0.5%%; 0.05 = 5%%)")
    parser.add_argument("--save", default="analysis/reports/long_structural_time_stop_research_730d_20260827.json")
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    only = {item.strip() for item in str(args.only).split(",") if item.strip()}
    raw_export_dir = Path(args.raw_export_dir) if str(args.raw_export_dir).strip() else None
    if raw_export_dir is not None and not raw_export_dir.is_absolute():
        raw_export_dir = ROOT / raw_export_dir
    report = run(scope_days=max(60, int(args.scope_days)), top_n=max(0, int(args.top_n)), focus=bool(args.focus), only=only or None, raw_export_dir=raw_export_dir, risk_budget_pct=float(args.risk_budget_pct))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope_days": args.scope_days, "save": str(output), "policies": len(report["results"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
