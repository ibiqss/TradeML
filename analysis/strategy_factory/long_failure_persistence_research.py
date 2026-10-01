# -*- coding: utf-8 -*-
"""Research stateful protection for the frozen LONG signal set.

The preceding loss studies found that the entry thesis is often valid on the
signal candle, then decays several candles later.  A one-shot H18/H24 stop
either fires on recoverable late winners or misses the eventual failure.  This
lab therefore tests a small, pre-declared *arm -> confirmation -> next-open*
state machine on the exact same signal keys.

This is diagnostic research only.  It never writes a strategy candidate,
shadow bundle, live configuration, or runtime state.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.long_delayed_exit_research import (  # noqa: E402
    BASELINE_HORIZON,
    ENTRY_LATENCY,
    _finite,
    _guard_fill,
    _guard_hit,
    _long_score_at,
    _short_score_at,
)
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


# Explicit constants are kept local so this lab cannot accidentally inherit a
# future live profile change.
FEE_BPS = 10.0
SLIPPAGE_BPS = 10.0
STRESS_EXTRA_BPS = 30.0
LEVERAGE = 10.0
GUARD_BPS = 730.0


@dataclass(frozen=True)
class PersistencePolicy:
    name: str
    arm_bars: int | None
    confirm_bars: int | None
    arm_threshold_bps: float
    confirm_threshold_bps: float
    arm_mode: str
    confirm_mode: str
    persistence_bars: int
    guard_bps: float | None = GUARD_BPS


def _policies() -> tuple[PersistencePolicy, ...]:
    """A fixed, interpretable grid; no threshold is selected from outcomes."""

    return (
        PersistencePolicy("baseline_fixed48_guard730", None, None, 0.0, 0.0, "none", "none", 0),
        PersistencePolicy("arm18_confirm24_flow_neg_2bar", 18, 24, 0.0, 0.0, "flow_neg", "flow_neg", 2),
        PersistencePolicy("arm18_confirm24_flow_neg_deep100_2bar", 18, 24, 0.0, -100.0, "flow_neg", "flow_neg", 2),
        PersistencePolicy("arm18_confirm24_flow_neg_deep200_2bar", 18, 24, -100.0, -200.0, "flow_neg", "flow_neg", 2),
        PersistencePolicy("arm18_confirm30_flow_neg_deep100_3bar", 18, 30, 0.0, -100.0, "flow_neg", "flow_neg", 3),
        PersistencePolicy("arm18_confirm36_flow_neg_deep100_3bar", 18, 36, 0.0, -100.0, "flow_neg", "flow_neg", 3),
        PersistencePolicy("arm24_confirm36_flow_neg_deep100_2bar", 24, 36, 0.0, -100.0, "flow_neg", "flow_neg", 2),
        PersistencePolicy("arm18_confirm24_ema_flow_2bar", 18, 24, 0.0, 0.0, "ema_flow_neg", "ema_flow_neg", 2),
        PersistencePolicy("arm18_confirm24_short5_flow_2bar", 18, 24, 0.0, -100.0, "short5_flow_neg", "short5_flow_neg", 2),
        PersistencePolicy("arm18_confirm24_short6_flow_2bar", 18, 24, 0.0, -100.0, "short6_flow_neg", "short6_flow_neg", 2),
        PersistencePolicy("arm18_confirm30_short6_flow_3bar", 18, 30, 0.0, -100.0, "short6_flow_neg", "short6_flow_neg", 3),
        PersistencePolicy("arm24_confirm36_short6_flow_2bar", 24, 36, -100.0, -200.0, "short6_flow_neg", "short6_flow_neg", 2),
        PersistencePolicy("arm18_confirm24_transition_2bar", 18, 24, 0.0, -100.0, "transition", "transition", 2),
        PersistencePolicy("arm18_confirm30_transition_3bar", 18, 30, 0.0, -100.0, "transition", "transition", 3),
    )


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="long_failure_persistence_canonical_10x_v1",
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


def _predicate(frame: pd.DataFrame, index: int, mode: str, threshold_bps: float) -> bool:
    row = frame.iloc[index]
    close = _finite(row.get("close"))
    ema = _finite(row.get("ema24"))
    flow = _finite(row.get("flow_delta"))
    if close is None or ema is None or flow is None:
        return False
    ret = _finite(row.get("_current_return_bps"))
    if ret is None or ret > threshold_bps:
        return False
    ema_broken = close <= ema
    flow_negative = flow < 0.0
    if mode == "flow_neg":
        return flow_negative
    if mode == "ema_flow_neg":
        return ema_broken and flow_negative
    if mode == "short5_flow_neg":
        return flow_negative and _short_score_at(frame, index) >= 5
    if mode == "short6_flow_neg":
        return flow_negative and _short_score_at(frame, index) >= 6
    if mode == "transition":
        return flow_negative and ema_broken and _short_score_at(frame, index) >= 5 and _long_score_at(frame, index) <= 2
    if mode == "none":
        return False
    raise ValueError(f"unknown persistence mode: {mode}")


def _canonical_rows(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], horizon: int) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    profile = _profile()
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows.extend(replay_events(frame, eligible[symbol], side="LONG", profile=profile, exit_spec=ExitSpec(f"fixed_{horizon}", horizon), latency_bars=ENTRY_LATENCY, timeframe="1h"))
    return {_key(row): row for row in rows}


def _replay_one(frame: pd.DataFrame, signal_indices: list[int], policy: PersistencePolicy, stress_bps: float = 0.0) -> tuple[list[dict[str, Any]], int]:
    index = frame.index
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    blocked = 0
    previous_exit = -1
    for raw_signal in sorted(int(v) for v in signal_indices):
        signal_index = raw_signal
        entry_index = signal_index + 1 + ENTRY_LATENCY
        deadline = entry_index + BASELINE_HORIZON - 1
        if entry_index >= len(frame) or deadline >= len(frame):
            continue
        if entry_index <= previous_exit:
            blocked += 1
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        armed = False
        arm_index: int | None = None
        confirm_index: int | None = None
        for current in range(entry_index, deadline + 1):
            hit, stop = _guard_hit(entry, float(highs[current]), float(lows[current]), policy.guard_bps)
            if hit:
                exit_index = current
                exit_price = _guard_fill(float(opens[current]), float(stop))
                exit_reason = "CATASTROPHIC_GUARD"
                break
            bars = current - entry_index + 1
            current_return = (float(closes[current]) - entry) / entry * 10000.0
            # The temporary column is local to this replay and is never
            # persisted.  Every decision uses the closed candle at `current`.
            frame.at[index[current], "_current_return_bps"] = current_return
            if policy.arm_bars is not None and bars == policy.arm_bars:
                if _predicate(frame, current, policy.arm_mode, policy.arm_threshold_bps):
                    armed = True
                    arm_index = current
            if armed and policy.confirm_bars is not None and bars == policy.confirm_bars:
                start = max(entry_index, current - max(1, policy.persistence_bars) + 1)
                persistence = all(_predicate(frame, j, policy.confirm_mode, policy.confirm_threshold_bps) for j in range(start, current + 1))
                if persistence:
                    confirm_index = current
                    exit_index = min(current + 1, deadline)
                    exit_price = float(opens[exit_index]) if exit_index > current else float(closes[current])
                    exit_reason = "STAGED_FAILURE_CONFIRM"
                    break
        previous_exit = max(previous_exit, exit_index)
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
                "staged_armed": bool(armed),
                "arm_index": arm_index,
                "confirm_index": confirm_index,
                "scenario": "stress" if stress_bps else "base",
                "policy": policy.name,
            }
        )
    if "_current_return_bps" in frame.columns:
        frame.drop(columns=["_current_return_bps"], inplace=True)
    return rows, blocked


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
    by_path: dict[str, dict[str, Any]] = {}
    for path in ("fast_win", "late_win", "giveback", "failure"):
        keys = [key for key in h48 if key in base and key in cand and key in h24 and _path_label(float(h24[key].get("net_return_bps", 0)), float(h48[key].get("net_return_bps", 0))) == path]
        base_sum = sum(float(base[key].get("net_return_bps", 0)) for key in keys)
        cand_sum = sum(float(cand[key].get("net_return_bps", 0)) for key in keys)
        cut = [key for key in keys if cand[key].get("exit_reason") == "STAGED_FAILURE_CONFIRM"]
        by_path[path] = {"count": len(keys), "cut_count": len(cut), "cut_rate_pct": (len(cut) / len(keys) * 100) if keys else None, "baseline_net_bps": float(base_sum), "candidate_net_bps": float(cand_sum), "delta_bps": float(cand_sum - base_sum)}
    return {"by_path": by_path, "all_trade_delta_bps": float(sum(float(row.get("net_return_bps", 0)) for row in candidate) - sum(float(row.get("net_return_bps", 0)) for row in baseline)), "staged_cut_count": sum(row.get("exit_reason") == "STAGED_FAILURE_CONFIRM" for row in candidate)}


def _controls(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], policy: PersistencePolicy, base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    base_net = float(summarize_rows(base_rows).get("net_return_bps") or 0)
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            shifted_indices = [i + shift for i in eligible[symbol] if 0 <= i + shift < len(frame)]
            replay, _ = _replay_one(frame, shifted_indices, policy)
            rows.extend(replay)
        shifted[str(shift)] = summarize_rows(rows)
    ordered = sorted(base_rows, key=lambda row: row["signal_time"])
    chunks = np.array_split(np.arange(len(ordered)), 6) if ordered else []
    wf_values = [float(sum(float(ordered[int(i)].get("net_return_bps", 0)) for i in chunk)) for chunk in chunks if len(chunk)]
    returns = np.asarray([float(row.get("net_return_bps", 0)) for row in ordered], dtype=float)
    if len(returns) >= 2:
        rng = np.random.default_rng(20260827)
        paths = rng.choice(returns, size=(500, len(returns)), replace=True).sum(axis=1)
        mc = {"status": "PASS" if float(np.percentile(paths, 5)) > 0 else "FAIL", "p05_final_bps": float(np.percentile(paths, 5)), "p50_final_bps": float(np.percentile(paths, 50)), "runs": 500, "seed": 20260827}
    else:
        mc = {"status": "INSUFFICIENT", "p05_final_bps": None, "runs": 500, "seed": 20260827}
    return {
        "base_net_return_bps": base_net,
        "better_shifted_bars": [int(k) for k, value in shifted.items() if float(value.get("net_return_bps") or -1e18) > base_net],
        "shifted_controls": shifted,
        "walk_forward": {"status": "PASS" if sum(value > 0 for value in wf_values) >= 5 else "FAIL", "positive_windows": int(sum(value > 0 for value in wf_values)), "windows": len(wf_values), "window_net_return_bps": wf_values},
        "monte_carlo": mc,
    }


def run(*, scope_days: int = 730, top_n: int = 8) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    h24 = _canonical_rows(frames, eligible, 24)
    h48 = _canonical_rows(frames, eligible, 48)
    policies = _policies()
    baseline_policy = policies[0]
    baseline: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows, _ = _replay_one(frame, eligible[symbol], baseline_policy)
        baseline.extend(rows)
    baseline.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    results: list[dict[str, Any]] = []
    for policy in policies:
        rows: list[dict[str, Any]] = []
        stress: list[dict[str, Any]] = []
        overlap = 0
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            replay, blocked = _replay_one(frame, eligible[symbol], policy)
            stress_rows, _ = _replay_one(frame, eligible[symbol], policy, stress_bps=STRESS_EXTRA_BPS)
            rows.extend(replay)
            stress.extend(stress_rows)
            overlap += blocked
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        stress.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        end = pd.Timestamp(max(row["signal_time"] for row in rows)) if rows else None
        period = lambda values, days: [row for row in values if end is not None and end - pd.Timedelta(days=days) <= pd.Timestamp(row["signal_time"]) <= end]
        result: dict[str, Any] = {
            "policy": asdict(policy),
            "full": summarize_rows(rows),
            "recent_120d": summarize_rows(period(rows, 120)),
            "holdout": summarize_rows(period(rows, max(1, int(round(scope_days * 0.30))))),
            "stress": summarize_rows(stress),
            "overlap_blocked_signals": int(overlap),
            "paired_effect_vs_baseline_guard730": _paired(baseline, rows, h24, h48),
            "staged_cut_count": int(sum(row.get("exit_reason") == "STAGED_FAILURE_CONFIRM" for row in rows)),
        }
        results.append(result)
    results.sort(key=lambda item: (
        float(item["stress"].get("net_return_bps") or -1e18) > 0 and float(item["holdout"].get("net_return_bps") or -1e18) > 0,
        0.4 * float(item["recent_120d"].get("net_return_bps") or -1e18) + 0.3 * float(item["holdout"].get("net_return_bps") or -1e18) + 0.3 * float(item["stress"].get("net_return_bps") or -1e18),
        float(item["full"].get("pf") or -1e18),
    ), reverse=True)
    for item in results[: max(1, int(top_n))]:
        policy = PersistencePolicy(**item["policy"])
        replay_rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows, _ = _replay_one(frame, eligible[symbol], policy)
            replay_rows.extend(rows)
        item["controls"] = _controls(frames, eligible, policy, replay_rows)
    return {
        "schema_version": "long_failure_persistence_research_v1",
        "report": "LONG_FAILURE_STATEFUL_PERSISTENCE_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "regime": regime},
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "assumptions": {
            "baseline_horizon_bars": BASELINE_HORIZON,
            "entry_latency_bars": ENTRY_LATENCY,
            "leverage": LEVERAGE,
            "fee_bps_round_trip": FEE_BPS,
            "slippage_bps_round_trip": SLIPPAGE_BPS,
            "stress_extra_bps": STRESS_EXTRA_BPS,
            "guard_bps": GUARD_BPS,
            "closed_candle_decision": True,
            "next_open_exit_fill": True,
            "persistence_definition": "all closed candles from confirm-persistence_bars+1 through confirm satisfy confirm predicate",
            "failure_definition": "canonical H24 net <= 0 and H48 net <= 0",
            "late_winner_definition": "canonical H24 net <= 0 and H48 net > 0",
        },
        "policies": [asdict(policy) for policy in policies],
        "results": results,
        "interpretation": "A staged protection rule is viable only if it improves the failure path without a larger late-winner penalty across 180d, 450d and 730d. This is a research report, not a promotion decision.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--save", default="analysis/reports/long_failure_persistence_research_730d_20260827.json")
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = run(scope_days=max(60, int(args.scope_days)), top_n=max(1, int(args.top_n)))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope_days": args.scope_days, "save": str(output), "policies": len(report["results"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
