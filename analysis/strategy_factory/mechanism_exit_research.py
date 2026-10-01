# -*- coding: utf-8 -*-
"""Research mechanism-specific exits for the selected 1h candidates.

The selected entries are intentionally frozen.  This lab only studies exits
that react to the entry thesis failing (EMA/flow), a hard 10x adverse guard,
and a causal profit-lock.  A thesis condition observed at a closed candle is
filled at the next candle open; an intrabar catastrophic guard is filled at the
guard price or the adverse candle open when it gaps through the guard.

This is research-only.  It never writes a strategy candidate, shadow bundle,
live config, or exchange order.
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
from analysis.strategy_factory.research_experiment import summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON_BARS = 48
FEE_BPS = 10.0
SLIPPAGE_BPS = 10.0
STRESS_EXTRA_BPS = 30.0
LEVERAGE = 10.0


@dataclass(frozen=True)
class ExitPolicy:
    name: str
    grace_bars: int
    guard_bps: float | None
    invalidation: str
    profit_trigger_bps: float | None = None
    profit_retrace_fraction: float | None = None
    no_favorable_bars: int | None = None
    min_favorable_bps: float | None = None


def _policy_grid(side: str) -> tuple[ExitPolicy, ...]:
    # Thresholds are declared before replay and mirror the signal's own
    # thesis: price must retain its EMA side and directional flow.  The guard
    # is a survival boundary, not an alpha stop and not a liquidation quote.
    modes = ("none", "ema", "flow", "ema_and_flow", "ema_or_flow")
    guards: tuple[float | None, ...] = (None, 600.0, 730.0)
    graces = (1, 2, 4)
    locks = (
        (None, None),
        (100.0, 0.50),
        (200.0, 0.50),
    )
    policies: list[ExitPolicy] = []
    for mode in modes:
        for grace in graces:
            for guard in guards:
                # Keep the no-exit baseline separate and unambiguous.
                policies.append(
                    ExitPolicy(
                        name=f"thesis_{mode}_g{grace}_guard{int(guard) if guard else 'none'}",
                        grace_bars=grace,
                        guard_bps=guard,
                        invalidation=mode,
                    )
                )
                if mode != "none":
                    for trigger, retrace in locks:
                        if trigger is None:
                            continue
                        policies.append(
                            ExitPolicy(
                                name=f"thesis_{mode}_g{grace}_guard{int(guard) if guard else 'none'}_lock{int(trigger)}_r{int(retrace * 100)}",
                                grace_bars=grace,
                                guard_bps=guard,
                                invalidation=mode,
                                profit_trigger_bps=trigger,
                                profit_retrace_fraction=retrace,
                            )
                        )
    # A causal early-failure family: if the entry thesis has not produced a
    # minimum favorable excursion by the checkpoint, exit at the next open.
    # This targets fake/late-reversal entries without imposing a blanket tight
    # ATR stop that also cuts recoverable winners.
    for checkpoint in (8, 12, 16, 24):
        for minimum in (25.0, 50.0, 100.0, 150.0):
            for guard in (None, 730.0):
                policies.append(
                    ExitPolicy(
                        name=f"no_favorable_{checkpoint}b_{int(minimum)}bps_guard{int(guard) if guard else 'none'}",
                        grace_bars=1,
                        guard_bps=guard,
                        invalidation="none",
                        no_favorable_bars=checkpoint,
                        min_favorable_bps=minimum,
                    )
                )
    return tuple(policies)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _invalidation(close: float, ema: float, flow: float, side: str, mode: str) -> bool:
    if mode == "none":
        return False
    close_value = _finite(close)
    ema_value = _finite(ema)
    flow_value = _finite(flow)
    if close_value is None or ema_value is None or flow_value is None:
        # Missing thesis context is fail-closed for a protective exit.  The
        # runtime should not keep a position alive on an unknown context.
        return True
    # LONG acceptance requires price above EMA24 and flow >= +0.02.  SHORT
    # downside persistence requires price below EMA24 and flow <= -0.05;
    # crossing -0.02 is a deliberately earlier weakening threshold.
    ema_fail = close_value <= ema_value if side == "LONG" else close_value >= ema_value
    flow_fail = flow_value < 0.0 if side == "LONG" else flow_value > -0.02
    if mode == "ema":
        return ema_fail
    if mode == "flow":
        return flow_fail
    if mode == "ema_and_flow":
        return ema_fail and flow_fail
    if mode == "ema_or_flow":
        return ema_fail or flow_fail
    raise ValueError(f"unknown invalidation mode: {mode}")


def _guard_hit(side: str, entry: float, high: float, low: float, guard_bps: float | None) -> tuple[bool, float | None]:
    if guard_bps is None:
        return False, None
    if side == "LONG":
        stop = entry * (1.0 - guard_bps / 10000.0)
        return low <= stop, stop
    stop = entry * (1.0 + guard_bps / 10000.0)
    return high >= stop, stop


def _guard_fill(side: str, bar_open: float, stop: float) -> float:
    # A gap through the stop is filled at the adverse candle open.
    if side == "LONG" and bar_open <= stop:
        return bar_open
    if side == "SHORT" and bar_open >= stop:
        return bar_open
    return stop


def _replay_one(
    frame: pd.DataFrame,
    signal_indices: list[int],
    *,
    side: str,
    policy: ExitPolicy,
    latency_bars: int = 0,
    stress_bps: float = 0.0,
) -> list[dict[str, Any]]:
    index = frame.index
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    ema_values = frame["ema24"].to_numpy(dtype=float)
    flow_values = frame["flow_delta"].to_numpy(dtype=float)
    direction = 1.0 if side == "LONG" else -1.0
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for signal_index in signal_indices:
        signal_index = int(signal_index)
        entry_index = signal_index + 1 + int(latency_bars)
        deadline = entry_index + HORIZON_BARS - 1
        if entry_index >= len(frame) or deadline >= len(frame):
            continue
        if (signal_index, entry_index) in seen:
            continue
        seen.add((signal_index, entry_index))
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        peak_favorable_bps = 0.0
        stop_price: float | None = None
        for current in range(entry_index, deadline + 1):
            high = float(highs[current])
            low = float(lows[current])
            close = float(closes[current])
            favorable = (high - entry) / entry * 10000.0 if side == "LONG" else (entry - low) / entry * 10000.0
            peak_favorable_bps = max(peak_favorable_bps, favorable)

            hit, candidate_stop = _guard_hit(side, entry, high, low, policy.guard_bps)
            if hit:
                exit_index = current
                stop_price = candidate_stop
                exit_price = _guard_fill(side, float(opens[current]), float(candidate_stop))
                exit_reason = "CATASTROPHIC_GUARD"
                break

            if (
                policy.profit_trigger_bps is not None
                and policy.profit_retrace_fraction is not None
                and current > entry_index
                and peak_favorable_bps >= policy.profit_trigger_bps
            ):
                current_favorable = direction * (close - entry) / entry * 10000.0
                floor = peak_favorable_bps * (1.0 - policy.profit_retrace_fraction)
                if current_favorable <= floor:
                    # Closed-candle observation; fill on the next open when
                    # available, otherwise use the known close at the end.
                    exit_index = min(current + 1, deadline)
                    exit_price = float(opens[exit_index]) if exit_index > current else close
                    exit_reason = "PROFIT_LOCK"
                    break

            if (
                policy.no_favorable_bars is not None
                and policy.min_favorable_bps is not None
                and current - entry_index + 1 >= policy.no_favorable_bars
                and peak_favorable_bps < policy.min_favorable_bps
            ):
                exit_index = min(current + 1, deadline)
                exit_price = float(opens[exit_index]) if exit_index > current else close
                exit_reason = "NO_FAVORABLE_MOVE"
                break

            bars_from_entry = current - entry_index + 1
            if bars_from_entry >= policy.grace_bars and _invalidation( close, ema_values[current], flow_values[current], side, policy.invalidation):
                exit_index = min(current + 1, deadline)
                exit_price = float(opens[exit_index]) if exit_index > current else close
                exit_reason = "THESIS_INVALIDATION"
                break

        gross_bps = direction * (exit_price - entry) / entry * 10000.0
        net_bps = gross_bps - FEE_BPS - SLIPPAGE_BPS - stress_bps
        rows.append(
            {
                "symbol": str(frame.attrs.get("symbol", "UNKNOWN")),
                "side": side,
                "signal_time": index[signal_index].isoformat(),
                "entry_time": index[entry_index].isoformat(),
                "exit_time": index[exit_index].isoformat(),
                "signal_index": signal_index,
                "entry_index": entry_index,
                "entry_latency_bars": int(latency_bars),
                "exit_index": exit_index,
                "bars_held": int(exit_index - entry_index + 1),
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_return_bps": float(gross_bps),
                "net_return_bps": float(net_bps),
                "leverage": LEVERAGE,
                "margin_return_bps": float(net_bps * LEVERAGE),
                "margin_return_pct": float(net_bps * LEVERAGE / 100.0),
                "fees_bps": FEE_BPS,
                "slippage_bps": SLIPPAGE_BPS,
                "stress_bps": float(stress_bps),
                "exit_reason": exit_reason,
                "guard_price": stop_price,
                "peak_favorable_bps": float(peak_favorable_bps),
                "scenario": "stress" if stress_bps else "base",
                "policy": policy.name,
            }
        )
    return rows


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _evaluate_policy(
    frames: dict[str, pd.DataFrame],
    eligible_by_symbol: dict[str, list[int]],
    *,
    side: str,
    policy: ExitPolicy,
    latency_bars: int,
    holdout_days: int,
) -> dict[str, Any]:
    base: list[dict[str, Any]] = []
    stress: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        base.extend(_replay_one(frame, eligible_by_symbol[symbol], side=side, policy=policy, latency_bars=latency_bars))
        stress.extend(_replay_one(frame, eligible_by_symbol[symbol], side=side, policy=policy, latency_bars=latency_bars, stress_bps=STRESS_EXTRA_BPS))
    base.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    stress.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    end = pd.Timestamp(max(row["signal_time"] for row in base)) if base else None
    return {
        "policy": asdict(policy),
        "full": summarize_rows(base),
        "recent_120d": summarize_rows(_period(base, end, 120)) if end is not None else summarize_rows([]),
        "holdout": summarize_rows(_period(base, end, holdout_days)) if end is not None else summarize_rows([]),
        "stress": summarize_rows(stress),
        "trade_count": len(base),
        "trades": base,
    }


def _control_summary(
    frames: dict[str, pd.DataFrame],
    eligible_by_symbol: dict[str, list[int]],
    *,
    side: str,
    policy: ExitPolicy,
    base_latency: int,
    base_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run controls for a short-listed policy without changing its signals."""

    latency_controls: dict[str, Any] = {}
    for latency in (0, 1, 2, 4):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend(
                _replay_one(
                    frame,
                    eligible_by_symbol[symbol],
                    side=side,
                    policy=policy,
                    latency_bars=latency,
                )
            )
        latency_controls[str(latency)] = summarize_rows(rows)

    shifted_controls: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        rows = []
        for symbol, frame in frames.items():
            shifted = [int(i) + int(shift) for i in eligible_by_symbol[symbol] if 0 <= int(i) + int(shift) < len(frame)]
            rows.extend(
                _replay_one(
                    frame,
                    shifted,
                    side=side,
                    policy=policy,
                    latency_bars=base_latency,
                )
            )
        shifted_controls[str(shift)] = summarize_rows(rows)

    ordered = sorted(base_rows, key=lambda row: row["signal_time"])
    chunks = np.array_split(np.arange(len(ordered)), 6) if ordered else []
    wf_sums = [float(sum(float(ordered[int(i)].get("net_return_bps", 0.0)) for i in chunk)) for chunk in chunks if len(chunk)]
    returns = np.asarray([float(row.get("net_return_bps", 0.0)) for row in ordered], dtype=float)
    if len(returns) >= 2:
        rng = np.random.default_rng(20260827)
        paths = rng.choice(returns, size=(500, len(returns)), replace=True).sum(axis=1)
        monte_carlo = {
            "status": "PASS" if float(np.percentile(paths, 5)) > 0 else "FAIL",
            "p05_final_bps": float(np.percentile(paths, 5)),
            "p50_final_bps": float(np.percentile(paths, 50)),
            "runs": 500,
            "seed": 20260827,
        }
    else:
        monte_carlo = {"status": "INSUFFICIENT", "p05_final_bps": None, "runs": 500, "seed": 20260827}
    base_net = float(summarize_rows(ordered).get("net_return_bps") or 0.0)
    better_shifts = [int(shift) for shift, summary in shifted_controls.items() if float(summary.get("net_return_bps") or -1e18) > base_net]
    return {
        "base_latency_bars": int(base_latency),
        "latency_controls": latency_controls,
        "shifted_controls": shifted_controls,
        "better_shifted_bars": better_shifts,
        "walk_forward": {
            "status": "PASS" if len(wf_sums) >= 6 and sum(value > 0 for value in wf_sums) >= 5 else "FAIL",
            "positive_windows": int(sum(value > 0 for value in wf_sums)),
            "windows": 6,
            "window_net_return_bps": wf_sums,
        },
        "monte_carlo": monte_carlo,
    }


def _rank_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
    full = row["full"]
    recent = row["recent_120d"]
    holdout = row["holdout"]
    stress = row["stress"]
    # Research ordering only: recent/holdout/stress must all contribute and
    # drawdown is penalized.  No result here promotes a strategy.
    return (
        float(stress.get("net_return_bps") or -1e12) > 0 and float(holdout.get("net_return_bps") or -1e12) > 0,
        0.35 * float(recent.get("net_return_bps") or -1e12)
        + 0.35 * float(holdout.get("net_return_bps") or -1e12)
        + 0.30 * float(stress.get("net_return_bps") or -1e12),
        -float(full.get("max_dd_bps") or 1e12),
        float(full.get("pf") or -1e12),
    )


def run(*, scope_days: int = 730, top_n: int = 15) -> dict[str, Any]:
    outputs: list[dict[str, Any]] = []
    for side in ("SHORT", "LONG"):
        frames, eligible_by_symbol, _, regime, source, source_result = _prepare(side=side, scope_days=scope_days)
        latency = 0 if side == "SHORT" else 2
        # _prepare's eligible indices already encode the selected strategy's
        # exact 48-hour non-overlap contract.  The custom replay applies the
        # selected LONG two-bar latency to the actual entry candle.
        holdout_days = max(1, int(round(scope_days * 0.30)))
        side_results: list[dict[str, Any]] = []
        for policy in _policy_grid(side):
            result = _evaluate_policy(frames, eligible_by_symbol, side=side, policy=policy, latency_bars=latency, holdout_days=holdout_days)
            result.update(
                {
                    "side": side,
                    "regime": regime,
                    "source": str(source.relative_to(ROOT)).replace("\\", "/"),
                    "candidate_id": source_result.get("spec", {}).get("candidate_id"),
                    "candidate_version": source_result.get("spec", {}).get("candidate_version"),
                    "entry_latency_bars": latency,
                    "research_only": True,
                }
            )
            side_results.append(result)
        side_results.sort(key=_rank_key, reverse=True)
        for result in side_results[: min(12, len(side_results))]:
            result["controls"] = _control_summary(
                frames,
                eligible_by_symbol,
                side=side,
                policy=ExitPolicy(**result["policy"]),
                base_latency=latency,
                base_rows=result["trades"],
            )
        for result in side_results:
            result.pop("trades", None)
        outputs.append(
            {
                "side": side,
                "regime": regime,
                "source": str(source.relative_to(ROOT)).replace("\\", "/"),
                "candidate_id": source_result.get("spec", {}).get("candidate_id"),
                "candidate_version": source_result.get("spec", {}).get("candidate_version"),
                "entry_latency_bars": latency,
                "eligible_count": sum(len(v) for v in eligible_by_symbol.values()),
                "policies_tested": len(side_results),
                "top": side_results[: max(1, int(top_n))],
            }
        )
    return {
        "schema_version": "mechanism_exit_research_v1",
        "report": "SELECTED_STRATEGIES_MECHANISM_EXIT_RESEARCH",
        "scope_days": int(scope_days),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "assumptions": {
            "baseline_horizon_bars": HORIZON_BARS,
            "fee_bps_round_trip": FEE_BPS,
            "slippage_bps_round_trip": SLIPPAGE_BPS,
            "stress_extra_bps": STRESS_EXTRA_BPS,
            "leverage": LEVERAGE,
            "guard_bps_are_screening_boundaries": True,
            "closed_thesis_exit_fills_next_open": True,
            "no_favorable_move_exit_fills_next_open": True,
            "no_signal_reoptimization": True,
        },
        "strategies": outputs,
        "interpretation": "Mechanism-specific exits are diagnostic candidates. A positive full result is not sufficient: recent, holdout, stress, latency, Monte Carlo, and independent parity must still be checked before shadow observation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--save", default="analysis/reports/mechanism_exit_research_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_n=max(1, int(args.top_n)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | strategies={len(report['strategies'])}")
    for side in report["strategies"]:
        for row in side["top"][:5]:
            print(
                f"{side['side']} {row['policy']['name']} | n={row['full']['trade_count']} "
                f"net={row['full']['net_return_bps']:.1f} pf={row['full']['pf'] or 0:.3f} "
                f"recent={row['recent_120d']['net_return_bps']:.1f} "
                f"holdout={row['holdout']['net_return_bps']:.1f} "
                f"stress={row['stress']['net_return_bps']:.1f}"
            )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
