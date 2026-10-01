# -*- coding: utf-8 -*-
"""Two-stage causal risk-state research for the canonical LONG signal set.

The anatomy study found that late losers are usually visible before the late
loss itself: an early high-first path, a stale running high, and deteriorating
range position.  This lab turns that observation into a *risk update*, not a
binary exit.  A warning is created after a closed candle, cancelled by a
reclaim/new high, and only a later confirmation ratchets the protective stop.

Research-only: this module never creates candidates, shadow bundles, live
configuration, or exchange orders.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.long_delayed_exit_research import _guard_fill  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


HORIZON_BARS = 48
ENTRY_LATENCY = 2
FEE_BPS = 10.0
SLIPPAGE_BPS = 10.0
GUARD_BPS = 730.0
LEVERAGE = 10.0


@dataclass(frozen=True)
class RiskStatePolicy:
    name: str
    prefix_bars: int
    warning_age_bars: int
    warning_stale_bars: int
    warning_range_max: float
    warning_floor_bps: float
    confirmation_age_bars: int
    confirmation_stale_bars: int
    confirmation_range_max: float
    confirmation_floor_bps: float
    confirmation_momentum_bars: int
    tightened_stop_bps: float
    require_negative_flow: bool = True
    de_risk_fraction: float = 0.0


def _policies() -> tuple[RiskStatePolicy, ...]:
    # This is intentionally a small, declared research set.  The values are
    # informed by the anatomy ranges, but no variant is promoted here.
    return (
        RiskStatePolicy("baseline_guard730", 0, 0, 0, 1.0, 0.0, 0, 0, 1.0, 0.0, 0, GUARD_BPS, False),
        RiskStatePolicy("staged12_8_rp70_to18_10_rp60_stop300", 12, 12, 8, 0.70, 0.0, 18, 10, 0.60, -50.0, 6, 300.0),
        RiskStatePolicy("staged12_10_rp70_to24_12_rp60_stop300", 12, 12, 10, 0.70, 0.0, 24, 12, 0.60, -50.0, 6, 300.0),
        RiskStatePolicy("staged12_10_rp60_to24_12_rp50_stop400", 12, 12, 10, 0.60, 0.0, 24, 12, 0.50, -50.0, 6, 400.0),
        # Deep-loss confirmation is deliberately late and selective: by the
        # 24th closed bar, no new high for 22 bars plus range deterioration
        # and <= -200 bps close identifies the tail failures without forcing
        # ordinary delayed winners out at the first pause.
        RiskStatePolicy("staged12_10_rp70_to24_22_rp40_floor200_stop300", 12, 12, 10, 0.70, 0.0, 24, 22, 0.40, -200.0, 6, 300.0),
        # Same extreme confirmation, but reduce only half the position at the
        # next open and leave the remainder on the original guard.  This is
        # the asymmetric action tested after the full-stop variants sacrificed
        # delayed winners.
        RiskStatePolicy("staged12_10_rp70_to24_22_rp40_floor200_derisk50", 12, 12, 10, 0.70, 0.0, 24, 22, 0.40, -200.0, 6, GUARD_BPS, True, 0.50),
    )


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="long_path_risk_state_canonical_10x_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=FEE_BPS / 2.0,
        slippage_bps_per_side=SLIPPAGE_BPS / 2.0,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("symbol", "")), str(row.get("signal_time", "")), str(row.get("entry_time", "")))


def _finite(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _prefix_order(favorable: list[float], adverse: list[float], prefix_bars: int) -> str:
    if prefix_bars <= 0 or len(favorable) < prefix_bars or len(adverse) < prefix_bars:
        return "unknown"
    high = int(np.argmax(np.asarray(favorable[:prefix_bars], dtype=float)))
    low = int(np.argmin(np.asarray(adverse[:prefix_bars], dtype=float)))
    if high == low:
        return "unknown"
    return "low_then_high" if low < high else "high_then_low"


def _canonical_rows(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], guard_bps: float | None) -> list[dict[str, Any]]:
    profile = _profile()
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows.extend(
            replay_events(
                frame,
                eligible[symbol],
                side="LONG",
                profile=profile,
                exit_spec=ExitSpec("fixed_48", HORIZON_BARS, hard_stop_bps=guard_bps),
                latency_bars=ENTRY_LATENCY,
                timeframe="1h",
            )
        )
    rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    return rows


def _replay(frame: pd.DataFrame, signal_indices: list[int], policy: RiskStatePolicy, *, stress_bps: float = 0.0) -> list[dict[str, Any]]:
    index = frame.index
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    flow_values = pd.to_numeric(frame.get("flow_delta"), errors="coerce").to_numpy(dtype=float)
    range_values = pd.to_numeric(frame.get("range_position48"), errors="coerce").to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []

    for raw_signal in sorted(int(v) for v in signal_indices):
        signal_index = raw_signal
        entry_index = signal_index + 1 + ENTRY_LATENCY
        deadline = entry_index + HORIZON_BARS - 1
        if entry_index >= len(frame) or deadline >= len(frame):
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue
        initial_stop = entry * (1.0 - GUARD_BPS / 10000.0)
        active_stop = initial_stop
        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        favorable: list[float] = []
        adverse: list[float] = []
        peak_favorable = -math.inf
        bars_since_high = 0
        path_class = "unknown"
        warning = False
        confirmed = False
        warning_index: int | None = None
        confirmation_index: int | None = None
        warning_count = 0
        partial_fraction = 0.0
        partial_price: float | None = None
        partial_index: int | None = None
        partial_pending = False

        for current in range(entry_index, deadline + 1):
            bar_open = float(opens[current])
            high = float(highs[current])
            low = float(lows[current])
            close = float(closes[current])
            # A partial de-risk ordered on the previous closed candle is filled
            # at this bar's open, before the remaining position's guard test.
            if partial_pending and not partial_fraction and policy.de_risk_fraction > 0:
                partial_fraction = min(1.0, max(0.0, float(policy.de_risk_fraction)))
                partial_price = bar_open
                partial_index = current
                partial_pending = False
            # Existing protective stop is always tested before any state update
            # learned from the current closed candle.
            if low <= active_stop:
                exit_index = current
                exit_price = _guard_fill(bar_open, active_stop)
                exit_reason = "STATE_TIGHT_STOP" if confirmed else "CATASTROPHIC_GUARD"
                break

            favorable.append((high - entry) / entry * 10000.0)
            adverse.append((low - entry) / entry * 10000.0)
            new_high = favorable[-1] > peak_favorable
            if new_high:
                peak_favorable = favorable[-1]
                bars_since_high = 0
            else:
                bars_since_high += 1
            bars = current - entry_index + 1
            if policy.prefix_bars and bars == policy.prefix_bars:
                path_class = _prefix_order(favorable, adverse, policy.prefix_bars)

            # A reclaim/new high invalidates the warning; delayed winners are
            # therefore not permanently trapped in the risk state.
            if warning and new_high:
                warning = False
                warning_index = None

            current_return = (close - entry) / entry * 10000.0
            flow = flow_values[current] if current < len(flow_values) else math.nan
            range_position = range_values[current] if current < len(range_values) else math.nan
            flow_ok = (not policy.require_negative_flow) or (math.isfinite(flow) and flow < 0.0)
            warning_ok = (
                path_class == "high_then_low"
                and not warning
                and not confirmed
                and bars >= policy.warning_age_bars
                and bars_since_high >= policy.warning_stale_bars
                and math.isfinite(range_position)
                and range_position <= policy.warning_range_max
                and current_return <= policy.warning_floor_bps
                and flow_ok
            )
            if warning_ok:
                warning = True
                warning_index = current
                warning_count += 1

            # Confirmation is a declared checkpoint, not a rolling search
            # that may pick whichever later bar looks best in hindsight.
            if warning and not confirmed and bars == policy.confirmation_age_bars and bars_since_high >= policy.confirmation_stale_bars:
                momentum_index = current - policy.confirmation_momentum_bars
                momentum_ok = momentum_index >= entry_index and close <= float(closes[momentum_index])
                confirm_ok = (
                    math.isfinite(range_position)
                    and range_position <= policy.confirmation_range_max
                    and current_return <= policy.confirmation_floor_bps
                    and momentum_ok
                    and flow_ok
                )
                if confirm_ok:
                    if policy.de_risk_fraction > 0:
                        partial_pending = True
                    else:
                        active_stop = max(active_stop, entry * (1.0 - policy.tightened_stop_bps / 10000.0))
                    confirmed = True
                    confirmation_index = current

        remaining_fraction = 1.0 - partial_fraction
        final_gross = (exit_price - entry) / entry * 10000.0
        partial_gross = ((partial_price - entry) / entry * 10000.0) if partial_price is not None else 0.0
        gross = partial_fraction * partial_gross + remaining_fraction * final_gross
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
                "entry_latency_bars": ENTRY_LATENCY,
                "bars_held": int(exit_index - entry_index + 1),
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_return_bps": float(gross),
                "net_return_bps": float(net),
                "leverage": LEVERAGE,
                "margin_gross_return_bps": float(gross * LEVERAGE),
                "margin_return_bps": float(net * LEVERAGE),
                "margin_return_pct": float(net * LEVERAGE / 100.0),
                "fees_bps": FEE_BPS,
                "slippage_bps": SLIPPAGE_BPS,
                "stress_bps": float(stress_bps),
                "exit_reason": exit_reason,
                "partial_de_risk": bool(partial_fraction > 0),
                "partial_de_risk_fraction": float(partial_fraction),
                "partial_de_risk_bars": int(partial_index - entry_index + 1) if partial_index is not None else None,
                "mfe_bps": float(max(favorable) if favorable else 0.0),
                "mae_bps": float(min(adverse) if adverse else 0.0),
                "time_to_mfe_bars": int(np.argmax(favorable)) + 1 if favorable else None,
                "time_to_mae_bars": int(np.argmin(adverse)) + 1 if adverse else None,
                "bars_since_high_at_exit": int(bars_since_high),
                "path_class": path_class,
                "warning_count": int(warning_count),
                "warning_bars": int(warning_index - entry_index + 1) if warning_index is not None else None,
                "confirmation_bars": int(confirmation_index - entry_index + 1) if confirmation_index is not None else None,
                "risk_state_confirmed": bool(confirmed),
                "initial_guard_bps": GUARD_BPS,
                "tightened_stop_bps": float(policy.tightened_stop_bps),
                "policy": policy.name,
                "scenario": "stress" if stress_bps else "base",
                "engine": "canonical_path_risk_state_research",
                "execution_profile_id": _profile().profile_id,
            }
        )
    return rows


def _period(rows: list[dict[str, Any]], end: pd.Timestamp | None, days: int) -> list[dict[str, Any]]:
    if not rows or end is None:
        return []
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _paired(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    base = {_key(row): row for row in baseline}
    cand = {_key(row): row for row in candidate}
    keys = sorted(set(base) & set(cand))
    changed = [key for key in keys if cand[key].get("exit_reason") == "STATE_TIGHT_STOP" or cand[key].get("partial_de_risk")]
    delta_values = [float(cand[key].get("net_return_bps", 0.0)) - float(base[key].get("net_return_bps", 0.0)) for key in keys]
    improved = [delta_values[i] for i, key in enumerate(keys) if float(base[key].get("net_return_bps", 0.0)) < 0 and delta_values[i] > 0]
    winner_cost = [delta_values[i] for i, key in enumerate(keys) if float(base[key].get("net_return_bps", 0.0)) > 0 and delta_values[i] < 0]
    return {
        "paired_trade_count": len(keys),
        "tight_stop_exit_count": len(changed),
        "improved_losing_trades": len(improved),
        "winner_cost_trades": len(winner_cost),
        "improved_loss_delta_bps": float(sum(improved)),
        "winner_cost_delta_bps": float(sum(winner_cost)),
        "net_delta_bps": float(sum(delta_values)),
        "improved_loss_to_winner_cost_ratio": float(sum(improved) / (-sum(winner_cost))) if winner_cost and sum(winner_cost) < 0 else None,
    }


def _controls(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], policy: RiskStatePolicy, base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Small pre-promotion robustness controls for the selected policy."""

    base_net = float(summarize_rows(base_rows).get("net_return_bps") or 0.0)
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            moved = [i + shift for i in eligible[symbol] if 0 <= i + shift < len(frame)]
            rows.extend(_replay(frame, moved, policy))
        summary = summarize_rows(sorted(rows, key=lambda row: (row["signal_time"], row["symbol"])))
        shifted[str(shift)] = {"summary": summary, "better_than_base": bool(summary.get("net_return_bps", 0.0) > base_net)}
    ordered = sorted(base_rows, key=lambda row: row["signal_time"])
    chunks = np.array_split(np.arange(len(ordered)), 6) if ordered else []
    wf_values = [float(sum(float(ordered[int(i)].get("net_return_bps", 0.0)) for i in chunk)) for chunk in chunks if len(chunk)]
    returns = np.asarray([float(row.get("net_return_bps", 0.0)) for row in ordered], dtype=float)
    if len(returns) >= 2:
        rng = np.random.default_rng(20260828)
        paths = rng.choice(returns, size=(500, len(returns)), replace=True).sum(axis=1)
        monte_carlo = {
            "status": "PASS" if float(np.percentile(paths, 5)) > 0 else "FAIL",
            "p05_final_bps": float(np.percentile(paths, 5)),
            "p50_final_bps": float(np.percentile(paths, 50)),
            "runs": 500,
            "seed": 20260828,
        }
    else:
        monte_carlo = {"status": "INSUFFICIENT", "p05_final_bps": None, "runs": 500, "seed": 20260828}
    return {
        "base_net_return_bps": base_net,
        "shifted_controls": shifted,
        "better_shifted_bars": [int(shift) for shift, value in shifted.items() if value["better_than_base"]],
        "walk_forward": {
            "status": "PASS" if sum(value > 0 for value in wf_values) >= 5 else "FAIL",
            "positive_windows": int(sum(value > 0 for value in wf_values)),
            "windows": len(wf_values),
            "window_net_return_bps": wf_values,
        },
        "monte_carlo": monte_carlo,
    }


def run(*, scope_days: int = 730) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    baseline_raw = _canonical_rows(frames, eligible, guard_bps=None)
    baseline_guard = _canonical_rows(frames, eligible, guard_bps=GUARD_BPS)
    results: list[dict[str, Any]] = []
    for policy in _policies():
        rows: list[dict[str, Any]] = []
        stress: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows.extend(_replay(frame, eligible[symbol], policy))
            stress.extend(_replay(frame, eligible[symbol], policy, stress_bps=30.0))
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        stress.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        end = pd.Timestamp(max(row["signal_time"] for row in rows)) if rows else None
        result = {
                "policy": asdict(policy),
                "full": summarize_rows(rows),
                "recent_120d": summarize_rows(_period(rows, end, 120)),
                "holdout": summarize_rows(_period(rows, end, max(1, int(round(scope_days * 0.30))))),
                "stress": summarize_rows(stress),
                "paired_vs_raw_fixed48": _paired(baseline_raw, rows),
                "paired_vs_guard730_fixed48": _paired(baseline_guard, rows),
                "path_class_counts": {label: sum(row.get("path_class") == label for row in rows) for label in ("low_then_high", "high_then_low", "unknown")},
                "risk_state_counts": {
                    "warning_seen": int(sum(int(row.get("warning_count", 0)) > 0 for row in rows)),
                    "confirmed": int(sum(bool(row.get("risk_state_confirmed")) for row in rows)),
                    "tight_stop_exit": int(sum(row.get("exit_reason") == "STATE_TIGHT_STOP" for row in rows)),
                    "partial_de_risk": int(sum(bool(row.get("partial_de_risk")) for row in rows)),
                },
            }
        # Run controls for the asymmetric partial de-risk variant; the other
        # variants remain descriptive ablations until a family is selected.
        if policy.de_risk_fraction > 0:
            result["controls"] = _controls(frames, eligible, policy, rows)
        results.append(result)
    return {
        "schema_version": "long_path_risk_state_research_v1",
        "report": "LONG_CAUSAL_PATH_RISK_STATE_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "regime": regime},
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "assumptions": {
            "horizon_bars": HORIZON_BARS,
            "entry_latency_bars": ENTRY_LATENCY,
            "leverage": LEVERAGE,
            "fee_bps_round_trip": FEE_BPS,
            "slippage_bps_round_trip": SLIPPAGE_BPS,
            "initial_guard_bps": GUARD_BPS,
            "closed_candle_state_update": True,
            "next_bar_stop_effect": True,
            "reclaim_definition": "a new intrabar favorable high after warning cancels the warning before confirmation",
            "winner_protection": "low_then_high prefix is never tightened by this rule",
        },
        "baseline_raw_fixed48": summarize_rows(baseline_raw),
        "baseline_guard730_fixed48": summarize_rows(baseline_guard),
        "policies": [asdict(policy) for policy in _policies()],
        "results": results,
        "interpretation": "A risk-state variant is not a promotion candidate. It must improve the late-downside path without winner sacrifice across holdout, stress, shifted timing, random timing, and walk-forward controls before further use.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    scope = max(60, int(args.scope_days))
    output = Path(args.save) if args.save else ROOT / f"analysis/reports/long_path_risk_state_research_{scope}d_20260828.json"
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = run(scope_days=scope)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope_days": scope, "save": str(output), "policies": len(report["results"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
