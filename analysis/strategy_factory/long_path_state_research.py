# -*- coding: utf-8 -*-
"""Causal path-state exit research for the canonical LONG signal set.

This lab tests the observed mirror pattern without using final MFE/MAE labels
to make a live decision:

* failure path: early upside exhaustion -> late downside expansion
* winner path: early downside exhaustion -> late upside expansion

The first-prefix order and running-high age are known only after a closed
candle.  Any path exit is therefore filled at the following open.  This is a
research artifact only; it never writes a candidate, shadow bundle, or live
configuration.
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
from analysis.strategy_factory.long_delayed_exit_research import _guard_fill, _guard_hit  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


HORIZON_BARS = 48
ENTRY_LATENCY = 2
FEE_BPS = 10.0
SLIPPAGE_BPS = 10.0
STRESS_EXTRA_BPS = 30.0
LEVERAGE = 10.0
GUARD_BPS = 730.0


@dataclass(frozen=True)
class PathStatePolicy:
    name: str
    prefix_bars: int
    min_age_bars: int
    stale_high_bars: int
    close_floor_bps: float
    require_negative_flow: bool
    require_oi_decline: bool
    oi_decline_threshold_pct: float = 0.0
    guard_bps: float = GUARD_BPS


def _policies() -> tuple[PathStatePolicy, ...]:
    """Pre-declared small grid; no choice is made from an outcome."""

    return (
        PathStatePolicy("baseline_fixed48_guard730", 0, 0, 0, 0.0, False, False),
        PathStatePolicy("path12_age12_stale6_floor0_flow", 12, 12, 6, 0.0, True, False),
        PathStatePolicy("path12_age12_stale8_floor0_flow", 12, 12, 8, 0.0, True, False),
        PathStatePolicy("path12_age12_stale8_floor_neg100_flow", 12, 12, 8, -100.0, True, False),
        PathStatePolicy("path12_age18_stale8_floor0_flow", 12, 18, 8, 0.0, True, False),
        PathStatePolicy("path12_age12_stale8_floor0_flow_oi_decline", 12, 12, 8, 0.0, True, True),
        PathStatePolicy("path24_age18_stale8_floor0_flow", 24, 18, 8, 0.0, True, False),
    )


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="long_path_state_canonical_10x_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=FEE_BPS / 2.0,
        slippage_bps_per_side=SLIPPAGE_BPS / 2.0,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi"),
        entry_latency_bars=ENTRY_LATENCY,
    )


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("symbol", "")), str(row.get("signal_time", "")), str(row.get("entry_time", "")))


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _path_order(favorable: list[float], adverse: list[float], prefix_bars: int) -> str:
    """Return only the prefix order; no final outcome is consulted."""

    if prefix_bars <= 0 or len(favorable) < prefix_bars or len(adverse) < prefix_bars:
        return "unknown"
    f = np.asarray(favorable[:prefix_bars], dtype=float)
    a = np.asarray(adverse[:prefix_bars], dtype=float)
    if not len(f) or not len(a) or not np.isfinite(f).all() or not np.isfinite(a).all():
        return "unknown"
    high_index = int(np.argmax(f))
    low_index = int(np.argmin(a))
    if high_index == low_index:
        return "unknown"
    return "low_then_high" if low_index < high_index else "high_then_low"


def _canonical_rows(
    frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], *, guard_bps: float | None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    profile = _profile()
    exit_spec = ExitSpec("fixed_48", HORIZON_BARS, hard_stop_bps=guard_bps)
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows.extend(
            replay_events(
                frame,
                eligible[symbol],
                side="LONG",
                profile=profile,
                exit_spec=exit_spec,
                latency_bars=ENTRY_LATENCY,
                timeframe="1h",
            )
        )
    # Equity and drawdown metrics must follow the same chronological order as
    # the path-state replay; symbol-grouped insertion order would manufacture
    # a different drawdown path while leaving the trade set unchanged.
    rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    return rows


def _replay_path_state(
    frame: pd.DataFrame,
    signal_indices: list[int],
    policy: PathStatePolicy,
    *,
    stress_bps: float = 0.0,
) -> list[dict[str, Any]]:
    index = frame.index
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    previous_exit = -1

    for raw_signal in sorted(int(v) for v in signal_indices):
        signal_index = raw_signal
        entry_index = signal_index + 1 + ENTRY_LATENCY
        deadline = entry_index + HORIZON_BARS - 1
        if entry_index >= len(frame) or deadline >= len(frame) or entry_index <= previous_exit:
            continue
        entry = float(opens[entry_index])
        if not math.isfinite(entry) or entry <= 0:
            continue

        exit_index = deadline
        exit_price = float(closes[deadline])
        exit_reason = "MAX_TIME"
        favorable: list[float] = []
        adverse: list[float] = []
        peak_favorable = -math.inf
        bars_since_high = 0
        path_class = "unknown"
        path_class_index: int | None = None
        path_trigger_index: int | None = None
        path_trigger_favorable: float | None = None
        path_trigger_return: float | None = None
        path_trigger_flow: float | None = None
        path_trigger_oi: float | None = None
        oi_missing = False

        for current in range(entry_index, deadline + 1):
            high = float(highs[current])
            low = float(lows[current])
            close = float(closes[current])
            hit, stop = _guard_hit(entry, high, low, policy.guard_bps)
            if hit:
                exit_index = current
                exit_price = _guard_fill(float(opens[current]), float(stop))
                exit_reason = "CATASTROPHIC_GUARD"
                break

            fav = (high - entry) / entry * 10000.0
            adv = (low - entry) / entry * 10000.0
            favorable.append(float(fav))
            adverse.append(float(adv))
            if fav > peak_favorable:
                peak_favorable = fav
                bars_since_high = 0
            else:
                bars_since_high += 1
            bars_held = current - entry_index + 1

            # Prefix order is frozen once the requested closed-bar prefix is
            # available. This is the causal equivalent of the anatomy label.
            if policy.prefix_bars and path_class_index is None and bars_held >= policy.prefix_bars:
                path_class = _path_order(favorable, adverse, policy.prefix_bars)
                path_class_index = current

            if path_class == "high_then_low" and bars_held >= policy.min_age_bars and bars_since_high >= policy.stale_high_bars:
                current_return = (close - entry) / entry * 10000.0
                if current_return <= policy.close_floor_bps:
                    flow = _finite(frame.iloc[current].get("flow_delta"))
                    flow_ok = (not policy.require_negative_flow) or (flow is not None and flow < 0.0)
                    oi = _finite(frame.iloc[current].get("oi_pct_6"))
                    if policy.require_oi_decline:
                        oi_missing = oi is None
                    oi_ok = (not policy.require_oi_decline) or (oi is not None and oi <= policy.oi_decline_threshold_pct)
                    if flow_ok and oi_ok:
                        exit_index = min(current + 1, deadline)
                        exit_price = float(opens[exit_index]) if exit_index > current else close
                        exit_reason = "PATH_FAILED_CONTINUATION"
                        path_trigger_index = current
                        path_trigger_favorable = float(peak_favorable)
                        path_trigger_return = float(current_return)
                        path_trigger_flow = flow
                        path_trigger_oi = oi
                        break

        previous_exit = max(previous_exit, exit_index)
        gross = (exit_price - entry) / entry * 10000.0
        net = gross - FEE_BPS - SLIPPAGE_BPS - stress_bps
        final_fav = max(favorable) if favorable else 0.0
        final_adv = min(adverse) if adverse else 0.0
        row = {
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
            "mfe_bps": float(final_fav),
            "mae_bps": float(final_adv),
            "time_to_mfe_bars": int(np.argmax(favorable)) + 1 if favorable else None,
            "time_to_mae_bars": int(np.argmin(adverse)) + 1 if adverse else None,
            "bars_since_high_at_exit": int(bars_since_high),
            "path_class": path_class,
            "path_class_bars": int(path_class_index - entry_index + 1) if path_class_index is not None else None,
            "path_trigger_bars": int(path_trigger_index - entry_index + 1) if path_trigger_index is not None else None,
            "path_trigger_favorable_bps": path_trigger_favorable,
            "path_trigger_close_return_bps": path_trigger_return,
            "path_trigger_flow_delta": path_trigger_flow,
            "path_trigger_oi_pct_6": path_trigger_oi,
            "path_trigger_oi_missing": bool(oi_missing),
            "guard_bps": float(policy.guard_bps),
            "policy": policy.name,
            "scenario": "stress" if stress_bps else "base",
            "engine": "canonical_path_state_research",
            "execution_profile_id": _profile().profile_id,
        }
        rows.append(row)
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
    cut_keys = [key for key in keys if cand[key].get("exit_reason") == "PATH_FAILED_CONTINUATION"]
    saved = [key for key in cut_keys if float(base[key].get("net_return_bps", 0.0)) < 0.0 and float(cand[key].get("net_return_bps", 0.0)) > float(base[key].get("net_return_bps", 0.0))]
    sacrificed = [key for key in cut_keys if float(base[key].get("net_return_bps", 0.0)) > 0.0 and float(cand[key].get("net_return_bps", 0.0)) < float(base[key].get("net_return_bps", 0.0))]
    delta = sum(float(cand[key].get("net_return_bps", 0.0)) - float(base[key].get("net_return_bps", 0.0)) for key in keys)
    saved_delta = sum(float(cand[key].get("net_return_bps", 0.0)) - float(base[key].get("net_return_bps", 0.0)) for key in saved)
    winner_cost = -sum(float(cand[key].get("net_return_bps", 0.0)) - float(base[key].get("net_return_bps", 0.0)) for key in sacrificed)
    return {
        "paired_trade_count": len(keys),
        "path_exit_count": len(cut_keys),
        "losses_improved": len(saved),
        "winners_reduced": len(sacrificed),
        "losses_improved_net_bps": float(saved_delta),
        "winners_reduced_net_bps": float(-winner_cost),
        "net_delta_bps": float(delta),
        "loss_saved_per_winner_sacrificed_bps": (float(saved_delta / max(1, len(sacrificed))) if sacrificed else None),
        "loss_saved_to_winner_cost_ratio": (float(saved_delta / winner_cost) if winner_cost > 0 else None),
    }


def run(*, scope_days: int = 730) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    baseline_raw = _canonical_rows(frames, eligible, guard_bps=None)
    baseline_guard = _canonical_rows(frames, eligible, guard_bps=GUARD_BPS)
    policies = _policies()
    results: list[dict[str, Any]] = []
    for policy in policies:
        rows: list[dict[str, Any]] = []
        stress: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            current = _replay_path_state(frame, eligible[symbol], policy)
            current_stress = _replay_path_state(frame, eligible[symbol], policy, stress_bps=STRESS_EXTRA_BPS)
            rows.extend(current)
            stress.extend(current_stress)
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        stress.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        end = pd.Timestamp(max(row["signal_time"] for row in rows)) if rows else None
        item = {
            "policy": asdict(policy),
            "full": summarize_rows(rows),
            "recent_120d": summarize_rows(_period(rows, end, 120)),
            "holdout": summarize_rows(_period(rows, end, max(1, int(round(scope_days * 0.30))))),
            "stress": summarize_rows(stress),
            "paired_vs_raw_fixed48": _paired(baseline_raw, rows),
            "paired_vs_guard730_fixed48": _paired(baseline_guard, rows),
            "path_class_counts": {label: sum(row.get("path_class") == label for row in rows) for label in ("low_then_high", "high_then_low", "unknown")},
            "path_exit_reasons": {reason: sum(row.get("exit_reason") == reason for row in rows) for reason in ("PATH_FAILED_CONTINUATION", "CATASTROPHIC_GUARD", "MAX_TIME")},
            "oi_missing_at_path_trigger": int(sum(bool(row.get("path_trigger_oi_missing")) for row in rows)),
        }
        results.append(item)

    # The baseline is a control, not a candidate. Rank only to make the report
    # readable; no status or promotion decision is emitted here.
    results.sort(key=lambda item: (
        float(item["holdout"].get("net_return_bps") or -1e18),
        float(item["stress"].get("net_return_bps") or -1e18),
        float(item["full"].get("net_return_bps") or -1e18),
    ), reverse=True)
    return {
        "schema_version": "long_path_state_research_v1",
        "report": "LONG_CAUSAL_PATH_STATE_RESEARCH",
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
            "guard_bps": GUARD_BPS,
            "stress_extra_bps": STRESS_EXTRA_BPS,
            "closed_candle_decision": True,
            "next_open_path_exit_fill": True,
            "path_order_definition": "argmin(intrabar adverse) vs argmax(intrabar favorable) in the first prefix bars; ties are unknown",
            "failure_path": "high_then_low prefix + stale running high + close floor + optional negative flow/OI decline",
            "winner_path": "low_then_high prefix is never directly exited by this rule",
            "oi_policy": "OI is optional supporting confirmation; missing OI cannot satisfy the OI variant",
        },
        "baseline_raw_fixed48": summarize_rows(baseline_raw),
        "baseline_guard730_fixed48": summarize_rows(baseline_guard),
        "policies": [asdict(policy) for policy in policies],
        "results": results,
        "interpretation": "This is a causal anatomy test. A useful rule must improve the early-upside/late-downside path without sacrificing the late-strength path, and must be rerun through the full validation suite before any shadow decision.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    scope = max(60, int(args.scope_days))
    output = Path(args.save) if args.save else ROOT / f"analysis/reports/long_path_state_research_{scope}d_20260828.json"
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = run(scope_days=scope)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope_days": scope, "save": str(output), "policies": len(report["results"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
