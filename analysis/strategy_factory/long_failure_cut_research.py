# -*- coding: utf-8 -*-
"""Targeted LONG failure-cut research.

The frozen LONG signal set contains two importantly different early-negative
paths: late winners (negative at H24/H36, positive by H48) and outright
failures (non-positive at both H24 and H48).  This lab tests a small,
pre-declared family of *response failure* exits against the exact same signal
keys.  It reports how many outright failures are cut and how many late winners
are sacrificed.  It never writes a strategy candidate, shadow bundle or live
configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_delayed_exit_research import (  # noqa: E402
    BASELINE_HORIZON,
    ENTRY_LATENCY,
    DelayedPolicy,
    _replay_one,
)
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    replay_events,
    summarize_rows,
)


STRESS_EXTRA_BPS = 30.0
GUARD_BPS = 730.0
OUTCOMES = ("fast_win", "late_win", "giveback", "failure")


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("symbol", "")), str(row.get("signal_time", "")), str(row.get("entry_time", "")))


def _path_label(h24: float, h48: float) -> str:
    if h24 > 0.0 and h48 > 0.0:
        return "fast_win"
    if h24 <= 0.0 and h48 > 0.0:
        return "late_win"
    if h24 > 0.0 and h48 <= 0.0:
        return "giveback"
    return "failure"


def _policies() -> tuple[DelayedPolicy, ...]:
    """Small fixed grid; thresholds are not selected from the final result."""

    return (
        DelayedPolicy("baseline_fixed48_guard730", None, "none", 0.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut12_deep_negative_-500_and_thesis", 12, "deep_negative_and_thesis", -500.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut12_deep_negative_-600_and_thesis", 12, "deep_negative_and_thesis", -600.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_deep_negative_-300", 24, "deep_negative", -300.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_deep_negative_-400", 24, "deep_negative", -400.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_deep_negative_-500", 24, "deep_negative", -500.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_deep_negative_-300_and_thesis", 24, "deep_negative_and_thesis", -300.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_deep_negative_-400_and_thesis", 24, "deep_negative_and_thesis", -400.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_deep_negative_-500_and_thesis", 24, "deep_negative_and_thesis", -500.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_deep_negative_-400_and_thesis", 36, "deep_negative_and_thesis", -400.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut18_no_response_flow", 18, "deep_negative_and_flow", 0.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_no_response_flow", 24, "deep_negative_and_flow", 0.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_no_response_ema", 36, "deep_negative_and_ema", 0.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_no_response_ema_-100", 36, "deep_negative_and_ema", -100.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_no_response_short6", 36, "deep_negative_and_short", 0.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_deep_negative_-100_short6", 36, "deep_negative_and_short", -100.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_deep_negative_-300_short6", 36, "deep_negative_and_short", -300.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_deep_negative_-100_ema_flow_large", 36, "deep_negative_and_ema_flow_large", -100.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_transition_0", 24, "deep_negative_and_transition", 0.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut24_transition_-100", 24, "deep_negative_and_transition", -100.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_transition_0", 36, "deep_negative_and_transition", 0.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_transition_-100", 36, "deep_negative_and_transition", -100.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_deep_negative_-300_and_thesis", 36, "deep_negative_and_thesis", -300.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        DelayedPolicy("cut36_deep_negative_-500_and_thesis", 36, "deep_negative_and_thesis", -500.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
        # Broad OR is intentionally retained as a control: it demonstrates
        # the cost of cutting on thesis weakness without material damage.
        DelayedPolicy("control24_thesis_or_deep_negative_-300", 24, "thesis_or_deep_negative", -300.0, 48, "none", 0.0, 0.0, "none", GUARD_BPS),
    )


def _canonical_baseline(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]]) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    """Return canonical H24/H48 rows used only to label path classes."""

    profile = _prepare_profile()
    by_horizon: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for horizon in (24, 48):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=profile,
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    latency_bars=ENTRY_LATENCY,
                    timeframe="1h",
                )
            )
        by_horizon[horizon] = {_key(row): row for row in rows}
    return by_horizon[24], by_horizon[48]


def _prepare_profile():
    from analysis.pipeline_contracts import ExecutionProfile

    return ExecutionProfile(
        profile_id="long_failure_cut_canonical_10x_v1",
        timeframe="1h",
        horizon_bars=BASELINE_HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )


def _run_policy(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], policy: DelayedPolicy, *, stress_bps: float = 0.0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        replayed, _ = _replay_one(frame, eligible[symbol], policy=policy, stress_bps=stress_bps)
        rows.extend(replayed)
    return sorted(rows, key=lambda row: (str(row.get("signal_time", "")), str(row.get("symbol", ""))))


def _paired_effect(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    h24_rows: dict[tuple[str, str, str], dict[str, Any]],
    h48_rows: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    baseline = {_key(row): row for row in baseline_rows}
    candidate = {_key(row): row for row in candidate_rows}
    per_class: dict[str, dict[str, Any]] = {}
    for outcome in OUTCOMES:
        keys = []
        for key, row48 in h48_rows.items():
            row24 = h24_rows.get(key)
            if row24 is None or key not in baseline or key not in candidate:
                continue
            label = _path_label(float(row24.get("net_return_bps", 0.0)), float(row48.get("net_return_bps", 0.0)))
            if label == outcome:
                keys.append(key)
        base_values = [float(baseline[key].get("net_return_bps", 0.0)) for key in keys]
        candidate_values = [float(candidate[key].get("net_return_bps", 0.0)) for key in keys]
        cut_keys = [key for key in keys if str(candidate[key].get("exit_reason", "")) not in {"MAX_TIME", "DATA_END_BASELINE_FALLBACK"}]
        per_class[outcome] = {
            "baseline_count": len(keys),
            "cut_count": len(cut_keys),
            "cut_rate_pct": (len(cut_keys) / len(keys) * 100.0) if keys else None,
            "baseline_net_bps": float(sum(base_values)),
            "candidate_net_bps": float(sum(candidate_values)),
            "delta_bps": float(sum(candidate_values) - sum(base_values)),
        }
    cut_rows = [row for row in candidate_rows if str(row.get("exit_reason", "")) not in {"MAX_TIME", "DATA_END_BASELINE_FALLBACK"}]
    return {
        "by_path": per_class,
        "all_trade_delta_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in candidate_rows) - sum(float(row.get("net_return_bps", 0.0)) for row in baseline_rows)),
        "cut_trade_count": len(cut_rows),
        "cut_exit_reasons": {
            reason: sum(str(row.get("exit_reason", "")) == reason for row in cut_rows)
            for reason in ("EARLY_WEAKNESS", "CATASTROPHIC_GUARD", "LATE_THESIS_INVALIDATION")
        },
        "interpretation": "A cut is counted only when the policy exits before the fixed H48 deadline. Path labels come from canonical H24/H48 outcomes and are never used as entry/exit features.",
    }


def run(*, scope_days: int = 730) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    h24, h48 = _canonical_baseline(frames, eligible)
    policies = _policies()
    baseline_policy = policies[0]
    baseline_rows = _run_policy(frames, eligible, baseline_policy)
    baseline_stress = _run_policy(frames, eligible, baseline_policy, stress_bps=STRESS_EXTRA_BPS)
    results: list[dict[str, Any]] = []
    for policy in policies:
        rows = baseline_rows if policy.name == baseline_policy.name else _run_policy(frames, eligible, policy)
        stress_rows = baseline_stress if policy.name == baseline_policy.name else _run_policy(frames, eligible, policy, stress_bps=STRESS_EXTRA_BPS)
        end = pd.Timestamp(max(row["signal_time"] for row in rows)) if rows else None
        recent_start = end - pd.Timedelta(days=120) if end is not None else None
        holdout_start = end - pd.Timedelta(days=max(1, int(round(scope_days * 0.30)))) if end is not None else None
        period = lambda values, start: [row for row in values if start is not None and start <= pd.Timestamp(row["signal_time"]) <= end]
        results.append(
            {
                "policy": asdict(policy),
                "full": summarize_rows(rows),
                "recent_120d": summarize_rows(period(rows, recent_start)),
                "holdout": summarize_rows(period(rows, holdout_start)),
                "stress": summarize_rows(stress_rows),
                "paired_effect_vs_baseline_guard730": _paired_effect(baseline_rows, rows, h24, h48),
                "trades_cut": [
                    {
                        "symbol": row.get("symbol"),
                        "signal_time": row.get("signal_time"),
                        "exit_time": row.get("exit_time"),
                        "exit_reason": row.get("exit_reason"),
                        "net_return_bps": row.get("net_return_bps"),
                    }
                    for row in rows
                    if str(row.get("exit_reason", "")) not in {"MAX_TIME", "DATA_END_BASELINE_FALLBACK"}
                ],
            }
        )
    return {
        "schema_version": "long_failure_cut_research_v1",
        "report": "LONG_FAILURE_TARGETED_CUT_RESEARCH",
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
            "leverage": 10.0,
            "guard_bps": GUARD_BPS,
            "stress_extra_bps": STRESS_EXTRA_BPS,
            "closed_candle_checkpoint": True,
            "next_open_exit_fill": True,
            "failure_definition": "canonical H24 net <= 0 and H48 net <= 0",
            "late_winner_definition": "canonical H24 net <= 0 and H48 net > 0",
        },
        "results": results,
        "interpretation": "The intended target is the failure class, not every checkpoint-negative trade. A viable protection policy must improve the failure row without paying a larger late-winner penalty. This report is diagnostic; no policy is promoted automatically.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_failure_cut_research_730d_20260827.json")
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = run(scope_days=max(60, int(args.scope_days)))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | scope={report['scope']['scope_days']} policies={len(report['results'])}")
    for item in report["results"]:
        effect = item["paired_effect_vs_baseline_guard730"]
        failure = effect["by_path"]["failure"]
        late = effect["by_path"]["late_win"]
        print(
            f"{item['policy']['name']} | n={item['full']['trade_count']} net={item['full']['net_return_bps']:.1f} "
            f"stress={item['stress']['net_return_bps']:.1f} cut={effect['cut_trade_count']} "
            f"failure_cut={failure['cut_count']}/{failure['baseline_count']} late_cut={late['cut_count']}/{late['baseline_count']} "
            f"delta={effect['all_trade_delta_bps']:.1f}"
        )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
