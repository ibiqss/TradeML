# -*- coding: utf-8 -*-
"""Entry-time autopsy of LONG givebacks and outright failures.

This report answers *why* the two problematic path classes occur.  The
future H24/H48 outcome is used only to label an already completed trade;
candidate conditions are measured exclusively from the signal candle and the
context available at that decision.  No signal, candidate or shadow bundle is
created.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.long_mechanism_attribution import (  # noqa: E402
    _entry_features,
    _key,
    _state,
    _summary,
)
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events  # noqa: E402


H24 = 24
H48 = 48
LATENCY = 2
SYMBOLS = ("BTC", "ETH", "SOL")


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"long_failure_autopsy_h{horizon}_10x_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=LATENCY,
    )


def _bin(value: Any, edges: tuple[float, ...], labels: tuple[str, ...]) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "missing"
    if not math.isfinite(number):
        return "missing"
    for edge, label in zip(edges, labels):
        if number < edge:
            return label
    return labels[-1]


def _group_rows(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key, "missing"))].append(row)
    output: dict[str, Any] = {}
    for value, subset in sorted(groups.items()):
        counts = {
            outcome: sum(1 for row in subset if row["path_label"] == outcome)
            for outcome in ("fast_win", "late_win", "giveback", "failure")
        }
        output[value] = {
            "summary_h48": _summary(subset),
            "outcome_counts": counts,
            "problem_share_pct": float((counts["giveback"] + counts["failure"]) / len(subset) * 100.0) if subset else None,
            "failure_share_pct": float(counts["failure"] / len(subset) * 100.0) if subset else None,
            "giveback_share_pct": float(counts["giveback"] / len(subset) * 100.0) if subset else None,
        }
    return output


def _label_rows(scope_days: int) -> tuple[list[dict[str, Any]], dict[str, Any], Path, dict[str, Any]]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    rows_by_horizon: dict[int, list[dict[str, Any]]] = {}
    for horizon in (H24, H48):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    latency_bars=LATENCY,
                    timeframe="1h",
                )
            )
        rows_by_horizon[horizon] = rows
    h24 = {_key(row): row for row in rows_by_horizon[H24]}
    h48 = {_key(row): row for row in rows_by_horizon[H48]}
    annotated: list[dict[str, Any]] = []
    for key, row48 in h48.items():
        row24 = h24.get(key)
        if row24 is None:
            continue
        p24 = float(row24.get("net_return_bps", 0.0))
        p48 = float(row48.get("net_return_bps", 0.0))
        if p24 > 0.0 and p48 > 0.0:
            path_label = "fast_win"
        elif p24 <= 0.0 and p48 > 0.0:
            path_label = "late_win"
        elif p24 > 0.0 and p48 <= 0.0:
            path_label = "giveback"
        else:
            path_label = "failure"
        features = _entry_features(frames[str(row48["symbol"])], row48)
        row = {**row48, **features, **_state(features), "path_label": path_label}
        row["h24_net_return_bps"] = p24
        row["h48_net_return_bps"] = p48
        annotated.append(row)
    return annotated, {"regime": regime, "scope_days": scope_days}, source, source_result


def run(*, scope_days: int = 180) -> dict[str, Any]:
    rows, meta, source, source_result = _label_rows(scope_days)
    numeric_bins = {
        "flow_delta_bin": ("flow_delta", (0.0, 0.02, 0.05, 0.10), ("<0", "0-.02", ".02-.05", ".05-.10+")),
        "large_delta_50k_bin": ("large_delta_ratio_50k", (0.0, 0.03, 0.08), ("<0", "0-.03", ".03-.08", ".08+")),
        "close_location_bin": ("close_location", (0.50, 0.65, 0.75, 0.85), ("<.50", ".50-.65", ".65-.75", ".75-.85", ".85+")),
        "upper_wick_bin": ("upper_wick_to_range", (0.15, 0.25, 0.35, 0.45), ("<.15", ".15-.25", ".25-.35", ".35-.45", ".45+")),
        "oi6_bin": ("oi_pct_6", (-0.005, 0.0, 0.005, 0.015), ("<-.005", "-.005-0", "0-.005", ".005-.015", ".015+")),
        "rvol_bin": ("rvol20", (0.8, 1.2, 1.5, 2.0), ("<.8", ".8-1.2", "1.2-1.5", "1.5-2", "2+")),
        "shock_bin": ("shock_ratio", (0.8, 1.25, 1.75, 2.5), ("<.8", ".8-1.25", "1.25-1.75", "1.75-2.5", "2.5+")),
        "peer_bin": ("peer_basket_return_24", (0.0, 0.005, 0.015), ("<0", "0-.005", ".005-.015", ".015+")),
        "slope_bin": ("slope24", (0.005, 0.01, 0.02), ("<.005", ".005-.01", ".01-.02", ".02+")),
    }
    binned: dict[str, Any] = {}
    for output_key, (feature, edges, labels) in numeric_bins.items():
        for row in rows:
            row[output_key] = _bin(row.get(feature), edges, labels)
        binned[output_key] = _group_rows(rows, output_key)

    # These are pre-declared mechanism descriptions, not promoted filters.
    mechanism_masks = {
        "clean_upper_acceptance": lambda row: (row.get("close_location") is not None and row.get("close_location") >= 0.75) and (row.get("upper_wick_to_range") is not None and row.get("upper_wick_to_range") <= 0.25),
        "strong_flow": lambda row: row.get("flow_delta") is not None and row.get("flow_delta") >= 0.05,
        "moderate_flow": lambda row: row.get("flow_delta") is not None and 0.02 <= row.get("flow_delta") < 0.05,
        "flow_with_oi_expansion": lambda row: row.get("flow_delta") is not None and row.get("flow_delta") >= 0.02 and row.get("oi_pct_6") is not None and row.get("oi_pct_6") >= 0.005,
        "flow_with_oi_nonexpansion": lambda row: row.get("flow_delta") is not None and row.get("flow_delta") >= 0.02 and row.get("oi_pct_6") is not None and row.get("oi_pct_6") < 0.005,
        "expansion_context": lambda row: (row.get("rvol20") is not None and row.get("rvol20") >= 1.5) or (row.get("shock_ratio") is not None and row.get("shock_ratio") >= 1.25),
        "normal_context": lambda row: (row.get("rvol20") is not None and row.get("rvol20") < 1.5) and (row.get("shock_ratio") is not None and row.get("shock_ratio") < 1.25),
    }
    mechanism_states: dict[str, Any] = {}
    for name, predicate in mechanism_masks.items():
        subset = [row for row in rows if predicate(row)]
        mechanism_states[name] = {
            "summary_h48": _summary(subset),
            "outcome_counts": {outcome: sum(1 for row in subset if row["path_label"] == outcome) for outcome in ("fast_win", "late_win", "giveback", "failure")},
            "problem_share_pct": float(sum(row["path_label"] in {"giveback", "failure"} for row in subset) / len(subset) * 100.0) if subset else None,
            "failure_share_pct": float(sum(row["path_label"] == "failure" for row in subset) / len(subset) * 100.0) if subset else None,
            "giveback_share_pct": float(sum(row["path_label"] == "giveback" for row in subset) / len(subset) * 100.0) if subset else None,
        }

    by_symbol: dict[str, Any] = {}
    for symbol in SYMBOLS:
        subset = [row for row in rows if row["symbol"] == symbol]
        by_symbol[symbol] = {
            "summary_h48": _summary(subset),
            "outcome_counts": {outcome: sum(1 for row in subset if row["path_label"] == outcome) for outcome in ("fast_win", "late_win", "giveback", "failure")},
        }

    worst = sorted(
        rows,
        key=lambda row: float(row.get("h48_net_return_bps", 0.0)),
    )[:20]
    sample = [
        {
            "symbol": row["symbol"],
            "signal_time": row["signal_time"],
            "path_label": row["path_label"],
            "h24_net_return_bps": row["h24_net_return_bps"],
            "h48_net_return_bps": row["h48_net_return_bps"],
            "flow_delta": row.get("flow_delta"),
            "large_delta_ratio_50k": row.get("large_delta_ratio_50k"),
            "close_location": row.get("close_location"),
            "upper_wick_to_range": row.get("upper_wick_to_range"),
            "oi_pct_6": row.get("oi_pct_6"),
            "rvol20": row.get("rvol20"),
            "shock_ratio": row.get("shock_ratio"),
            "peer_basket_return_24": row.get("peer_basket_return_24"),
            "flow_state": row.get("flow_state"),
            "oi_state": row.get("oi_state"),
            "candle_state": row.get("candle_state"),
        }
        for row in worst
    ]
    return {
        "schema_version": "long_failure_autopsy_v1",
        "report": "LONG_FAILURE_AUTOPSY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": meta,
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "label_definition": {
            "giveback": "H24 net > 0 and H48 net <= 0",
            "failure": "H24 net <= 0 and H48 net <= 0",
            "fast_win": "H24 net > 0 and H48 net > 0",
            "late_win": "H24 net <= 0 and H48 net > 0",
            "future_labels_not_entry_features": True,
        },
        "baseline": _summary(rows),
        "binned_entry_features": binned,
        "mechanism_states": mechanism_states,
        "by_symbol": by_symbol,
        "worst_failure_sample": sample,
        "interpretation": "This is an entry-time diagnostic. Givebacks and failures are not interchangeable: the former show early response followed by reversal, while the latter show no response. Any subsequent strategy must route these mechanisms separately and must be validated on fresh rolling windows; this report does not create or promote a filter.",
        "report_hash": canonical_hash({"scope": meta, "rows": sample, "states": mechanism_states}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=180)
    parser.add_argument("--save", default="analysis/reports/long_failure_autopsy_180d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | n={report['baseline']['trade_count']} net={report['baseline']['net_return_bps']:.1f}")
    for name, state in report["mechanism_states"].items():
        print(f"{name} | n={state['summary_h48']['trade_count']} net={state['summary_h48']['net_return_bps']:.1f} problem={state['problem_share_pct']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
