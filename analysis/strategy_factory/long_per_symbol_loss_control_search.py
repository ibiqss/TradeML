# -*- coding: utf-8 -*-
"""Research-only loss-control replay for the near-50k per-symbol LONG candidates.

The entry rules are taken verbatim from an immutable feature-separator report;
only executable, causal exit protection is varied.  This deliberately does
not write a candidate registry, active strategy file, or shadow bundle.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (
    HORIZON_BARS,
    SYMBOLS,
    _mask_from_config,
    _profile,
    _scope_frames,
)
from analysis.strategy_factory.long_per_symbol_temporal_search import (
    _apply_rule,
    _temporal_arrays,
)
from analysis.strategy_factory.long_per_symbol_feature_separator_search import _filters
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import (
    ExperimentSpec,
    ExitSpec,
    _non_overlapping_signal_indices,
    evaluate_experiment,
    replay_events,
    summarize_rows,
)


SOURCE_DEFAULT = "analysis/reports/long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json"


def _exit_grid() -> list[dict[str, Any]]:
    """Small interpretable grid; all values are unlevered price-bps."""

    return [
        {"name": "fixed_48", "spec": ExitSpec("fixed_48", HORIZON_BARS)},
        {"name": "hard_sl_500", "spec": ExitSpec("hard_sl_500", HORIZON_BARS, hard_stop_bps=500.0)},
        {"name": "hard_sl_600", "spec": ExitSpec("hard_sl_600", HORIZON_BARS, hard_stop_bps=600.0)},
        {"name": "hard_sl_700", "spec": ExitSpec("hard_sl_700", HORIZON_BARS, hard_stop_bps=700.0)},
        {"name": "hard_sl_800", "spec": ExitSpec("hard_sl_800", HORIZON_BARS, hard_stop_bps=800.0)},
        {
            "name": "ladder_200_300_400_600",
            "spec": ExitSpec(
                "ladder_200_300_400_600",
                HORIZON_BARS,
                hard_stop_bps=700.0,
                mfe_stop_steps=((200.0, -300.0), (300.0, -100.0), (400.0, 50.0), (600.0, 150.0)),
            ),
        },
        {
            "name": "ladder_250_400_600",
            "spec": ExitSpec(
                "ladder_250_400_600",
                HORIZON_BARS,
                hard_stop_bps=700.0,
                mfe_stop_steps=((250.0, -300.0), (400.0, 0.0), (600.0, 100.0)),
            ),
        },
        {
            "name": "ladder_with_stale_tighten",
            "spec": ExitSpec(
                "ladder_with_stale_tighten",
                HORIZON_BARS,
                hard_stop_bps=700.0,
                mfe_stop_steps=((200.0, -300.0), (300.0, -100.0), (400.0, 50.0), (600.0, 150.0)),
                stale_high_tighten_bars=8,
            ),
        },
        # A thesis-failure exit uses only the current closed candle's price,
        # EMA and flow.  It is intentionally separate from the MFE ladder: the
        # latter reacts to past profit, while this family asks whether a late
        # long thesis is still intact after a minimum holding age.
        {
            "name": "thesis_12_arm_24_checkpoint",
            "spec": ExitSpec(
                "thesis_12_arm_24_checkpoint",
                HORIZON_BARS,
                time_arm_bars=12,
                time_confirm_bars=24,
                time_persistence_bars=3,
                time_arm_threshold_bps=0.0,
                time_confirm_threshold_bps=-25.0,
                time_mode="ema_flow_neg",
                time_confirmation_mode="checkpoint",
            ),
        },
        {
            "name": "thesis_18_arm_24_checkpoint",
            "spec": ExitSpec(
                "thesis_18_arm_24_checkpoint",
                HORIZON_BARS,
                time_arm_bars=18,
                time_confirm_bars=24,
                time_persistence_bars=3,
                time_arm_threshold_bps=0.0,
                time_confirm_threshold_bps=-25.0,
                time_mode="ema_flow_neg",
                time_confirmation_mode="checkpoint",
            ),
        },
        {
            "name": "thesis_18_arm_36_checkpoint",
            "spec": ExitSpec(
                "thesis_18_arm_36_checkpoint",
                HORIZON_BARS,
                time_arm_bars=18,
                time_confirm_bars=36,
                time_persistence_bars=3,
                time_arm_threshold_bps=0.0,
                time_confirm_threshold_bps=-50.0,
                time_mode="ema_flow_neg",
                time_confirmation_mode="checkpoint",
            ),
        },
        {
            "name": "thesis_24_arm_36_checkpoint",
            "spec": ExitSpec(
                "thesis_24_arm_36_checkpoint",
                HORIZON_BARS,
                time_arm_bars=24,
                time_confirm_bars=36,
                time_persistence_bars=3,
                time_arm_threshold_bps=0.0,
                time_confirm_threshold_bps=-50.0,
                time_mode="ema_flow_neg",
                time_confirmation_mode="checkpoint",
            ),
        },
    ]


def _masks(frames: dict[str, pd.DataFrame], choices: dict[str, Any], start: pd.Timestamp) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for symbol in SYMBOLS:
        choice = choices[symbol]
        frame = frames[symbol]
        base = _mask_from_config(frame, choice["base_config"]).to_numpy(bool)
        rule = choice["rule"]
        base = _apply_rule(base, _temporal_arrays(frame, int(rule.get("prior_shift", 3))), rule)
        mask = base & _filters(frame, rule)
        mask &= np.asarray(frame.index >= start)
        out[symbol] = pd.Series(mask, index=frame.index, dtype=bool)
    return out


def _evaluate(
    frames: dict[str, pd.DataFrame],
    signals: dict[str, pd.Series],
    exit_spec: ExitSpec,
    snapshot: str,
    random_runs: int,
    candidate_suffix: str,
) -> dict[str, Any]:
    spec = ExperimentSpec(
        experiment_id="long_per_symbol_loss_control_exact",
        candidate_id="LONG_PER_SYMBOL_FEATURE_SEPARATOR",
        candidate_version=f"loss_control_{candidate_suffix}",
        sleeve="regime_long_research",
        side="LONG",
        timeframe="1h",
        regime_id="ALL_CONTEXT",
        symbols=tuple(SYMBOLS),
        execution_profile=_profile(4),
        exit_spec=exit_spec,
        data_snapshot_id=snapshot,
        context_snapshot_id=canonical_hash({s: "all_context" for s in SYMBOLS}),
        base_latency_bars=4,
        latency_grid=(0, 1, 2, 4),
        holdout_days=219,
        random_runs=max(10, int(random_runs)),
    )
    return evaluate_experiment(frames, signals, spec)


def _evaluate_fast(
    frames: dict[str, pd.DataFrame],
    signals: dict[str, pd.Series],
    exit_spec: ExitSpec,
    random_runs: int,
) -> dict[str, Any]:
    """Fast screen that skips the expensive all-regime random timing control.

    The final candidates still require ``evaluate_experiment``; this helper is
    only for reducing a larger exit grid to a few variants before the full
    control suite.  It preserves the exact replay/stop implementation.
    """
    profile = _profile(4)
    rows: list[dict[str, Any]] = []
    stressed: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = frames[symbol]
        raw_indices = np.flatnonzero(signals[symbol].to_numpy(bool)).tolist()
        indices = _non_overlapping_signal_indices(frame, raw_indices, horizon_bars=HORIZON_BARS)
        rows.extend(replay_events(frame, indices, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=4, scenario="base", timeframe="1h"))
        stressed.extend(replay_events(frame, indices, side="LONG", profile=profile, exit_spec=exit_spec, latency_bars=4, scenario="stress", stress_bps_override=30.0, timeframe="1h"))
    rows.sort(key=lambda row: row["signal_time"])
    stressed.sort(key=lambda row: row["signal_time"])
    end = max((pd.Timestamp(row["signal_time"]) for row in rows), default=None)
    recent = [row for row in rows if end is not None and pd.Timestamp(row["signal_time"]) >= end - pd.Timedelta(days=120)]
    holdout = [row for row in rows if end is not None and pd.Timestamp(row["signal_time"]) >= end - pd.Timedelta(days=219)]
    return {
        "schema_version": "fast_loss_control_replay_v1",
        "status": "SCREEN_ONLY",
        "pooled": {"full": summarize_rows(rows), "recent_120d": summarize_rows(recent), "holdout": summarize_rows(holdout), "stress": summarize_rows(stressed)},
        "trades": rows,
        "random_runs": int(random_runs),
        "hard_failures": ["fast_screen_controls_skipped"],
        "walk_forward": {"status": "NOT_RUN"},
        "monte_carlo": {"status": "NOT_RUN"},
    }


def run(source_path: str = SOURCE_DEFAULT, scope_days: int = 730, random_runs: int = 100, fast: bool = False) -> dict[str, Any]:
    source = json.loads((ROOT / source_path).read_text(encoding="utf-8"))
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=max(180, int(scope_days)))
    _scope_frames(frames, start)
    snapshot = canonical_hash({symbol: str(frames[symbol].index.max()) for symbol in SYMBOLS})

    # Compare the loss-aware top (rank 1) and the Monte-Carlo-passing duplicate
    # (rank 3).  Identical masks are de-duplicated by their signal hash.
    candidate_indices = [0]
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    for index in candidate_indices:
        source_result = source["results"][index]
        choices = source_result["mechanism_research"]["choices"]
        choice_hash = canonical_hash(choices)
        if choice_hash in seen:
            continue
        seen.add(choice_hash)
        signals = _masks(frames, choices, start)
        variants = _exit_grid()
        if fast:
            # The hard-stop/ladder family already has a full-control report;
            # fast mode narrows to the untested thesis-failure candidates.
            variants = [item for item in variants if item["name"] == "fixed_48" or item["name"].startswith("thesis_")]
        for variant in variants:
            evaluated = (
                _evaluate_fast(frames, signals, variant["spec"], random_runs)
                if fast
                else _evaluate(frames, signals, variant["spec"], snapshot, random_runs, f"source{index + 1}_{variant['name']}" )
            )
            evaluated["source_rank"] = index + 1
            evaluated["exit_variant"] = variant["name"]
            evaluated["entry_choice_hash"] = choice_hash
            evaluated["entry_choices"] = choices
            results.append(evaluated)

    report = {
        "schema_version": "long_per_symbol_loss_control_search_v1",
        "report": "LONG_PER_SYMBOL_LOSS_CONTROL_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"path": source_path, "source_report_hash": source.get("report_hash")},
        "scope": {"scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat()},
        "search": {"candidate_ranks": [1, 3], "exit_variants": [x["name"] for x in _exit_grid()], "random_runs": int(random_runs)},
        "results": results,
    }
    report["report_hash"] = canonical_hash({"results": results, "scope_end": end.isoformat()})
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=SOURCE_DEFAULT)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--fast", action="store_true", help="skip expensive random/latency controls for exit-grid screening")
    parser.add_argument("--save", default="analysis/reports/long_per_symbol_loss_control_search_730d_20260828_mc100.json")
    args = parser.parse_args()
    report = run(args.source, args.scope_days, args.random_runs, args.fast)
    Path(args.save).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for result in report["results"]:
        full = result.get("pooled", {}).get("full", {})
        print(
            result["source_rank"],
            result["exit_variant"],
            full,
            "hard=",
            result.get("hard_failures"),
            "wf=",
            result.get("walk_forward"),
            "mc=",
            result.get("monte_carlo"),
        )
    print("Saved:", args.save)


if __name__ == "__main__":
    main()
