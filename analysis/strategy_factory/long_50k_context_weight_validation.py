# -*- coding: utf-8 -*-
"""Strict validation of the pre-registered LONG context-weight hypothesis.

The 69k LONG core is immutable.  This audit tests one fixed, causal context
definition at several notional weights; it does not add/remove signals or
create a candidate/shadow bundle.  The 100k target is therefore reported as
an economic sensitivity, never as independent alpha.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_broad_context_sizing_screen import (  # noqa: E402
    COMBO_DEFAULT,
    EXTENSION_MIX,
    FEATURES,
    OVERLAY,
    SYMBOLS,
    _build_events,
    _cell_support,
    _event_features,
    _fit_bounds,
    _key,
    _ts,
    _weighted_rows,
    _weighted_summary,
    apply_window,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_weight_validation_730d_20260830.json"
WEIGHTS = (2.00, 2.25, 2.50, 2.75, 3.00)
RANDOM_RUNS = 500
SEED = 20260830

# This definition was registered before this validation run and was selected
# from the previous train+tune screen.  No lockbox metric is used here.
HYPOTHESES = (
    {
        "name": "range_mid_relative_strength_mid",
        "description": "range-position middle tertile with middle 24-bar relative strength",
        "conditions": (("range_position", 2, "relative_strength", 2),),
    },
    {
        "name": "range_mid_impulse_or_peer_mid",
        "description": "range-position middle tertile and either high impulse or middle cross-sectional rank",
        "conditions": (
            ("range_position", 2, "impulse_signed_atr", 3),
            ("range_position", 2, "cross_sectional_rank", 2),
        ),
    },
    {
        "name": "range_mid_impulse_or_flow_high",
        "description": "range-position middle tertile and either high impulse or high positive flow",
        "conditions": (
            ("range_position", 2, "impulse_signed_atr", 3),
            ("range_position", 2, "delta_flow", 3),
        ),
    },
)


def _composite_support(rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, float | None]], bounds: dict[str, dict[str, np.ndarray]], definition: dict[str, Any]) -> dict[tuple[str, int], bool]:
    maps = [
        _cell_support(rows, features, bounds, left, right, left_bucket, right_bucket)
        for left, left_bucket, right, right_bucket in definition["conditions"]
    ]
    keys = {_key(row) for row in rows}
    return {key: any(mapping.get(key, False) for mapping in maps) for key in keys}


def _periods(rows: list[dict[str, Any]]) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    times = [_ts(row["signal_time"]) for row in ordered]
    return times[max(1, int(len(times) * 0.60))], times[max(2, int(len(times) * 0.80))], max(times) - pd.Timedelta(days=120)


def _select(rows: list[dict[str, Any]], lo: pd.Timestamp | None, hi: pd.Timestamp | None) -> list[dict[str, Any]]:
    return [row for row in rows if (lo is None or _ts(row["signal_time"]) >= lo) and (hi is None or _ts(row["signal_time"]) < hi)]


def _window_summaries(rows: list[dict[str, Any]], starts: tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]) -> dict[str, Any]:
    train_start, lock_start, recent_start = starts
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    times = [_ts(row["signal_time"]) for row in ordered]
    # The caller passes the actual boundaries as the first two values.
    return {
        "full": _weighted_summary(rows),
        "train": _weighted_summary(_select(rows, None, train_start)),
        "tune": _weighted_summary(_select(rows, train_start, lock_start)),
        "lockbox": _weighted_summary(_select(rows, lock_start, None)),
        "recent_120d": _weighted_summary(_select(rows, recent_start, None)),
    }


def _shift_support(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], shift: int) -> dict[tuple[str, int], bool]:
    result: dict[tuple[str, int], bool] = {}
    for symbol in SYMBOLS:
        group = sorted((row for row in rows if str(row["symbol"]) == symbol), key=lambda row: _ts(row["signal_time"]))
        labels = [bool(support.get(_key(row), False)) for row in group]
        shifted = np.roll(np.asarray(labels, dtype=bool), int(shift)) if labels else np.asarray([], dtype=bool)
        if shift > 0:
            shifted[:shift] = False
        elif shift < 0:
            shifted[shift:] = False
        for row, value in zip(group, shifted.tolist()):
            result[_key(row)] = bool(value)
    return result


def _shifted_controls(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float) -> dict[str, Any]:
    real = _weighted_summary(_weighted_rows(rows, support, weight))["net_return_bps"]
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_rows = _weighted_rows(rows, _shift_support(rows, support, shift), weight)
        shifted[str(shift)] = _weighted_summary(shifted_rows)
    return {
        "real_net_return_bps": float(real),
        "shifted": shifted,
        "status": "PASS" if all(float(real) > float(item["net_return_bps"]) for item in shifted.values()) else "FAIL",
    }


def _random_control(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    real_rows = _weighted_rows(rows, support, weight)
    real = float(_weighted_summary(real_rows)["net_return_bps"])
    samples: list[float] = []
    for _ in range(RANDOM_RUNS):
        random_support: dict[tuple[str, int], bool] = {}
        for symbol in SYMBOLS:
            group = sorted((row for row in rows if str(row["symbol"]) == symbol), key=lambda row: _ts(row["signal_time"]))
            labels = np.asarray([bool(support.get(_key(row), False)) for row in group], dtype=bool)
            shuffled = rng.permutation(labels) if len(labels) else labels
            for row, value in zip(group, shuffled.tolist()):
                random_support[_key(row)] = bool(value)
        samples.append(float(_weighted_summary(_weighted_rows(rows, random_support, weight))["net_return_bps"]))
    p90 = float(np.quantile(samples, 0.90)) if samples else None
    return {
        "runs": RANDOM_RUNS,
        "real_net_return_bps": real,
        "random_p50_bps": float(np.quantile(samples, 0.50)) if samples else None,
        "random_p90_bps": p90,
        "status": "PASS" if p90 is not None and real > p90 else "FAIL",
    }


def _walk_forward(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float, folds: int = 6) -> dict[str, Any]:
    ordered = sorted(_weighted_rows(rows, support, weight), key=lambda row: _ts(row["signal_time"]))
    chunks = np.array_split(np.asarray(ordered, dtype=object), folds)
    summaries = [_weighted_summary(list(chunk)) for chunk in chunks if len(chunk)]
    nets = [float(item["net_return_bps"]) for item in summaries]
    return {
        "folds": len(nets),
        "window_nets_bps": nets,
        "positive_folds": int(sum(value > 0.0 for value in nets)),
        "status": "PASS" if len(nets) == folds and sum(value > 0.0 for value in nets) >= 5 else "FAIL",
    }


def _bootstrap(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float) -> dict[str, Any]:
    values = np.asarray([float(row["net_return_bps"]) for row in _weighted_rows(rows, support, weight)], dtype=float)
    if len(values) < 30:
        return {"status": "INSUFFICIENT", "runs": RANDOM_RUNS, "p05_final_bps": None}
    rng = np.random.default_rng(SEED + 1)
    finals = np.asarray([float(rng.choice(values, size=len(values), replace=True).sum()) for _ in range(RANDOM_RUNS)])
    p05 = float(np.quantile(finals, 0.05))
    return {"status": "PASS" if p05 > 0.0 else "FAIL", "runs": RANDOM_RUNS, "p05_final_bps": p05, "p50_final_bps": float(np.quantile(finals, 0.50)), "p95_final_bps": float(np.quantile(finals, 0.95))}


def _audit_hypothesis(rows: list[dict[str, Any]], stress_rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, float | None]], stress_features: dict[tuple[str, int], dict[str, float | None]], bounds: dict[str, dict[str, np.ndarray]], definition: dict[str, Any], starts: tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]) -> list[dict[str, Any]]:
    support = _composite_support(rows, features, bounds, definition)
    stress_support = _composite_support(stress_rows, stress_features, bounds, definition)
    out: list[dict[str, Any]] = []
    for weight in WEIGHTS:
        weighted = _weighted_rows(rows, support, weight)
        weighted_stress = _weighted_rows(stress_rows, stress_support, weight)
        windows = _window_summaries(weighted, starts)
        stress = _weighted_summary(weighted_stress)
        out.append({
            "hypothesis": definition["name"],
            "description": definition["description"],
            "side": "LONG",
            "support_weight": float(weight),
            "support_full": int(sum(support.values())),
            "summary": windows,
            "stress": stress,
            "shifted_controls": _shifted_controls(rows, support, weight),
            "random_control": _random_control(rows, support, weight),
            "walk_forward": _walk_forward(rows, support, weight),
            "monte_carlo": _bootstrap(rows, support, weight),
        })
    return out


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    rows, _ = apply_window(raw_base, OVERLAY)
    stress_rows, _ = apply_window(raw_stress, OVERLAY)
    rows.sort(key=lambda row: _ts(row["signal_time"]))
    stress_rows.sort(key=lambda row: _ts(row["signal_time"]))
    frames = __import__("analysis.strategy_factory.alpha_features", fromlist=["build_cross_asset_frames"]).build_cross_asset_frames(
        SYMBOLS, timeframe="1h", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context"
    )
    features = _event_features(rows, frames)
    stress_features = _event_features(stress_rows, frames)
    bounds = _fit_bounds(rows, features)
    ordered_times = [_ts(row["signal_time"]) for row in rows]
    tune_start = ordered_times[max(1, int(len(ordered_times) * 0.60))]
    lock_start = ordered_times[max(2, int(len(ordered_times) * 0.80))]
    recent_start = max(ordered_times) - pd.Timedelta(days=120)
    starts = (tune_start, lock_start, recent_start)
    baseline = _weighted_summary(_weighted_rows(rows, {_key(row): False for row in rows}, 1.0))
    results: list[dict[str, Any]] = []
    for definition in HYPOTHESES:
        results.extend(_audit_hypothesis(rows, stress_rows, features, stress_features, bounds, definition, starts))
    report = {
        "schema_version": "long_50k_context_weight_validation_v1",
        "report": "LONG_50K_CONTEXT_WEIGHT_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "reference_core": {"trade_count": len(rows), "summary": baseline},
        "contract": {"signal_entry_exit_unchanged": True, "weights": list(WEIGHTS), "context_fit": "train_only", "train": 0.60, "tune": 0.20, "lockbox": 0.20, "base_stress_separate": True, "round_trip_cost_included": True},
        "selection": {"hypotheses_pre_registered": [item["name"] for item in HYPOTHESES], "lockbox_used_for_selection": False, "target_bps": 100000.0},
        "results": results,
        "decision": {"status": "RESEARCH_MORE", "core_69k_untouched": True, "only_long": True, "weight_only_not_independent_alpha": True, "no_candidate_or_live_write": True},
        "thresholds": {symbol: {feature: edges.tolist() for feature, edges in values.items()} for symbol, values in bounds.items()},
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    print("LONG context-weight validation", "core", round(report["reference_core"]["summary"]["net_return_bps"], 2))
    for row in report["results"]:
        s = row["summary"]
        print(row["hypothesis"], "w", row["support_weight"], "full", round(s["full"]["net_return_bps"], 2), "lock", round(s["lockbox"]["net_return_bps"], 2), "stress", round(row["stress"]["net_return_bps"], 2), "shift", row["shifted_controls"]["status"], "rand", row["random_control"]["status"], "wf", row["walk_forward"]["status"], "mc", row["monte_carlo"]["status"])
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
