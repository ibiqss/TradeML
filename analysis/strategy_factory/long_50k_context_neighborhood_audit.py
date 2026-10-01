# -*- coding: utf-8 -*-
"""LONG-only neighborhood audit for the frozen 69k core.

This is a robustness check for the pre-registered range-position x relative-
strength context overlay.  It does not change the core ledger, add/remove
signals, create a strategy candidate, or enable shadow/live execution.
"""

from __future__ import annotations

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
from analysis.strategy_factory.alpha_features import build_cross_asset_frames  # noqa: E402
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
from analysis.strategy_factory.long_50k_context_weight_validation import (  # noqa: E402
    _bootstrap,
    _random_control,
    _shift_support,
    _shifted_controls,
    _walk_forward,
    _window_summaries,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_neighborhood_audit_730d_20260830.json"
WEIGHTS = (2.00, 2.50, 2.75)
LEFT = "range_position"
RIGHT = "relative_strength"


def _periods(rows: list[dict[str, Any]]) -> tuple:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    times = [_ts(row["signal_time"]) for row in ordered]
    return (
        times[max(1, int(len(times) * 0.60))],
        times[max(2, int(len(times) * 0.80))],
        max(times) - pd.Timedelta(days=120),
    )


def _train_support(support: dict[tuple[str, int], bool], rows: list[dict[str, Any]], tune_start) -> int:
    return sum(
        bool(support.get(_key(row), False)) and _ts(row["signal_time"]) < tune_start
        for row in rows
    )


def _filter_controls(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool]) -> dict[str, Any]:
    """Controls for an acceptance filter, preserving per-symbol counts."""
    accepted = [row for row in rows if support.get(_key(row), False)]
    real = float(_weighted_summary(accepted)["net_return_bps"]) if accepted else 0.0
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_support = _shift_support(rows, support, shift)
        shifted[str(shift)] = _weighted_summary([row for row in rows if shifted_support.get(_key(row), False)])
    rng = np.random.default_rng(20260830)
    random_values: list[float] = []
    for _ in range(500):
        random_support: dict[tuple[str, int], bool] = {}
        for symbol in SYMBOLS:
            group = sorted((row for row in rows if str(row["symbol"]) == symbol), key=lambda row: _ts(row["signal_time"]))
            labels = np.asarray([bool(support.get(_key(row), False)) for row in group], dtype=bool)
            shuffled = rng.permutation(labels) if len(labels) else labels
            for row, value in zip(group, shuffled.tolist()):
                random_support[_key(row)] = bool(value)
        random_values.append(float(_weighted_summary([row for row in rows if random_support.get(_key(row), False)])["net_return_bps"]))
    ordered = sorted(accepted, key=lambda row: _ts(row["signal_time"]))
    chunks = np.array_split(np.asarray(ordered, dtype=object), 6)
    fold_values = [float(_weighted_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {
        "accepted_trade_count": len(accepted),
        "real_net_return_bps": real,
        "shifted": shifted,
        "shifted_status": "PASS" if all(real > float(item["net_return_bps"]) for item in shifted.values()) else "FAIL",
        "random": {
            "runs": 500,
            "p50_bps": float(np.quantile(random_values, 0.50)) if random_values else None,
            "p90_bps": float(np.quantile(random_values, 0.90)) if random_values else None,
            "status": "PASS" if random_values and real > float(np.quantile(random_values, 0.90)) else "FAIL",
        },
        "walk_forward": {
            "folds": len(fold_values),
            "window_nets_bps": fold_values,
            "positive_folds": int(sum(value > 0.0 for value in fold_values)),
            "status": "PASS" if len(fold_values) == 6 and sum(value > 0.0 for value in fold_values) >= 5 else "FAIL",
        },
        "monte_carlo": _bootstrap(accepted, {_key(row): True for row in accepted}, 1.0),
    }


def _cell_result(
    rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
    features: dict[tuple[str, int], dict[str, float | None]],
    stress_features: dict[tuple[str, int], dict[str, float | None]],
    bounds: dict[str, dict[str, np.ndarray]],
    starts: tuple,
    left_bucket: int,
    right_bucket: int,
    weight: float,
) -> dict[str, Any]:
    support = _cell_support(rows, features, bounds, LEFT, RIGHT, left_bucket, right_bucket)
    stress_support = _cell_support(stress_rows, stress_features, bounds, LEFT, RIGHT, left_bucket, right_bucket)
    weighted = _weighted_rows(rows, support, weight)
    weighted_stress = _weighted_rows(stress_rows, stress_support, weight)
    supported_only = [row for row in rows if support.get(_key(row), False)]
    unsupported_only = [row for row in rows if not support.get(_key(row), False)]
    supported_stress_only = [row for row in stress_rows if stress_support.get(_key(row), False)]
    summary = _window_summaries(weighted, starts)
    stress = _weighted_summary(weighted_stress)
    tune_start, _, _ = starts
    result = {
        "cell": {"range_position_bucket": left_bucket, "relative_strength_bucket": right_bucket},
        "support_weight": float(weight),
        "support_full": int(sum(support.values())),
        "support_train": int(_train_support(support, rows, tune_start)),
        "support_by_symbol": {
            symbol: int(sum(value for key, value in support.items() if key[0] == symbol))
            for symbol in SYMBOLS
        },
        "summary": summary,
        "stress": stress,
        "raw_supported_only": _weighted_summary(supported_only),
        "raw_unsupported_only": _weighted_summary(unsupported_only),
        "raw_supported_stress_only": _weighted_summary(supported_stress_only),
        "shifted_controls": _shifted_controls(rows, support, weight),
        "random_control": _random_control(rows, support, weight),
        "walk_forward": _walk_forward(rows, support, weight),
        "monte_carlo": _bootstrap(rows, support, weight),
    }
    if (left_bucket, right_bucket) in ((1, 3), (2, 2)) and weight == 2.5:
        result["raw_supported_only_controls"] = _filter_controls(rows, support)
    return result


def run(*, combo_path: Path, save_path: Path) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    rows, _ = apply_window(raw_base, OVERLAY)
    stress_rows, _ = apply_window(raw_stress, OVERLAY)
    rows.sort(key=lambda row: _ts(row["signal_time"]))
    stress_rows.sort(key=lambda row: _ts(row["signal_time"]))
    frames = build_cross_asset_frames(
        SYMBOLS,
        timeframe="1h",
        data_dir="data/historical",
        micro_dir="data/microstructure",
        futures_dir="data/futures_context",
    )
    features = _event_features(rows, frames)
    stress_features = _event_features(stress_rows, frames)
    bounds = _fit_bounds(rows, features)
    starts = _periods(rows)
    baseline = _weighted_summary(_weighted_rows(rows, {_key(row): False for row in rows}, 1.0))
    results = [
        _cell_result(rows, stress_rows, features, stress_features, bounds, starts, left, right, weight)
        for left in (1, 2, 3)
        for right in (1, 2, 3)
        for weight in WEIGHTS
    ]
    report = {
        "schema_version": "long_50k_context_neighborhood_audit_v1",
        "report": "LONG_50K_CONTEXT_NEIGHBORHOOD_AUDIT",
        "research_only": True,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "core_69k_untouched": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "reference_core": {"trade_count": len(rows), "net_return_bps": float(baseline["net_return_bps"])},
        "hypothesis": {
            "left": LEFT,
            "right": RIGHT,
            "buckets": [1, 2, 3],
            "weights": list(WEIGHTS),
            "bounds_fit": "train_only",
        },
        "results": results,
        "decision": {
            "status": "RESEARCH_MORE",
            "reason": "neighborhood_robustness_audit_only",
            "no_live_or_shadow_write": True,
        },
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for row in report["results"]:
        s = row["summary"]["full"]
        lock = row["summary"]["lockbox"]
        print(
            f"q{row['cell']['range_position_bucket']}/q{row['cell']['relative_strength_bucket']} "
            f"w{row['support_weight']:.2f} n={row['support_full']} train={row['support_train']} "
            f"full={s['net_return_bps']:.1f} lock={lock['net_return_bps']:.1f} "
            f"stress={row['stress']['net_return_bps']:.1f} "
            f"shift={row['shifted_controls']['status']} rand={row['random_control']['status']} "
            f"wf={row['walk_forward']['status']} mc={row['monte_carlo']['status']}"
        )
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
