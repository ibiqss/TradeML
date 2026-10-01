# -*- coding: utf-8 -*-
"""Strict LONG-only validation of a pre-registered multi-context overlay.

Three cells that independently passed the development random screen are
combined without changing the frozen 69k signal/entry/exit ledger.  The
union/vote is a context allocation overlay, not an independent signal and not
a shadow/live candidate.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.alpha_features import build_cross_asset_frames  # noqa: E402
from analysis.strategy_factory.long_50k_broad_context_sizing_screen import (  # noqa: E402
    COMBO_DEFAULT,
    EXTENSION_MIX,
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
)

SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_union_validation_730d_20260830.json"
CELLS = (
    ("range_mid_relative_strength_mid", "range_position", "relative_strength", 2, 2),
    ("volume_mid_breadth_mid", "volume_percentile", "cross_sectional_rank", 2, 2),
    ("volatility_change_low_breadth_mid", "volatility_change", "cross_sectional_rank", 1, 2),
)
UNION_WEIGHTS = (1.50, 2.00, 2.25, 2.50)
SEED = 20260830


def _periods(rows: list[dict[str, Any]]) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    times = sorted(_ts(row["signal_time"]) for row in rows)
    return times[max(1, int(len(times) * 0.60))], times[max(2, int(len(times) * 0.80))], max(times) - pd.Timedelta(days=120)


def _select(rows: list[dict[str, Any]], lo, hi) -> list[dict[str, Any]]:
    return [row for row in rows if (lo is None or _ts(row["signal_time"]) >= lo) and (hi is None or _ts(row["signal_time"]) < hi)]


def _windows(rows: list[dict[str, Any]], starts: tuple) -> dict[str, Any]:
    train_start, lock_start, recent_start = starts
    return {
        "full": _weighted_summary(rows),
        "train": _weighted_summary(_select(rows, None, train_start)),
        "tune": _weighted_summary(_select(rows, train_start, lock_start)),
        "lockbox": _weighted_summary(_select(rows, lock_start, None)),
        "recent_120d": _weighted_summary(_select(rows, recent_start, None)),
    }


def _union_support(maps: list[dict[tuple[str, int], bool]], rows: list[dict[str, Any]]) -> dict[tuple[str, int], bool]:
    return {_key(row): any(mapping.get(_key(row), False) for mapping in maps) for row in rows}


def _vote_support(maps: list[dict[tuple[str, int], bool]], rows: list[dict[str, Any]]) -> dict[tuple[str, int], int]:
    return {_key(row): int(sum(mapping.get(_key(row), False) for mapping in maps)) for row in rows}


def _apply_vote(rows: list[dict[str, Any]], votes: dict[tuple[str, int], int], one_weight: float, two_weight: float, three_weight: float) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        copy = dict(row)
        count = int(votes.get(_key(row), 0))
        multiplier = one_weight if count == 1 else two_weight if count == 2 else three_weight if count >= 3 else 1.0
        for field in ("gross_return_bps", "net_return_bps", "fees_bps", "slippage_bps", "stress_bps"):
            try:
                copy[field] = float(copy[field]) * multiplier
            except (TypeError, ValueError, KeyError):
                pass
        copy["context_weight"] = multiplier
        copy["context_supported"] = count > 0
        copy["context_vote_count"] = count
        output.append(copy)
    return output


def _filter_controls(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool]) -> dict[str, Any]:
    accepted = [row for row in rows if support.get(_key(row), False)]
    real = float(_weighted_summary(accepted)["net_return_bps"]) if accepted else 0.0
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_support = _shift_support(rows, support, shift)
        shifted[str(shift)] = _weighted_summary([row for row in rows if shifted_support.get(_key(row), False)])
    rng = np.random.default_rng(SEED)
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
    chunks = np.array_split(np.asarray(sorted(accepted, key=lambda row: _ts(row["signal_time"])), dtype=object), 6)
    folds = [float(_weighted_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {
        "accepted_trade_count": len(accepted),
        "real_net_return_bps": real,
        "shifted_status": "PASS" if all(real > float(item["net_return_bps"]) for item in shifted.values()) else "FAIL",
        "random": {"runs": 500, "p90_bps": float(np.quantile(random_values, 0.90)) if random_values else None, "status": "PASS" if random_values and real > float(np.quantile(random_values, 0.90)) else "FAIL"},
        "walk_forward": {"folds": len(folds), "positive_folds": int(sum(value > 0 for value in folds)), "window_nets_bps": folds, "status": "PASS" if len(folds) == 6 and sum(value > 0 for value in folds) >= 5 else "FAIL"},
        "monte_carlo": _bootstrap(accepted, {_key(row): True for row in accepted}, 1.0),
    }


def _weighted_union(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float) -> list[dict[str, Any]]:
    return _weighted_rows(rows, support, weight)


def run(*, combo_path: Path, save_path: Path) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    core, _ = apply_window(raw_base, OVERLAY)
    stress, _ = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda row: _ts(row["signal_time"]))
    stress.sort(key=lambda row: _ts(row["signal_time"]))
    frames = build_cross_asset_frames(SYMBOLS, timeframe="1h", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context")
    features = _event_features(core, frames)
    stress_features = _event_features(stress, frames)
    bounds = _fit_bounds(core, features)
    stress_bounds = bounds
    maps = [_cell_support(core, features, bounds, left, right, lb, rb) for _, left, right, lb, rb in CELLS]
    stress_maps = [_cell_support(stress, stress_features, stress_bounds, left, right, lb, rb) for _, left, right, lb, rb in CELLS]
    union = _union_support(maps, core)
    stress_union = _union_support(stress_maps, stress)
    votes = _vote_support(maps, core)
    stress_votes = _vote_support(stress_maps, stress)
    starts = _periods(core)
    union_accepted = [row for row in core if union.get(_key(row), False)]
    union_stress_accepted = [row for row in stress if stress_union.get(_key(row), False)]
    union_accepted_annotated = [dict(row, context_supported=True, context_weight=1.0) for row in union_accepted]
    union_stress_accepted_annotated = [dict(row, context_supported=True, context_weight=1.0) for row in union_stress_accepted]
    results: dict[str, Any] = {
        "individual_cells": [],
        "union": {"support_full": int(sum(union.values())), "support_by_symbol": {symbol: int(sum(value for key, value in union.items() if key[0] == symbol)) for symbol in SYMBOLS}, "raw_supported_only": _weighted_summary(union_accepted_annotated), "raw_supported_windows": _windows(union_accepted_annotated, starts), "raw_supported_stress": _weighted_summary(union_stress_accepted_annotated), "controls": _filter_controls(core, union), "weights": {}},
        "vote": {"vote_counts": {str(count): int(sum(value == count for value in votes.values())) for count in range(4)}, "weights": {}},
    }
    for name, left, right, lb, rb in CELLS:
        support = _cell_support(core, features, bounds, left, right, lb, rb)
        results["individual_cells"].append({"name": name, "support_full": int(sum(support.values())), "raw": _weighted_summary([row for row in core if support.get(_key(row), False)]), "controls": _filter_controls(core, support)})
    for weight in UNION_WEIGHTS:
        weighted = _weighted_union(core, union, weight)
        weighted_stress = _weighted_union(stress, stress_union, weight)
        results["union"]["weights"][str(weight)] = {
            "summary": _windows(weighted, starts),
            "stress": _weighted_summary(weighted_stress),
            "shifted_controls": _shifted_controls(core, union, weight),
            "random_control": _random_control(core, union, weight),
            "walk_forward": _walk_forward(core, union, weight),
            "monte_carlo": _bootstrap(core, union, weight),
        }
    for one, two, three in ((1.50, 2.00, 2.50), (1.50, 2.25, 2.75), (1.75, 2.25, 2.75)):
        weighted = _apply_vote(core, votes, one, two, three)
        weighted_stress = _apply_vote(stress, stress_votes, one, two, three)
        results["vote"]["weights"][f"{one:.2f}/{two:.2f}/{three:.2f}"] = {"summary": _windows(weighted, starts), "stress": _weighted_summary(weighted_stress)}
    report = {
        "schema_version": "long_50k_context_union_validation_v1",
        "report": "LONG_50K_CONTEXT_UNION_VALIDATION",
        "research_only": True,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "core_69k_untouched": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "reference_core": {"trade_count": len(core)},
        "selection": {"source": "development_random_pass context cells", "lockbox_used_for_selection": False, "cells": [name for name, *_ in CELLS]},
        "results": results,
        "decision": {"status": "RESEARCH_MORE", "union_is_context_overlay_not_independent_alpha": True, "no_live_or_shadow_write": True},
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
    u = report["results"]["union"]
    print(f"union support={u['support_full']} raw={u['raw_supported_only']['net_return_bps']:.1f} shift={u['controls']['shifted_status']} rand={u['controls']['random']['status']} wf={u['controls']['walk_forward']['status']} mc={u['controls']['monte_carlo']['status']}")
    for w, item in u["weights"].items():
        print(f"union w{w} full={item['summary']['full']['net_return_bps']:.1f} lock={item['summary']['lockbox']['net_return_bps']:.1f} stress={item['stress']['net_return_bps']:.1f}")
    for item in report["results"]["individual_cells"]:
        print(item["name"], "support", item["support_full"], "raw", item["raw"]["net_return_bps"], "controls", item["controls"]["shifted_status"], item["controls"]["random"]["status"], item["controls"]["walk_forward"]["status"], item["controls"]["monte_carlo"]["status"])
    for k, item in report["results"]["vote"]["weights"].items():
        print(f"vote {k} full={item['summary']['full']['net_return_bps']:.1f} lock={item['summary']['lockbox']['net_return_bps']:.1f} stress={item['stress']['net_return_bps']:.1f}")
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
