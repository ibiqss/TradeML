# -*- coding: utf-8 -*-
"""LONG-only 180-day OOS replay for the pre-registered union context.

The union cells and execution contract are frozen before the OOS slice.  This
is a diagnostic replay only; it never creates a candidate, shadow bundle, or
live configuration.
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
from analysis.strategy_factory.long_50k_context_neighborhood_audit import _filter_controls  # noqa: E402

SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_union_180d_oos_20260830.json"
CELLS = (
    ("range_mid_relative_strength_mid", "range_position", "relative_strength", 2, 2),
    ("volume_mid_breadth_mid", "volume_percentile", "cross_sectional_rank", 2, 2),
    ("volatility_change_low_breadth_mid", "volatility_change", "cross_sectional_rank", 1, 2),
)
WEIGHTS = (1.00, 1.50, 2.00, 2.25)


def _select(rows: list[dict[str, Any]], lo=None, hi=None) -> list[dict[str, Any]]:
    return [row for row in rows if (lo is None or _ts(row["signal_time"]) >= lo) and (hi is None or _ts(row["signal_time"]) < hi)]


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return _weighted_summary(rows)


def run(*, combo_path: Path, save_path: Path) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    core, _ = apply_window(raw_base, OVERLAY)
    stress, _ = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda row: _ts(row["signal_time"]))
    stress.sort(key=lambda row: _ts(row["signal_time"]))
    frames = build_cross_asset_frames(SYMBOLS, timeframe="1h", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context")
    all_features = _event_features(core, frames)
    all_stress_features = _event_features(stress, frames)
    cutoff = max(_ts(row["signal_time"]) for row in core) - pd.Timedelta(days=180)
    fit_rows = [row for row in core if _ts(row["signal_time"]) < cutoff]
    oos_rows = [row for row in core if _ts(row["signal_time"]) >= cutoff]
    fit_stress_rows = [row for row in stress if _ts(row["signal_time"]) < cutoff]
    oos_stress_rows = [row for row in stress if _ts(row["signal_time"]) >= cutoff]
    fit_features = {key: value for key, value in all_features.items() if key in {_key(row) for row in fit_rows}}
    bounds = _fit_bounds(fit_rows, fit_features)
    oos_features = {key: value for key, value in all_features.items() if key in {_key(row) for row in oos_rows}}
    oos_stress_features = {key: value for key, value in all_stress_features.items() if key in {_key(row) for row in oos_stress_rows}}
    maps = [_cell_support(oos_rows, oos_features, bounds, left, right, lb, rb) for _, left, right, lb, rb in CELLS]
    stress_maps = [_cell_support(oos_stress_rows, oos_stress_features, bounds, left, right, lb, rb) for _, left, right, lb, rb in CELLS]
    support = {_key(row): any(mapping.get(_key(row), False) for mapping in maps) for row in oos_rows}
    stress_support = {_key(row): any(mapping.get(_key(row), False) for mapping in stress_maps) for row in oos_stress_rows}
    accepted = [row for row in oos_rows if support.get(_key(row), False)]
    accepted_stress = [row for row in oos_stress_rows if stress_support.get(_key(row), False)]
    result = {
        "oos_window": {"start": cutoff.isoformat(), "end": max(_ts(row["signal_time"]) for row in oos_rows).isoformat(), "trade_count": len(oos_rows)},
        "fit_window": {"end_exclusive": cutoff.isoformat(), "trade_count": len(fit_rows), "bounds_fit": "fit_rows_only"},
        "union": {
            "support_full": len(accepted),
            "support_by_symbol": {symbol: sum(str(row["symbol"]) == symbol for row in accepted) for symbol in SYMBOLS},
            "raw_supported": _summary(accepted),
            "raw_supported_stress": _summary(accepted_stress),
            "controls": _filter_controls(oos_rows, support),
            "weights": {},
        },
    }
    for weight in WEIGHTS:
        weighted = _weighted_rows(oos_rows, support, weight)
        weighted_stress = _weighted_rows(oos_stress_rows, stress_support, weight)
        result["union"]["weights"][str(weight)] = {
            "summary": _summary(weighted),
            "stress": _summary(weighted_stress),
        }
    report = {
        "schema_version": "long_50k_context_union_180d_oos_v1",
        "report": "LONG_50K_CONTEXT_UNION_180D_OOS",
        "research_only": True,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "core_69k_untouched": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "union_cells_frozen_before_oos": [name for name, *_ in CELLS],
        "result": result,
        "decision": {"status": "RESEARCH_MORE", "no_live_or_shadow_write": True},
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
    u = report["result"]["union"]
    print("OOS", report["result"]["oos_window"])
    print("support", u["support_full"], u["support_by_symbol"], "raw", round(u["raw_supported"]["net_return_bps"], 2), "stress", round(u["raw_supported_stress"]["net_return_bps"], 2), "controls", u["controls"]["shifted_status"], u["controls"]["random"]["status"], u["controls"]["walk_forward"]["status"], u["controls"]["monte_carlo"]["status"])
    for w, item in u["weights"].items():
        print("w", w, "full", round(item["summary"]["net_return_bps"], 2), "stress", round(item["stress"]["net_return_bps"], 2))
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
