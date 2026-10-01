# -*- coding: utf-8 -*-
"""LONG-only independence audit for the strongest context cells.

The frozen 69k LONG core is unchanged.  This report separates raw acceptance
filter performance from the notional-weight sensitivity and checks whether a
cell survives removing any one symbol.  It never creates a strategy, bundle,
or live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
from analysis.strategy_factory.long_50k_context_neighborhood_audit import _filter_controls  # noqa: E402

SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_independence_audit_730d_20260830.json"
CELLS = (
    {"name": "range_mid_relative_strength_mid", "left": "range_position", "right": "relative_strength", "left_bucket": 2, "right_bucket": 2},
    {"name": "volume_mid_breadth_mid", "left": "volume_percentile", "right": "cross_sectional_rank", "left_bucket": 2, "right_bucket": 2},
    {"name": "volatility_change_low_breadth_mid", "left": "volatility_change", "right": "cross_sectional_rank", "left_bucket": 1, "right_bucket": 2},
)
WEIGHTS = (2.00, 2.50, 2.75, 3.00)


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
    starts = _periods(core)
    results: list[dict[str, Any]] = []
    for definition in CELLS:
        support = _cell_support(core, features, bounds, definition["left"], definition["right"], definition["left_bucket"], definition["right_bucket"])
        stress_support = _cell_support(stress, stress_features, bounds, definition["left"], definition["right"], definition["left_bucket"], definition["right_bucket"])
        accepted = [row for row in core if support.get(_key(row), False)]
        by_symbol: dict[str, Any] = {}
        for symbol in SYMBOLS:
            kept = [row for row in accepted if str(row["symbol"]) != symbol]
            kept_stress = [row for row in stress if stress_support.get(_key(row), False) and str(row["symbol"]) != symbol]
            by_symbol[symbol] = {
                "remaining_trade_count": len(kept),
                "net_return_bps": float(_weighted_summary(kept)["net_return_bps"]) if kept else 0.0,
                "profit_factor": _weighted_summary(kept).get("profit_factor"),
                "stress_net_return_bps": float(_weighted_summary(kept_stress)["net_return_bps"]) if kept_stress else 0.0,
            }
        result: dict[str, Any] = {
            "name": definition["name"],
            "condition": {key: definition[key] for key in ("left", "right", "left_bucket", "right_bucket")},
            "support_full": int(sum(support.values())),
            "support_by_symbol": {symbol: int(sum(value for key, value in support.items() if key[0] == symbol)) for symbol in SYMBOLS},
            "raw_supported_only": _weighted_summary(accepted),
            "raw_supported_only_controls": _filter_controls(core, support),
            "leave_one_symbol_out": by_symbol,
            "weights": {},
        }
        for weight in WEIGHTS:
            weighted = _weighted_rows(core, support, weight)
            weighted_stress = _weighted_rows(stress, stress_support, weight)
            result["weights"][str(weight)] = {
                "summary": _windows(weighted, starts),
                "stress": _weighted_summary(weighted_stress),
            }
        results.append(result)
    report = {
        "schema_version": "long_50k_context_independence_audit_v1",
        "report": "LONG_50K_CONTEXT_INDEPENDENCE_AUDIT",
        "research_only": True,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "core_69k_untouched": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "reference_core": {"trade_count": len(core)},
        "fit": {"bounds": "train_only", "weights": list(WEIGHTS), "selection_source": "development_random_pass_screen"},
        "results": results,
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
    for item in report["results"]:
        c = item["condition"]
        z = item["raw_supported_only_controls"]
        print(
            f"{item['name']} support={item['support_full']} raw={item['raw_supported_only']['net_return_bps']:.1f} "
            f"shift={z['shifted_status']} rand={z['random']['status']} wf={z['walk_forward']['status']} mc={z['monte_carlo']['status']} "
            + " ".join(f"w{weight}={item['weights'][str(weight)]['summary']['full']['net_return_bps']:.1f}" for weight in WEIGHTS)
        )
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
