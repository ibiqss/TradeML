# -*- coding: utf-8 -*-
"""Research-only discovery of portable 1h state interactions.

This is the second stage after the univariate state map.  It does not invent
an entry/exit rule.  It fits fixed tertile boundaries on the first 60% of the
1h history, then reports the forward path of every two-state cell on the next
20% validation block and the final 20% holdout block.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.context_contracts import CONTEXT_CONTRACTS, get_context_contract
from analysis.strategy_factory.one_hour_price_action_discovery import (
    FEATURE_SPECS,
    _future_path_labels,
    feature_specs_for_family,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


HORIZONS = (8, 16, 24, 48)
SPLITS = (0.60, 0.80)
COST_STRESS_BPS = (0.0, 10.0, 20.0, 30.0)
PORTABLE_FEATURE_IDS = {
    "price_vs_ema200",
    "ema50_slope",
    "ema200_slope",
    "range_position",
    "range_width_atr",
    "atr_percentile",
    "volatility_change",
    "impulse_signed_atr",
    "close_location_signed",
    "body_to_range",
    "relative_volume",
    "volume_percentile",
    "relative_strength",
    "relative_strength_z",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _summary(rows: pd.DataFrame) -> dict[str, Any]:
    if rows.empty:
        return {"events": 0}
    forward = pd.to_numeric(rows["forward_return_bps"], errors="coerce").dropna()
    if forward.empty:
        return {"events": 0}
    return {
        "events": int(len(forward)),
        "mean_forward_return_bps": float(forward.mean()),
        "median_forward_return_bps": float(forward.median()),
        "positive_direction_rate": float((forward > 0.0).mean()),
        "mean_long_directional_return_bps": float(forward.mean()),
        "mean_short_directional_return_bps": float(-forward.mean()),
    }


def _quantile_edges(series: pd.Series) -> np.ndarray:
    edges = series.quantile([1.0 / 3.0, 2.0 / 3.0]).to_numpy(dtype=float)
    return np.unique(edges)


def _cell_report(
    rows: pd.DataFrame,
    *,
    feature_a: str,
    feature_b: str,
    feature_a_edges: np.ndarray,
    feature_b_edges: np.ndarray,
    horizon: int,
) -> list[dict[str, Any]]:
    if len(feature_a_edges) < 2 or len(feature_b_edges) < 2:
        return []
    a_bucket = np.digitize(rows[feature_a].to_numpy(dtype=float), feature_a_edges, right=True)
    b_bucket = np.digitize(rows[feature_b].to_numpy(dtype=float), feature_b_edges, right=True)
    cells: list[dict[str, Any]] = []
    for a_index in range(3):
        for b_index in range(3):
            cell = rows[(a_bucket == a_index) & (b_bucket == b_index)]
            summary = _summary(cell)
            summary.update({
                "feature_a_bucket": a_index + 1,
                "feature_b_bucket": b_index + 1,
                "horizon_bars": horizon,
            })
            cells.append(summary)
    return cells


def _split_report(
    rows: pd.DataFrame,
    *,
    feature_a: str,
    feature_b: str,
    horizon: int,
    split_times: tuple[pd.Timestamp, pd.Timestamp],
) -> dict[str, Any]:
    first_split, second_split = split_times
    train = rows.loc[rows.index < first_split]
    validation = rows.loc[(rows.index >= first_split) & (rows.index < second_split)]
    holdout = rows.loc[rows.index >= second_split]
    edges_a = _quantile_edges(train[feature_a])
    edges_b = _quantile_edges(train[feature_b])
    result: dict[str, Any] = {
        "feature_a": feature_a,
        "feature_b": feature_b,
        "horizon_bars": horizon,
        "train_events": int(len(train)),
        "validation_events": int(len(validation)),
        "holdout_events": int(len(holdout)),
        "train_quantile_edges_a": edges_a,
        "train_quantile_edges_b": edges_b,
        "status": "OK" if len(edges_a) == 2 and len(edges_b) == 2 else "INSUFFICIENT_UNIQUE_VALUES",
        "split_baseline_forward_return_bps": {
            "train": float(_summary(train).get("mean_forward_return_bps", 0.0)),
            "validation": float(_summary(validation).get("mean_forward_return_bps", 0.0)),
            "holdout": float(_summary(holdout).get("mean_forward_return_bps", 0.0)),
        },
    }
    if result["status"] != "OK":
        return result

    cells: list[dict[str, Any]] = []
    for split_name, split_rows in (("train", train), ("validation", validation), ("holdout", holdout)):
        for cell in _cell_report(
            split_rows,
            feature_a=feature_a,
            feature_b=feature_b,
            feature_a_edges=edges_a,
            feature_b_edges=edges_b,
            horizon=horizon,
        ):
            cell["split"] = split_name
            cells.append(cell)
    result["cells"] = cells

    train_cells = {
        (cell["feature_a_bucket"], cell["feature_b_bucket"]): cell
        for cell in cells
        if cell["split"] == "train" and cell["events"] >= 30
    }
    selected: list[dict[str, Any]] = []
    for key, train_cell in train_cells.items():
        preferred_side = "LONG" if train_cell["mean_forward_return_bps"] >= 0.0 else "SHORT"
        sign = 1.0 if preferred_side == "LONG" else -1.0
        later = {
            cell["split"]: cell
            for cell in cells
            if (cell["feature_a_bucket"], cell["feature_b_bucket"]) == key
        }
        validation_cell = later.get("validation", {"events": 0})
        holdout_cell = later.get("holdout", {"events": 0})
        validation_directional = sign * float(validation_cell.get("mean_forward_return_bps", 0.0))
        holdout_directional = sign * float(holdout_cell.get("mean_forward_return_bps", 0.0))
        train_baseline = sign * result["split_baseline_forward_return_bps"]["train"]
        validation_baseline = sign * result["split_baseline_forward_return_bps"]["validation"]
        holdout_baseline = sign * result["split_baseline_forward_return_bps"]["holdout"]
        train_excess = sign * float(train_cell["mean_forward_return_bps"]) - train_baseline
        validation_excess = validation_directional - validation_baseline
        holdout_excess = holdout_directional - holdout_baseline
        selected.append({
            "feature_a_bucket": key[0],
            "feature_b_bucket": key[1],
            "preferred_side_from_train": preferred_side,
            "train_directional_return_bps": sign * float(train_cell["mean_forward_return_bps"]),
            "validation_directional_return_bps": validation_directional,
            "holdout_directional_return_bps": holdout_directional,
            "train_baseline_directional_return_bps": train_baseline,
            "validation_baseline_directional_return_bps": validation_baseline,
            "holdout_baseline_directional_return_bps": holdout_baseline,
            "train_excess_directional_return_bps": train_excess,
            "validation_excess_directional_return_bps": validation_excess,
            "holdout_excess_directional_return_bps": holdout_excess,
            "train_events": int(train_cell["events"]),
            "validation_events": int(validation_cell.get("events", 0)),
            "holdout_events": int(holdout_cell.get("events", 0)),
            "validation_sign_agree": bool(validation_cell.get("events", 0) >= 30 and validation_directional > 0.0),
            "holdout_sign_agree": bool(holdout_cell.get("events", 0) >= 30 and holdout_directional > 0.0),
            "validation_excess_sign_agree": bool(validation_cell.get("events", 0) >= 30 and validation_excess > 0.0),
            "holdout_excess_sign_agree": bool(holdout_cell.get("events", 0) >= 30 and holdout_excess > 0.0),
            "validation_after_cost_bps": {
                str(cost): validation_directional - cost for cost in COST_STRESS_BPS
            },
            "holdout_after_cost_bps": {
                str(cost): holdout_directional - cost for cost in COST_STRESS_BPS
            },
            "validation_excess_after_cost_bps": {
                str(cost): validation_excess - cost for cost in COST_STRESS_BPS
            },
            "holdout_excess_after_cost_bps": {
                str(cost): holdout_excess - cost for cost in COST_STRESS_BPS
            },
        })
    result["train_selected_cells"] = selected
    return result


def _feature_pairs(
    frame: pd.DataFrame,
    *,
    allowed_feature_ids: set[str] = PORTABLE_FEATURE_IDS,
) -> list[tuple[str, str]]:
    specs = {
        spec["id"]: spec
        for spec in FEATURE_SPECS
        if spec["id"] in allowed_feature_ids
        and pd.to_numeric(frame.get(spec["column"], pd.Series(index=frame.index)), errors="coerce").notna().mean() >= 0.85
    }
    pairs: list[tuple[str, str]] = []
    for left, right in combinations(sorted(specs), 2):
        if specs[left]["group"] != specs[right]["group"]:
            pairs.append((left, right))
    return pairs


def _rows_for_pair(
    frame: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    left_spec: dict[str, str],
    right_spec: dict[str, str],
) -> pd.DataFrame:
    left = pd.to_numeric(frame.get(left_spec["column"], pd.Series(np.nan, index=frame.index)), errors="coerce")
    right = pd.to_numeric(frame.get(right_spec["column"], pd.Series(np.nan, index=frame.index)), errors="coerce")
    rows = pd.DataFrame({left_spec["id"]: left, right_spec["id"]: right, **labels}).replace(
        [np.inf, -np.inf], np.nan
    )
    return rows.dropna(subset=[left_spec["id"], right_spec["id"], "forward_return_bps"])


def _portability_summary(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for report in reports:
        for cell in report.get("train_selected_cells", []):
            entries.append({
                "feature_a": report["feature_a"],
                "feature_b": report["feature_b"],
                "horizon_bars": report["horizon_bars"],
                "feature_a_bucket": cell["feature_a_bucket"],
                "feature_b_bucket": cell["feature_b_bucket"],
                "symbol": report["symbol"],
                **cell,
            })
    keys = sorted({
        (
            entry["feature_a"],
            entry["feature_b"],
            entry["horizon_bars"],
            entry["feature_a_bucket"],
            entry["feature_b_bucket"],
        )
        for entry in entries
    })
    output: list[dict[str, Any]] = []
    for key in keys:
        members = [
            entry
            for entry in entries
            if (
                entry["feature_a"],
                entry["feature_b"],
                entry["horizon_bars"],
                entry["feature_a_bucket"],
                entry["feature_b_bucket"],
            ) == key
        ]
        sides = sorted({entry["preferred_side_from_train"] for entry in members})
        item: dict[str, Any] = {
            "feature_a": key[0],
            "feature_b": key[1],
            "horizon_bars": key[2],
            "feature_a_bucket": key[3],
            "feature_b_bucket": key[4],
            "symbols": sorted(entry["symbol"] for entry in members),
            "symbol_count": len(members),
            "preferred_sides": sides,
            "same_side_across_symbols": len(sides) == 1,
            "all_validation_sign_agree": bool(members) and all(entry["validation_sign_agree"] for entry in members),
            "all_holdout_sign_agree": bool(members) and all(entry["holdout_sign_agree"] for entry in members),
            "all_validation_excess_positive": bool(members) and all(
                entry["validation_excess_sign_agree"] for entry in members
            ),
            "all_holdout_excess_positive": bool(members) and all(
                entry["holdout_excess_sign_agree"] for entry in members
            ),
            "minimum_validation_directional_bps": min(entry["validation_directional_return_bps"] for entry in members),
            "minimum_holdout_directional_bps": min(entry["holdout_directional_return_bps"] for entry in members),
            "minimum_validation_excess_bps": min(entry["validation_excess_directional_return_bps"] for entry in members),
            "minimum_holdout_excess_bps": min(entry["holdout_excess_directional_return_bps"] for entry in members),
            "cost_stress": {},
        }
        for cost in COST_STRESS_BPS:
            cost_key = str(cost)
            item["cost_stress"][cost_key] = {
                "all_validation_positive": all(
                    entry["validation_after_cost_bps"][cost_key] > 0.0 for entry in members
                ),
                "all_holdout_positive": all(
                    entry["holdout_after_cost_bps"][cost_key] > 0.0 for entry in members
                ),
                "all_validation_excess_positive": all(
                    entry["validation_excess_after_cost_bps"][cost_key] > 0.0 for entry in members
                ),
                "all_holdout_excess_positive": all(
                    entry["holdout_excess_after_cost_bps"][cost_key] > 0.0 for entry in members
                ),
            }
        output.append(item)
    return output


def run_discovery(
    *,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    family: str | None = None,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
) -> dict[str, Any]:
    raw_frames = build_cross_asset_frames(
        symbols,
        timeframe="1h",
        data_dir=data_dir,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )
    frames, date_window = resolve_research_window(
        raw_frames,
        start=start,
        end=end,
        lookback_days=lookback_days,
    )
    reports: list[dict[str, Any]] = []
    selected_specs = feature_specs_for_family(family)
    selected_ids = {spec["id"] for spec in selected_specs}
    allowed_ids = PORTABLE_FEATURE_IDS if family is None or family == "all" else selected_ids
    feature_lookup = {spec["id"]: spec for spec in FEATURE_SPECS}
    for symbol, frame in frames.items():
        pairs = _feature_pairs(frame, allowed_feature_ids=allowed_ids)
        split_times = (
            frame.index[int(len(frame.index) * SPLITS[0])],
            frame.index[int(len(frame.index) * SPLITS[1])],
        )
        for horizon in HORIZONS:
            labels = _future_path_labels(frame, horizon)
            for left, right in pairs:
                rows = _rows_for_pair(
                    frame,
                    labels,
                    left_spec=feature_lookup[left],
                    right_spec=feature_lookup[right],
                )
                report = _split_report(
                    rows,
                    feature_a=left,
                    feature_b=right,
                    horizon=horizon,
                    split_times=split_times,
                )
                report["symbol"] = symbol
                report["coverage_a"] = float(
                    pd.to_numeric(frame[feature_lookup[left]["column"]], errors="coerce").notna().mean()
                )
                report["coverage_b"] = float(
                    pd.to_numeric(frame[feature_lookup[right]["column"]], errors="coerce").notna().mean()
                )
                reports.append(report)
    return {
        "schema_version": "one_hour_state_interaction_discovery_v1",
        "research_question": "does_a_causal_1h_state_pair_add_forward_path_information",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "timeframe": "1h",
        "symbols": list(frames),
        "family": family or "all",
        "context_contract": get_context_contract(family).to_dict() if family and family != "all" else None,
        "horizons_bars": list(HORIZONS),
        "splits": {"train": 0.60, "validation": 0.20, "holdout": 0.20},
        "cost_stress_bps": list(COST_STRESS_BPS),
        "quantile_policy": "tertiles_fit_on_train_only",
        "pair_policy": "cross_feature_group_only_portable_features",
        "date_window": date_window,
        "reports": reports,
        "portable_interaction_summary": _portability_summary(reports),
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--family", choices=["all", *sorted(CONTEXT_CONTRACTS)], default="all")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true", help="explicit diagnostic mode; never use for primary selection")
    parser.add_argument("--save", default="analysis/reports/one_hour_state_interaction_discovery_v1.json")
    args = parser.parse_args()
    report = run_discovery(
        symbols=tuple(str(item).upper() for item in args.symbols),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        futures_dir=args.futures_dir,
        family=None if args.family == "all" else args.family,
        start=args.start,
        end=args.end,
        lookback_days=None if args.full_history else args.lookback_days,
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(target), "reports": len(report["reports"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
