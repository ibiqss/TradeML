# -*- coding: utf-8 -*-
"""Broad, LONG-only causal context-weight screen for the frozen 69k core.

The frozen LONG signal, entry and exit are immutable here.  This experiment
does not add or remove a trade; it evaluates a small notional weight on
train-fitted two-feature state cells.  Candidate cells are selected on the
first 80 percent (development+tune) and the final 20 percent is reported only
as an unseen lockbox.  It is deliberately exploratory and never creates a
strategy, shadow bundle, or live configuration.
"""

from __future__ import annotations

import argparse
import itertools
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
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
)
from analysis.strategy_factory.long_50k_entry_context_screen import OVERLAY  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    apply_window,
)
from analysis.strategy_factory.long_50k_context_sizing_screen import (  # noqa: E402
    _key,
    _ts,
    _weighted_rows,
    _weighted_summary,
    _windows,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_broad_context_sizing_screen_730d_20260830.json"
SYMBOLS = ("BTC", "ETH", "SOL")
FEATURES = {
    "price_vs_ema200": ("price_vs_ema_200_pct", "structure"),
    "ema50_slope": ("ema_50_slope_12_pct", "structure"),
    "ema200_slope": ("ema_200_slope_12_pct", "structure"),
    "range_position": ("range_position_20", "structure"),
    "range_width_atr": ("range_width_atr_20", "structure"),
    "atr_percentile": ("atr_pct_rank_200", "volatility"),
    "volatility_change": ("volatility_change", "volatility"),
    "impulse_signed_atr": ("impulse_signed_atr", "candle"),
    "close_location_signed": ("close_location_signed", "candle"),
    "body_to_range": ("body_to_range", "candle"),
    "relative_volume": ("rvol_20", "participation"),
    "volume_percentile": ("volume_percentile_96", "participation"),
    "delta_flow": ("agg_delta_ratio", "flow"),
    "oi_change": ("oi_change_sum_open_interest", "positioning"),
    "basis": ("basis_pct", "positioning"),
    "funding_rate": ("funding_rate", "positioning"),
    "relative_strength": ("relative_strength_24", "cross_asset"),
    "relative_strength_z": ("relative_strength_z_96", "cross_asset"),
    "cross_sectional_rank": ("cross_sectional_rank_24", "cross_asset"),
}
# The original 1.25/1.50 screen is retained.  Higher weights are an explicit
# economic sensitivity audit only; they never change the frozen signal ledger
# or turn sizing uplift into independent alpha.
WEIGHTS = (1.25, 1.50, 1.75, 2.00)
MIN_TRAIN_SUPPORT = 12
COMPOSITES = (
    {
        "name": "range_mid_impulse_or_flow_high",
        "description": "range-position middle tertile and either high impulse or high positive flow",
        "conditions": (
            ("range_position", 2, "impulse_signed_atr", 3),
            ("range_position", 2, "delta_flow", 3),
        ),
        "mode": "any",
    },
    {
        "name": "range_mid_impulse_and_flow_high",
        "description": "range-position middle tertile with both high impulse and high positive flow",
        "conditions": (
            ("range_position", 2, "impulse_signed_atr", 3),
            ("range_position", 2, "delta_flow", 3),
        ),
        "mode": "all",
    },
    {
        "name": "range_mid_impulse_or_peer_mid",
        "description": "range-position middle tertile and either high impulse or middle cross-sectional rank",
        "conditions": (
            ("range_position", 2, "impulse_signed_atr", 3),
            ("range_position", 2, "cross_sectional_rank", 2),
        ),
        "mode": "any",
    },
)


def _event_features(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[tuple[str, int], dict[str, float | None]]:
    output: dict[tuple[str, int], dict[str, float | None]] = {}
    for row in rows:
        symbol = str(row["symbol"])
        index = int(row["signal_index"])
        frame = frames.get(symbol)
        if frame is None or index < 0 or index >= len(frame):
            continue
        source = frame.iloc[index]
        values: dict[str, float | None] = {}
        for feature, (column, _) in FEATURES.items():
            try:
                value = float(source.get(column))
            except (TypeError, ValueError):
                value = math.nan
            values[feature] = value if math.isfinite(value) else None
        output[_key(row)] = values
    return output


def _fit_bounds(rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, float | None]]) -> dict[str, dict[str, np.ndarray]]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    train_end = _ts(ordered[max(1, int(len(ordered) * 0.60) - 1)]["signal_time"])
    result: dict[str, dict[str, np.ndarray]] = {symbol: {} for symbol in SYMBOLS}
    for symbol in SYMBOLS:
        symbol_train = [row for row in ordered if str(row["symbol"]) == symbol and _ts(row["signal_time"]) <= train_end]
        for feature in FEATURES:
            vals = [features.get(_key(row), {}).get(feature) for row in symbol_train]
            vals = np.asarray([v for v in vals if v is not None and math.isfinite(float(v))], dtype=float)
            result[symbol][feature] = np.unique(np.nanquantile(vals, [1.0 / 3.0, 2.0 / 3.0])) if len(vals) else np.asarray([])
    return result


def _bucket(value: float | None, edges: np.ndarray) -> int | None:
    if value is None or len(edges) != 2 or not math.isfinite(float(value)):
        return None
    return int(np.digitize([float(value)], edges, right=True)[0]) + 1


def _cell_support(rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, float | None]], bounds: dict[str, dict[str, np.ndarray]], left: str, right: str, left_bucket: int, right_bucket: int) -> dict[tuple[str, int], bool]:
    out: dict[tuple[str, int], bool] = {}
    for row in rows:
        key = _key(row)
        symbol = str(row["symbol"])
        current = features.get(key, {})
        a = _bucket(current.get(left), bounds[symbol][left])
        b = _bucket(current.get(right), bounds[symbol][right])
        out[key] = a == left_bucket and b == right_bucket
    return out


def _train_count(support: dict[tuple[str, int], bool], event_times: dict[tuple[str, int], pd.Timestamp], tune_start: pd.Timestamp) -> int:
    return sum(bool(value) and event_times.get(key, pd.Timestamp.max.tz_localize("UTC")) < tune_start for key, value in support.items())


def _composite_support(
    rows: list[dict[str, Any]],
    features: dict[tuple[str, int], dict[str, float | None]],
    bounds: dict[str, dict[str, np.ndarray]],
    definition: dict[str, Any],
) -> dict[tuple[str, int], bool]:
    maps = [
        _cell_support(rows, features, bounds, left, right, left_bucket, right_bucket)
        for left, left_bucket, right, right_bucket in definition["conditions"]
    ]
    keys = {_key(row) for row in rows}
    if definition["mode"] == "all":
        return {key: all(mapping.get(key, False) for mapping in maps) for key in keys}
    return {key: any(mapping.get(key, False) for mapping in maps) for key in keys}


def _periods(rows: list[dict[str, Any]]) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    times = sorted(_ts(row["signal_time"]) for row in rows)
    return times[max(1, int(len(times) * 0.60))], times[max(2, int(len(times) * 0.80))], max(times) - pd.Timedelta(days=120)


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    core, core_diag = apply_window(raw_base, OVERLAY)
    core_stress, stress_diag = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda row: _ts(row["signal_time"]))
    core_stress.sort(key=lambda row: _ts(row["signal_time"]))
    frames = build_cross_asset_frames(SYMBOLS, timeframe="1h", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context")
    features = _event_features(core, frames)
    stress_features = _event_features(core_stress, frames)
    bounds = _fit_bounds(core, features)
    tune_start, lock_start, recent_start = _periods(core)
    baseline_rows = [{**row, "context_weight": 1.0, "context_supported": False} for row in core]
    baseline = _weighted_summary(baseline_rows)
    baseline_windows = _windows(baseline_rows, core)
    development_baseline_bps = float(
        baseline_windows["train"]["net_return_bps"] + baseline_windows["tune"]["net_return_bps"]
    )
    lockbox_baseline_bps = float(baseline_windows["lockbox"]["net_return_bps"])
    recent_baseline_bps = float(
        baseline_windows["recent_120d"]["net_return_bps"]
    )
    candidates: list[dict[str, Any]] = []
    names = list(FEATURES)
    event_times = {_key(row): _ts(row["signal_time"]) for row in core}
    for left, right in itertools.combinations(names, 2):
        if FEATURES[left][1] == FEATURES[right][1]:
            continue
        for left_bucket in (1, 2, 3):
            for right_bucket in (1, 2, 3):
                support = _cell_support(core, features, bounds, left, right, left_bucket, right_bucket)
                train_count = _train_count(support, event_times, tune_start)
                if train_count < MIN_TRAIN_SUPPORT:
                    continue
                for weight in WEIGHTS:
                    weighted = _weighted_rows(core, support, weight)
                    weighted_stress = _weighted_rows(core_stress, _cell_support(core_stress, stress_features, bounds, left, right, left_bucket, right_bucket), weight)
                    windows = _windows(weighted, core)
                    stress = _weighted_summary(weighted_stress)
                    dev_delta = float(
                        windows["train"]["net_return_bps"]
                        + windows["tune"]["net_return_bps"]
                        - development_baseline_bps
                    )
                    candidates.append({
                        "name": f"{left}_q{left_bucket}_{right}_q{right_bucket}_w{str(weight).replace('.', 'p')}",
                        "condition": {"left": left, "right": right, "left_bucket": left_bucket, "right_bucket": right_bucket},
                        "support_weight": float(weight),
                        "train_support": int(train_count),
                        "summary": windows,
                        "stress": stress,
                        "development_delta_bps": dev_delta,
                        "lockbox_delta_bps": float(windows["lockbox"]["net_return_bps"] - lockbox_baseline_bps),
                        "recent_delta_bps": float(windows["recent_120d"]["net_return_bps"] - recent_baseline_bps),
                        "supported_full": int(sum(bool(value) for value in support.values())),
                    })
    for definition in COMPOSITES:
        support = _composite_support(core, features, bounds, definition)
        train_count = _train_count(support, event_times, tune_start)
        if train_count < MIN_TRAIN_SUPPORT:
            continue
        stress_support = _composite_support(core_stress, stress_features, bounds, definition)
        for weight in WEIGHTS:
            weighted = _weighted_rows(core, support, weight)
            weighted_stress = _weighted_rows(core_stress, stress_support, weight)
            windows = _windows(weighted, core)
            stress = _weighted_summary(weighted_stress)
            candidates.append({
                "name": f"{definition['name']}_w{str(weight).replace('.', 'p')}",
                "condition": {"type": "composite", **definition},
                "support_weight": float(weight),
                "train_support": int(train_count),
                "summary": windows,
                "stress": stress,
                "development_delta_bps": float(windows["train"]["net_return_bps"] + windows["tune"]["net_return_bps"] - development_baseline_bps),
                "lockbox_delta_bps": float(windows["lockbox"]["net_return_bps"] - lockbox_baseline_bps),
                "recent_delta_bps": float(windows["recent_120d"]["net_return_bps"] - recent_baseline_bps),
                "supported_full": int(sum(bool(value) for value in support.values())),
            })
    candidates.sort(key=lambda item: (item["development_delta_bps"], item["summary"]["lockbox"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_broad_context_sizing_screen_v1",
        "report": "LONG_50K_BROAD_CONTEXT_SIZING_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "state_features": list(FEATURES)},
        "contract": {"core_frozen": True, "signal_entry_exit_unchanged": True, "weight_only": True, "weights": list(WEIGHTS), "quantiles_fit_on_train_only": True, "selection_split": {"train": 0.60, "tune": 0.20, "lockbox": 0.20}, "base_stress_separate": True, "short_research": "not_run"},
        "reference_core": {"summary": baseline, "stress": _weighted_summary([{**row, "context_weight": 1.0, "context_supported": False} for row in core_stress]), "accepted": len(core), "raw_input": len(raw_base), "skipped_by_loss_overlay": int(core_diag["skipped_trades"]), "stress_skipped_by_loss_overlay": int(stress_diag["skipped_trades"])},
        "feature_coverage": {"events": len(core), "events_with_features": len(features), "coverage_pct": float(100.0 * len(features) / len(core)) if core else 0.0},
        "candidate_count": len(candidates),
        "top_candidates": candidates[:100],
        "selection": {"rule": "rank by train+tune weighted net delta; lockbox is unseen and not used for selection", "development_top": candidates[0]["name"] if candidates else None, "development_top_lockbox_delta_bps": candidates[0]["lockbox_delta_bps"] if candidates else None},
        "decision": {"status": "RESEARCH_MORE", "core_69k_untouched": True, "only_long": True, "no_candidate_or_live_write": True},
        "bounds": {symbol: {feature: edges.tolist() for feature, edges in values.items()} for symbol, values in bounds.items()},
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
    print("LONG core", report["reference_core"]["summary"])
    for item in report["top_candidates"][:15]:
        s = item["summary"]
        print(item["name"], "support", item["supported_full"], "full", round(s["full"]["net_return_bps"], 2), "dev_delta", round(item["development_delta_bps"], 2), "lock_delta", round(item["lockbox_delta_bps"], 2), "recent_delta", round(item["recent_delta_bps"], 2), "stress", round(item["stress"]["net_return_bps"], 2))
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
