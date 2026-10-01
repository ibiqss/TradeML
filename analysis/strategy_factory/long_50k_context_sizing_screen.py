# -*- coding: utf-8 -*-
"""Research-only soft context sizing screen for the frozen LONG core.

This module does not create a second signal.  It keeps every accepted trade
from the frozen 69k LONG core and only asks whether a small, pre-registered
context weight can allocate more notional to supportive states without
destroying the core edge.  All state buckets are fit on the first 60 percent
of the accepted LONG events per symbol.  No future path fields are used.

The result is a diagnostic screen, never a candidate/bundle/live config.
SHORT is deliberately out of scope.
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
from analysis.strategy_factory.alpha_features import build_cross_asset_frames  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _summary,
)
from analysis.strategy_factory.long_50k_entry_context_screen import OVERLAY  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    apply_window,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_sizing_screen_730d_20260830.json"
SYMBOLS = ("BTC", "ETH", "SOL")
FEATURE_COLUMNS = {
    "close_location_signed": "close_location_signed",
    "price_vs_ema200": "price_vs_ema_200_pct",
    "volatility_change": "volatility_change",
    "volume_percentile": "volume_percentile_96",
    "ema200_slope": "ema_200_slope_12_pct",
    "range_position": "range_position_20",
}

# These are the strongest portable LONG-side cells from the prior causal
# state map.  They are hypotheses, not full-sample-selected gates.
RULES = (
    {
        "name": "close_low_ema_mid",
        "description": "low close-location tertile with middle price-vs-EMA200 tertile",
        "cells": (("close_location_signed", 1), ("price_vs_ema200", 2)),
    },
    {
        "name": "vol_mid_volume_high",
        "description": "middle volatility-change tertile with high volume-percentile tertile",
        "cells": (("volatility_change", 2), ("volume_percentile", 3)),
    },
    {
        "name": "ema_mid_volume_high",
        "description": "middle EMA200-slope tertile with high volume-percentile tertile",
        "cells": (("ema200_slope", 2), ("volume_percentile", 3)),
    },
    {
        "name": "price_ema_mid_volume_high",
        "description": "middle price-vs-EMA200 tertile with high volume-percentile tertile",
        "cells": (("price_vs_ema200", 2), ("volume_percentile", 3)),
    },
    {
        "name": "range_high_volume_high",
        "description": "upper range-position tertile with high volume-percentile tertile",
        "cells": (("range_position", 3), ("volume_percentile", 3)),
    },
)
WEIGHTS = (1.10, 1.25, 1.50)


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["symbol"]), int(row["signal_index"])


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _event_features(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[tuple[str, int], dict[str, float | None]]:
    out: dict[tuple[str, int], dict[str, float | None]] = {}
    for row in rows:
        symbol = str(row["symbol"])
        frame = frames[symbol]
        index = int(row["signal_index"])
        if index < 0 or index >= len(frame):
            continue
        source = frame.iloc[index]
        values = {feature: _finite(source.get(column)) for feature, column in FEATURE_COLUMNS.items()}
        if all(value is None for value in values.values()):
            continue
        out[_key(row)] = values
    return out


def _bounds(features: dict[tuple[str, int], dict[str, float | None]], rows: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    train_count = max(1, int(len(ordered) * 0.60))
    train_keys = {_key(row) for row in ordered[:train_count]}
    result: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        result[symbol] = {}
        for feature in FEATURE_COLUMNS:
            values = [features.get((symbol, index), {}).get(feature) for _, index in train_keys if _ == symbol]
            finite = np.asarray([value for value in values if value is not None and math.isfinite(float(value))], dtype=float)
            result[symbol][feature] = np.unique(np.nanquantile(finite, [1.0 / 3.0, 2.0 / 3.0])) if len(finite) else np.asarray([])
    return result


def _bucket(value: float | None, edges: np.ndarray) -> int | None:
    if value is None or len(edges) != 2 or not math.isfinite(float(value)):
        return None
    return int(np.digitize([float(value)], edges, right=True)[0]) + 1


def _support_map(rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, float | None]], bounds: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[tuple[str, int], bool]]:
    result: dict[str, dict[tuple[str, int], bool]] = {rule["name"]: {} for rule in RULES}
    for row in rows:
        key = _key(row)
        symbol = str(row["symbol"])
        current = features.get(key, {})
        buckets = {feature: _bucket(current.get(feature), bounds[symbol][feature]) for feature in FEATURE_COLUMNS}
        for rule in RULES:
            result[rule["name"]][key] = all(buckets.get(feature) == wanted for feature, wanted in rule["cells"])
    return result


def _weighted_rows(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        copy = dict(row)
        multiplier = float(weight) if support.get(_key(row), False) else 1.0
        for field in ("gross_return_bps", "net_return_bps", "fees_bps", "slippage_bps", "stress_bps"):
            value = _finite(copy.get(field))
            if value is not None:
                copy[field] = value * multiplier
        copy["context_weight"] = multiplier
        copy["context_supported"] = bool(support.get(_key(row), False))
        output.append(copy)
    return output


def _weighted_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"trade_count": 0}
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    drawdown = float(np.max(peak - np.r_[0.0, equity])) if len(equity) else 0.0
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(winners)),
        "negative_trades": int(len(losers)),
        "net_return_bps": float(values.sum()),
        "gross_winner_bps": float(winners.sum()),
        "gross_loser_bps": float(losers.sum()),
        "loss_bps_abs": float(abs(losers.sum())),
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) and losers.sum() else None,
        "max_drawdown_bps": drawdown,
        "worst_loss_bps": float(values.min()) if len(values) else 0.0,
        "mean_return_bps": float(values.mean()),
        "mean_context_weight": float(np.mean([float(row.get("context_weight", 1.0)) for row in rows])),
        "supported_trade_count": int(sum(bool(row.get("context_supported")) for row in rows)),
    }


def _windows(rows: list[dict[str, Any]], core_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(core_rows, key=lambda row: _ts(row["signal_time"]))
    times = [_ts(row["signal_time"]) for row in ordered]
    if not times:
        return {"full": _weighted_summary(rows)}
    tune_start = times[max(1, int(len(times) * 0.60))]
    lock_start = times[max(2, int(len(times) * 0.80))]
    recent_start = max(times) - pd.Timedelta(days=120)
    def select(start: pd.Timestamp | None, end: pd.Timestamp | None) -> list[dict[str, Any]]:
        return [row for row in rows if (start is None or _ts(row["signal_time"]) >= start) and (end is None or _ts(row["signal_time"]) < end)]
    return {
        "full": _weighted_summary(rows),
        "train": _weighted_summary(select(None, tune_start)),
        "tune": _weighted_summary(select(tune_start, lock_start)),
        "lockbox": _weighted_summary(select(lock_start, None)),
        "recent_120d": _weighted_summary(select(recent_start, None)),
    }


def _diagnostics(core: list[dict[str, Any]], weighted: list[dict[str, Any]]) -> dict[str, Any]:
    core_by_key = {_key(row): row for row in core}
    weighted_by_key = {_key(row): row for row in weighted}
    supported = [row for row in weighted if row.get("context_supported")]
    return {
        "core_accepted_trades": len(core),
        "weighted_accepted_trades": len(weighted),
        "trade_count_unchanged": len(core) == len(weighted),
        "supported_trade_count": len(supported),
        "supported_fraction_pct": float(100.0 * len(supported) / len(core)) if core else 0.0,
        "net_delta_bps": float(_weighted_summary(weighted)["net_return_bps"] - _weighted_summary(core)["net_return_bps"]),
        "core_69k_untouched": True,
        "all_core_keys_present": set(core_by_key) == set(weighted_by_key),
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    core, core_diag = apply_window(raw_base, OVERLAY)
    core_stress, stress_diag = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda row: _ts(row["signal_time"]))
    core_stress.sort(key=lambda row: _ts(row["signal_time"]))
    frames = build_cross_asset_frames(SYMBOLS, timeframe="1h", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context")
    features = _event_features(core, frames)
    stress_features = _event_features(core_stress, frames)
    bounds = _bounds(features, core)
    supports = _support_map(core, features, bounds)
    stress_supports = _support_map(core_stress, stress_features, bounds)
    baseline = _weighted_summary([{**row, "context_weight": 1.0, "context_supported": False} for row in core])
    results: list[dict[str, Any]] = []
    for rule in RULES:
        for weight in WEIGHTS:
            name = f"{rule['name']}_support_weight_{str(weight).replace('.', 'p')}"
            weighted = _weighted_rows(core, supports[rule["name"]], weight)
            weighted_stress = _weighted_rows(core_stress, stress_supports[rule["name"]], weight)
            summary = _windows(weighted, core)
            stress = _weighted_summary(weighted_stress)
            results.append({
                "name": name,
                "rule": rule,
                "support_weight": float(weight),
                "summary": summary,
                "stress": stress,
                "diagnostics": _diagnostics(core, weighted),
                "stress_diagnostics": _diagnostics(core_stress, weighted_stress),
            })
    results.sort(key=lambda item: (item["summary"]["train"]["net_return_bps"] + item["summary"]["tune"]["net_return_bps"], item["summary"]["lockbox"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_context_sizing_screen_v1",
        "report": "LONG_50K_CONTEXT_SIZING_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "state_map": "one_hour_state_interaction_discovery_1h_730d_v5"},
        "contract": {
            "core_frozen": True,
            "signal_entry_exit_unchanged": True,
            "weight_only": True,
            "weights": list(WEIGHTS),
            "bucket_fit": "per_symbol tertiles on first 60% of accepted LONG events",
            "no_future_path_fields": True,
            "base_stress_separate": True,
            "short_research": "not_run",
        },
        "reference_core": {
            "summary": baseline,
            "stress": _weighted_summary([{**row, "context_weight": 1.0, "context_supported": False} for row in core_stress]),
            "accepted": len(core),
            "raw_input": len(raw_base),
            "skipped_by_loss_overlay": int(core_diag["skipped_trades"]),
            "stress_skipped_by_loss_overlay": int(stress_diag["skipped_trades"]),
        },
        "feature_coverage": {
            "core_events": len(core),
            "events_with_features": len(features),
            "coverage_pct": float(100.0 * len(features) / len(core)) if core else 0.0,
            "features": list(FEATURE_COLUMNS),
        },
        "bounds": {symbol: {feature: edges.tolist() for feature, edges in values.items()} for symbol, values in bounds.items()},
        "results": results,
        "decision": {
            "status": "RESEARCH_MORE",
            "rule": "No weight is promoted from this screen; require holdout, stress, concentration, risk-budget and independent control review.",
            "core_69k_untouched": True,
            "only_long": True,
        },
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
    for item in report["results"][:15]:
        full = item["summary"]["full"]
        lock = item["summary"]["lockbox"]
        print(item["name"], "n", full["trade_count"], "full", round(full["net_return_bps"], 2), "delta", round(item["diagnostics"]["net_delta_bps"], 2), "lock", round(lock["net_return_bps"], 2), "stress", round(item["stress"]["net_return_bps"], 2), "supported", full["supported_trade_count"])
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
