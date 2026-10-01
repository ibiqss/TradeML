# -*- coding: utf-8 -*-
"""Immutable research-shadow bundle and backtest parity helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from analysis.strategy_factory.alpha_allocator import AllocatorConfig
from analysis.strategy_factory.alpha_families import DEFAULT_ALPHA_FAMILIES


FORBIDDEN_BUNDLE_PARTS = {
    "strategies/approved",
    "strategies/active",
    "strategy_candidate.json",
}


def build_shadow_bundle(
    *,
    symbols: Iterable[str] = ("BTC", "ETH", "SOL"),
    timeframes: Iterable[str] = ("1h", "5m"),
    blueprint_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Create a serializable research-only execution description."""

    family_ids = [family.family_id for family in DEFAULT_ALPHA_FAMILIES]
    return {
        "schema_version": "enhanced_trader_research_shadow_bundle_v1",
        "bundle_id": "enhanced_trader_research_shadow_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "immutable": True,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "real_orders": False,
        "symbols": [str(symbol).upper() for symbol in symbols],
        "timeframes": list(timeframes),
        "families": family_ids,
        "blueprint_ids": list(blueprint_ids or [f"enhanced_trader_{family}_v1" for family in family_ids]),
        "allocator": {
            "per_trade_risk_fraction": AllocatorConfig.per_trade_risk_fraction,
            "max_portfolio_risk_fraction": AllocatorConfig.max_portfolio_risk_fraction,
            "exchange_leverage": AllocatorConfig.exchange_leverage,
            "isolated_margin": AllocatorConfig.isolated_margin,
            "no_forced_trade": True,
            "same_symbol_opposing_block": True,
        },
        "shadow_gates": {
            "minimum_days": 21,
            "minimum_independent_decisions": 30,
            "timestamp_side_invalidation_parity_required": True,
        },
        "active_registry_mutation": False,
    }


def write_shadow_bundle(path: str | Path, bundle: dict[str, Any]) -> str:
    """Write only an explicitly requested research artifact."""

    target = Path(path)
    normalized = str(target).replace("\\", "/").lower()
    if any(part in normalized for part in FORBIDDEN_BUNDLE_PARTS):
        raise ValueError("shadow bundle cannot be written into an active/approved strategy path")
    if bundle.get("research_only") is not True or bundle.get("live_promotion") is not False:
        raise ValueError("shadow bundle must remain research-only")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(bundle, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(target)


def _invalidation_match(left: Any, right: Any, tolerance_pct: float) -> bool:
    try:
        left_value = float(left)
        right_value = float(right)
    except (TypeError, ValueError):
        return left is None or (pd.isna(left) and pd.isna(right))
    scale = max(abs(left_value), abs(right_value), 1.0)
    return abs(left_value - right_value) / scale <= tolerance_pct


def build_parity_report(
    backtest_decisions: pd.DataFrame,
    shadow_decisions: pd.DataFrame,
    *,
    invalidation_tolerance_pct: float = 1e-8,
) -> dict[str, Any]:
    """Compare the decision identity required for shadow/backtest parity."""

    keys = ["timestamp", "symbol", "timeframe", "family"]
    fields = ["side", "action", "invalidation_price"]
    def normalize(frame: pd.DataFrame, label: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        if not isinstance(frame, pd.DataFrame):
            return pd.DataFrame(columns=keys + fields), [{"side": label, "reason": "INPUT_NOT_DATAFRAME"}]
        out = frame.copy()
        if "timestamp" not in out.columns:
            out = out.reset_index(names="timestamp")
        errors: list[dict[str, Any]] = []
        for column in [*keys, *fields]:
            if column not in out.columns:
                errors.append({"side": label, "reason": "MISSING_REQUIRED_COLUMN", "column": column})
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
        if out["timestamp"].isna().any():
            errors.append({"side": label, "reason": "INVALID_TIMESTAMP", "count": int(out["timestamp"].isna().sum())})
        if any(column in out.columns and out[column].isna().any() for column in keys[1:]):
            errors.append({"side": label, "reason": "NULL_DECISION_KEY"})
        if all(column in out.columns for column in keys):
            duplicates = out.loc[out.duplicated(keys, keep=False), keys]
            if not duplicates.empty:
                errors.append({"side": label, "reason": "DUPLICATE_DECISION_KEY", "count": int(len(duplicates))})
        return out, errors

    left, left_errors = normalize(backtest_decisions, "backtest")
    right, right_errors = normalize(shadow_decisions, "shadow")
    input_errors = left_errors + right_errors
    for column in [*keys, *fields]:
        if column not in left.columns:
            left[column] = pd.NA
        if column not in right.columns:
            right[column] = pd.NA
    # Deduplication is only a recovery step after recording the input error;
    # it must never be allowed to turn conflicting rows into a parity PASS.
    left = left[keys + fields].drop_duplicates(keys).set_index(keys).sort_index()
    right = right[keys + fields].drop_duplicates(keys).set_index(keys).sort_index()
    union = left.index.union(right.index)
    mismatches: list[dict[str, Any]] = [
        {"reason": "INVALID_INPUT", "input_reason": error.get("reason"), **{key: value for key, value in error.items() if key != "reason"}}
        for error in input_errors
    ]
    for key in union:
        if key not in left.index or key not in right.index:
            mismatches.append({"key": list(key), "reason": "MISSING_ON_ONE_SIDE"})
            continue
        lrow, rrow = left.loc[key], right.loc[key]
        for field in ("side", "action"):
            if str(lrow[field]) != str(rrow[field]):
                mismatches.append({"key": list(key), "field": field, "backtest": lrow[field], "shadow": rrow[field]})
        if not _invalidation_match(lrow["invalidation_price"], rrow["invalidation_price"], invalidation_tolerance_pct):
            mismatches.append({"key": list(key), "field": "invalidation_price", "backtest": lrow["invalidation_price"], "shadow": rrow["invalidation_price"]})
    return {
        "schema_version": "enhanced_trader_shadow_backtest_parity_v1",
        "research_only": True,
        "live_promotion": False,
        "backtest_decision_count": int(len(left)),
        "shadow_decision_count": int(len(right)),
        "backtest_input_row_count": int(len(backtest_decisions)) if isinstance(backtest_decisions, pd.DataFrame) else None,
        "shadow_input_row_count": int(len(shadow_decisions)) if isinstance(shadow_decisions, pd.DataFrame) else None,
        "matched_key_count": int(len(left.index.intersection(right.index))),
        "mismatch_count": len(mismatches),
        "parity_pass": not mismatches,
        "mismatches": mismatches[:100],
        "comparison_fields": fields,
        "invalidation_tolerance_pct": invalidation_tolerance_pct,
    }
