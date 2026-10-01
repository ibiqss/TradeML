# -*- coding: utf-8 -*-
"""Runtime aggTrade microstructure joins and incremental feature audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.microstructure import MICROSTRUCTURE_DIR, aggtrade_output_path, read_aggtrade_table
from data.historical_schema import normalize_timestamp_series


MICROSTRUCTURE_CONTEXT_COLUMNS = [
    "micro_agg_trade_count",
    "micro_agg_trade_volume",
    "micro_agg_trade_quote_volume",
    "micro_agg_taker_buy_volume",
    "micro_agg_taker_buy_quote_volume",
    "micro_agg_taker_sell_volume",
    "micro_agg_taker_sell_quote_volume",
    "micro_agg_delta_volume",
    "micro_agg_delta_quote_volume",
    "micro_agg_delta_ratio",
    "micro_large_trade_share_10k",
    "micro_large_trade_share_50k",
    "micro_large_delta_ratio_10k",
    "micro_large_delta_ratio_50k",
    "micro_max_trade_quote",
    "micro_avg_trade_quote",
    "micro_max_trade_quote_z_96",
    "micro_avg_trade_quote_z_96",
    "micro_large_flow_bucket",
    "micro_large_flow_context_ready",
    "microstructure_available",
    "microstructure_gap_flag",
    "microstructure_warning",
]


def _ensure_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = normalize_timestamp_series(out["timestamp"])
        out = out.set_index("timestamp")
    out.index = normalize_timestamp_series(pd.Series(out.index)).to_numpy()
    return out[~out.index.isna()].sort_index()


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    out = numerator.astype(float) / denominator.astype(float).replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def _rolling_z(series: pd.Series, window: int = 96, min_periods: int = 20) -> pd.Series:
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std().replace(0.0, np.nan)
    return (series - mean) / std


def _bucket_large_flow(value: float) -> str:
    if not np.isfinite(value):
        return "unknown"
    if value >= 0.35:
        return "large_buy_dominant"
    if value <= -0.35:
        return "large_sell_dominant"
    if value >= 0.12:
        return "large_buy_lean"
    if value <= -0.12:
        return "large_sell_lean"
    return "balanced"


def _missing_microstructure_columns(out: pd.DataFrame, warning: str) -> pd.DataFrame:
    for col in MICROSTRUCTURE_CONTEXT_COLUMNS:
        if col.endswith("_ready") or col in {"microstructure_available"}:
            out[col] = False
        elif col.endswith("_flag"):
            out[col] = True
        elif col in {"micro_large_flow_bucket", "microstructure_warning"}:
            out[col] = "unknown" if col == "micro_large_flow_bucket" else warning
        else:
            out[col] = np.nan
    return out


def add_microstructure_context(
    features: pd.DataFrame,
    *,
    symbol: str = "SOL",
    context_dir: str | Path = MICROSTRUCTURE_DIR,
) -> pd.DataFrame:
    """Append 1h aggTrade context without mutating the input frame."""

    out = _ensure_index(features)
    path = aggtrade_output_path(symbol, context_dir=context_dir)
    if not path.exists():
        return _missing_microstructure_columns(out, "MISSING_AGGTRADES_1H")

    micro = read_aggtrade_table(path, symbol=symbol)
    if micro.empty:
        return _missing_microstructure_columns(out, "EMPTY_AGGTRADES_1H")

    micro = _ensure_index(micro)
    micro = micro.rename(columns={col: f"micro_{col}" for col in micro.columns if col != "symbol"})
    micro["microstructure_context_timestamp"] = micro.index
    keep_cols = [col for col in micro.columns if col.startswith("micro_")] + ["microstructure_context_timestamp"]
    out = out.join(micro[keep_cols], how="left")
    available = out["micro_agg_trade_count"].notna()
    out["microstructure_available"] = available.fillna(False)
    out["microstructure_gap_flag"] = ~out["microstructure_available"]

    notional = pd.to_numeric(out["micro_agg_trade_quote_volume"], errors="coerce")
    out["micro_max_trade_quote"] = pd.to_numeric(out["micro_agg_max_trade_quote"], errors="coerce")
    out["micro_avg_trade_quote"] = pd.to_numeric(out["micro_agg_avg_trade_quote"], errors="coerce")
    out["micro_large_trade_share_10k"] = _safe_div(
        out["micro_agg_large_buy_quote_10k"] + out["micro_agg_large_sell_quote_10k"],
        notional,
    )
    out["micro_large_trade_share_50k"] = _safe_div(
        out["micro_agg_large_buy_quote_50k"] + out["micro_agg_large_sell_quote_50k"],
        notional,
    )
    out["micro_large_delta_ratio_10k"] = _safe_div(out["micro_agg_large_delta_quote_10k"], notional).clip(-1.0, 1.0)
    out["micro_large_delta_ratio_50k"] = _safe_div(out["micro_agg_large_delta_quote_50k"], notional).clip(-1.0, 1.0)
    out["micro_max_trade_quote_z_96"] = _rolling_z(out["micro_max_trade_quote"])
    out["micro_avg_trade_quote_z_96"] = _rolling_z(out["micro_avg_trade_quote"])
    out["micro_large_flow_bucket"] = [
        _bucket_large_flow(value) for value in out["micro_large_delta_ratio_10k"].astype(float)
    ]
    out["micro_large_flow_context_ready"] = (
        out["microstructure_available"]
        & out["micro_large_trade_share_10k"].notna()
        & out["micro_large_delta_ratio_10k"].notna()
    )
    out["microstructure_warning"] = np.where(out["microstructure_available"], "OK", "MICROSTRUCTURE_GAP")
    return out


def build_microstructure_readiness_report(
    features: pd.DataFrame,
    *,
    min_ready_ratio: float = 0.95,
) -> dict[str, Any]:
    missing = [col for col in MICROSTRUCTURE_CONTEXT_COLUMNS if col not in features.columns]
    numeric_cols = [col for col in MICROSTRUCTURE_CONTEXT_COLUMNS if col in features.columns and pd.api.types.is_numeric_dtype(features[col])]
    inf_values = int(np.isinf(features[numeric_cols].to_numpy(dtype=float)).sum()) if numeric_cols else 0
    ready_ratio = (
        float(features["microstructure_available"].mean())
        if "microstructure_available" in features.columns and len(features)
        else 0.0
    )
    large_ready_ratio = (
        float(features["micro_large_flow_context_ready"].mean())
        if "micro_large_flow_context_ready" in features.columns and len(features)
        else 0.0
    )
    warnings = sorted(set(features.get("microstructure_warning", pd.Series(dtype=object)).dropna().astype(str)))
    status = "PASS" if not missing and inf_values == 0 and ready_ratio >= float(min_ready_ratio) else "FAIL"
    return {
        "status": status,
        "rows": int(len(features)),
        "required_columns": len(MICROSTRUCTURE_CONTEXT_COLUMNS),
        "missing_features": missing,
        "infinite_values": inf_values,
        "ready_ratio": ready_ratio,
        "large_flow_ready_ratio": large_ready_ratio,
        "min_ready_ratio": float(min_ready_ratio),
        "warnings": warnings,
    }


def audit_microstructure_incremental_information(features: pd.DataFrame) -> dict[str, Any]:
    """Compare aggTrade aggregates against canonical kline microstructure."""

    frame = _ensure_index(features)
    pairs = {
        "volume_vs_agg_volume": ("volume", "micro_agg_trade_volume"),
        "quote_volume_vs_agg_quote": ("quote_volume", "micro_agg_trade_quote_volume"),
        "taker_buy_volume_vs_agg_buy": ("taker_buy_volume", "micro_agg_taker_buy_volume"),
        "num_trades_vs_agg_trade_count": ("num_trades", "micro_agg_trade_count"),
        "delta_ratio_vs_agg_delta_ratio": ("delta_ratio", "micro_agg_delta_ratio"),
    }
    correlations: dict[str, float | None] = {}
    for name, (left, right) in pairs.items():
        if left not in frame.columns or right not in frame.columns:
            correlations[name] = None
            continue
        subset = frame[[left, right]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(subset) <= 3:
            correlations[name] = None
            continue
        left_std = float(subset[left].std())
        right_std = float(subset[right].std())
        if left_std == 0.0 or right_std == 0.0:
            correlations[name] = 1.0 if np.allclose(subset[left], subset[right]) else None
            continue
        correlations[name] = float(subset[left].corr(subset[right]))

    incremental_candidates = [
        "micro_large_trade_share_10k",
        "micro_large_trade_share_50k",
        "micro_large_delta_ratio_10k",
        "micro_large_delta_ratio_50k",
        "micro_max_trade_quote_z_96",
        "micro_avg_trade_quote_z_96",
    ]
    candidate_stats: dict[str, dict[str, Any]] = {}
    for col in incremental_candidates:
        if col not in frame.columns:
            continue
        series = pd.to_numeric(frame[col], errors="coerce")
        candidate_stats[col] = {
            "coverage_ratio": float(series.notna().mean()) if len(series) else 0.0,
            "std": float(series.std()) if series.notna().any() else 0.0,
            "p95_abs": float(series.abs().quantile(0.95)) if series.notna().any() else 0.0,
        }

    redundant = [
        name
        for name, value in correlations.items()
        if value is not None and abs(float(value)) >= 0.98
    ]
    useful = [
        col
        for col, stats in candidate_stats.items()
        if stats["coverage_ratio"] >= 0.95 and stats["std"] > 0 and stats["p95_abs"] > 0
    ]
    decision = "MICROSTRUCTURE_ADDS_INFORMATION" if useful else "MOSTLY_REDUNDANT"
    return {
        "decision": decision,
        "redundant_pairs": redundant,
        "correlations": correlations,
        "incremental_candidate_stats": candidate_stats,
        "useful_incremental_features": useful,
    }
