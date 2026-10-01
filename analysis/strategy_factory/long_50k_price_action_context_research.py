# -*- coding: utf-8 -*-
"""Deep causal price-action/context study for the frozen 69k LONG alpha.

This module is research-only.  It does not change the signal, entry, exit,
overlay, candidate registry, shadow bundle, or live configuration.  The goal
is to explain *how* a trade moved after the existing alpha entry, not merely
to sort trades by final PnL.  All signal/entry descriptors use information
available at that closed candle; path descriptors are marked as diagnostics
and are never used as live features.

The report is intentionally descriptive before prescriptive.  It records
price-action phases (early upside/downside, range location, sweeps/reclaims,
trend and volatility), flow/OI/funding context, peer-market alignment, and
the winner/loser path split.  A strategy is not produced from a single table.
Any follow-up rule must be written as a complete blueprint and re-tested on
the untouched lockbox and stress ledger.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_price_action_context_research_730d_20260829.json"
CSV_DEFAULT = ROOT / "analysis/reports/long_50k_price_action_context_trades_730d_20260829.csv"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
REFERENCE_REPORT = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"


SNAPSHOT_FEATURES: tuple[tuple[str, str], ...] = (
    # Price action and location.
    ("ret_1_bps", "1-bar return"),
    ("ret_3_bps", "3-bar return"),
    ("ret_6_bps", "6-bar return"),
    ("ret_12_bps", "12-bar return"),
    ("ret_24_bps", "24-bar return"),
    ("range_pos_20", "prior 20-bar range position"),
    ("range_pos_48", "prior 48-bar range position"),
    ("range_pos_96", "prior 96-bar range position"),
    ("body_signed_bps", "signed candle body"),
    ("body_to_range", "body/range"),
    ("upper_wick_to_range", "upper wick/range"),
    ("lower_wick_to_range", "lower wick/range"),
    ("close_location", "close location"),
    ("range_expansion", "range expansion"),
    ("shock_ratio", "shock ratio"),
    ("atr_rank_240", "ATR percentile"),
    ("compression_ratio96", "96-bar compression ratio"),
    ("ema24_gap_bps", "EMA24 gap"),
    ("ema96_gap_bps", "EMA96 gap"),
    ("ema24_slope12_bps", "EMA24 12-bar slope"),
    # Flow and derivatives.
    ("flow_delta", "flow delta"),
    ("delta_ratio", "delta ratio"),
    ("flow_z48", "flow z-score"),
    ("oi_pct_6", "6-bar OI change"),
    ("oi_pct_24", "24-bar OI change"),
    ("funding_z_48", "funding z-score"),
    ("rvol20", "relative volume"),
    ("large_delta_ratio_10k", "large-trade delta ratio 10k"),
    # Cross-market context.
    ("peer_basket_return_24", "BTC/ETH/SOL peer basket 24-bar return"),
    ("relative_strength_24", "relative strength versus peer basket"),
    ("efficiency_96", "96-bar directional efficiency"),
)


def _num(values: Any) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _safe_div(left: pd.Series, right: pd.Series) -> pd.Series:
    right = right.replace(0.0, np.nan)
    return left / right


def _prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Add causal price-action descriptors to the already joined context frame."""

    out = frame.copy()
    for column in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "range",
        "rvol20",
        "delta_ratio",
        "flow_delta",
        "oi_pct_6",
        "oi_pct_24",
        "funding_z_48",
        "atr_rank_240",
        "shock_ratio",
        "compression_ratio96",
        "peer_basket_return_24",
        "relative_strength_24",
        "efficiency_96",
        "large_delta_ratio_10k",
    ):
        if column in out.columns:
            out[column] = _num(out[column])

    open_price = _num(out["open"])
    high = _num(out["high"])
    low = _num(out["low"])
    close = _num(out["close"])
    candle_range = (high - low).replace(0.0, np.nan)
    prior_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prior_close).abs(), (low - prior_close).abs()], axis=1
    ).max(axis=1)
    atr = _num(out.get("atr14", pd.Series(np.nan, index=out.index)))
    atr = atr.where(atr.notna(), true_range.rolling(14, min_periods=5).mean())
    out["range"] = _num(out.get("range", high - low)).where(_num(out.get("range", high - low)).notna(), high - low)

    for bars in (1, 3, 6, 12, 24, 48):
        out[f"ret_{bars}_bps"] = (close / close.shift(bars) - 1.0) * 10000.0
    out["body_signed_bps"] = _safe_div(close - open_price, open_price) * 10000.0
    out["body_to_range"] = _safe_div((close - open_price).abs(), candle_range).clip(0.0, 1.0)
    out["upper_wick_to_range"] = _safe_div(high - pd.concat([open_price, close], axis=1).max(axis=1), candle_range).clip(0.0, 1.0)
    out["lower_wick_to_range"] = _safe_div(pd.concat([open_price, close], axis=1).min(axis=1) - low, candle_range).clip(0.0, 1.0)
    out["close_location"] = _safe_div(close - low, candle_range).clip(0.0, 1.0)
    out["range_expansion"] = _safe_div(out["range"], out["range"].rolling(20, min_periods=10).mean())

    for bars in (20, 48, 96):
        prior_high = high.shift(1).rolling(bars, min_periods=max(10, bars // 2)).max()
        prior_low = low.shift(1).rolling(bars, min_periods=max(10, bars // 2)).min()
        out[f"range_pos_{bars}"] = _safe_div(close - prior_low, prior_high - prior_low).clip(0.0, 1.0)
        out[f"sweep_low_{bars}"] = (low < prior_low).fillna(False)
        out[f"reclaim_low_{bars}"] = (low < prior_low) & (close > prior_low)
        out[f"sweep_high_{bars}"] = (high > prior_high).fillna(False)
        out[f"reject_high_{bars}"] = (high > prior_high) & (close < prior_high)

    ema24 = close.ewm(span=24, adjust=False, min_periods=24).mean()
    ema96 = close.ewm(span=96, adjust=False, min_periods=96).mean()
    out["ema24_gap_bps"] = _safe_div(close - ema24, ema24) * 10000.0
    out["ema96_gap_bps"] = _safe_div(close - ema96, ema96) * 10000.0
    out["ema24_slope12_bps"] = _safe_div(ema24 - ema24.shift(12), ema24.shift(12)) * 10000.0
    out["atr_pct"] = _safe_div(atr, close)
    out["atr_rank_240"] = _num(out.get("atr_rank_240", pd.Series(np.nan, index=out.index)))
    out["volume_rvol20"] = _safe_div(_num(out.get("volume", pd.Series(np.nan, index=out.index))), _num(out.get("volume", pd.Series(np.nan, index=out.index))).rolling(20, min_periods=10).mean())
    out["rvol20"] = _num(out.get("rvol20", out["volume_rvol20"])).where(_num(out.get("rvol20", out["volume_rvol20"])).notna(), out["volume_rvol20"])
    out["trend_state"] = "range"
    out.loc[(ema24 > ema96) & (out["ema24_slope12_bps"] > 0), "trend_state"] = "uptrend"
    out.loc[(ema24 < ema96) & (out["ema24_slope12_bps"] < 0), "trend_state"] = "downtrend"
    out["volatility_state"] = "normal"
    out.loc[(_num(out["atr_rank_240"]) >= 0.70) | (_num(out.get("shock_ratio", pd.Series(np.nan, index=out.index))) >= 1.20), "volatility_state"] = "high"
    out.loc[(_num(out["atr_rank_240"]) >= 0.90) | (_num(out.get("shock_ratio", pd.Series(np.nan, index=out.index))) >= 1.80), "volatility_state"] = "extreme"
    return out.replace([np.inf, -np.inf], np.nan)


def _value(frame: pd.DataFrame, name: str, index: int) -> float | None:
    if name not in frame.columns or index < 0 or index >= len(frame):
        return None
    value = frame.iloc[index][name]
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _snapshot(row: dict[str, Any], frame: pd.DataFrame, index: int, prefix: str, out: dict[str, Any]) -> None:
    for name, _label in SNAPSHOT_FEATURES:
        out[f"{prefix}_{name}"] = _value(frame, name, index)
    for name in ("trend_state", "volatility_state", "session", "hour"):
        if name in frame.columns and 0 <= index < len(frame):
            value = frame.iloc[index][name]
            out[f"{prefix}_{name}"] = None if pd.isna(value) else str(value)
    for name in (
        "sweep_low_20",
        "reclaim_low_20",
        "sweep_high_20",
        "reject_high_20",
        "sweep_low_48",
        "reclaim_low_48",
        "sweep_high_48",
        "reject_high_48",
    ):
        out[f"{prefix}_{name}"] = bool(frame.iloc[index][name]) if name in frame.columns and 0 <= index < len(frame) else None


def _path_class(mfe_time: int | None, mae_time: int | None, exit_ret: float, max_mfe: float, max_mae: float) -> str:
    if mfe_time is None or mae_time is None:
        return "insufficient_path"
    if mfe_time <= 12 and exit_ret < 0.0 and max_mfe > 0.0:
        return "early_upside_late_failure"
    if mae_time <= 12 and exit_ret > 0.0 and max_mae < 0.0:
        return "early_downside_late_strength"
    if mfe_time >= 24 and exit_ret > 0.0:
        return "late_continuation_winner"
    if max_mfe >= 200.0 and exit_ret < 0.0:
        return "profitable_then_failed"
    if max_mae <= -200.0 and exit_ret > 0.0:
        return "deep_dip_recovery"
    if exit_ret > 0.0:
        return "other_winner_path"
    return "other_loser_path"


def _trade_record(row: dict[str, Any], frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    symbol = str(row["symbol"])
    frame = frames[symbol]
    entry = int(row["entry_index"])
    signal = int(row["signal_index"])
    exit_index = int(row["exit_index"])
    last = min(exit_index, len(frame) - 1)
    first = max(0, min(entry, last))
    path = frame.iloc[first : last + 1]
    entry_price = float(row["entry_price"])
    high_ret = ((path["high"].to_numpy(dtype=float) / entry_price) - 1.0) * 10000.0
    low_ret = ((path["low"].to_numpy(dtype=float) / entry_price) - 1.0) * 10000.0
    close_ret = ((path["close"].to_numpy(dtype=float) / entry_price) - 1.0) * 10000.0
    finite_high = np.where(np.isfinite(high_ret), high_ret, -np.inf)
    finite_low = np.where(np.isfinite(low_ret), low_ret, np.inf)
    mfe_pos = int(np.argmax(finite_high)) if len(finite_high) else 0
    mae_pos = int(np.argmin(finite_low)) if len(finite_low) else 0
    mfe = float(finite_high[mfe_pos]) if len(finite_high) and np.isfinite(finite_high[mfe_pos]) else None
    mae = float(finite_low[mae_pos]) if len(finite_low) and np.isfinite(finite_low[mae_pos]) else None
    exit_ret = float(close_ret[-1]) if len(close_ret) and np.isfinite(close_ret[-1]) else float(row.get("gross_return_bps", 0.0))
    running_high = np.maximum.accumulate(np.nan_to_num(finite_high, nan=-np.inf)) if len(finite_high) else np.asarray([])
    high_updates = np.r_[True, np.diff(running_high) > 1e-12] if len(running_high) else np.asarray([], dtype=bool)
    high_positions = np.flatnonzero(high_updates)
    bars_since_high = int(len(running_high) - 1 - high_positions[-1]) if len(high_positions) else None

    out: dict[str, Any] = {
        "trade_key": f"{symbol}:{int(row['signal_index'])}",
        "symbol": symbol,
        "side": str(row.get("side", "LONG")),
        "signal_time": str(row["signal_time"]),
        "entry_time": str(row["entry_time"]),
        "exit_time": str(row["exit_time"]),
        "signal_index": signal,
        "entry_index": entry,
        "exit_index": exit_index,
        "bars_held": int(row.get("bars_held", exit_index - entry + 1)),
        "entry_price": entry_price,
        "gross_return_bps": float(row.get("gross_return_bps", 0.0)),
        "net_return_bps": float(row.get("net_return_bps", 0.0)),
        "fees_bps": float(row.get("fees_bps", 0.0)),
        "slippage_bps": float(row.get("slippage_bps", 0.0)),
        "label": "WIN" if float(row.get("net_return_bps", 0.0)) > 0.0 else "LOSS",
        "deep_loss": bool(float(row.get("net_return_bps", 0.0)) <= -300.0),
        "mfe_path_bps": mfe,
        "mae_path_bps": mae,
        "time_to_mfe_bars": int(mfe_pos + 1) if mfe is not None else None,
        "time_to_mae_bars": int(mae_pos + 1) if mae is not None else None,
        "bars_since_high_at_exit": bars_since_high,
        "giveback_to_exit_bps": float(mfe - exit_ret) if mfe is not None else None,
        "close_ret_0_6_bps": float(close_ret[min(5, len(close_ret) - 1)]) if len(close_ret) else None,
        "close_ret_0_12_bps": float(close_ret[min(11, len(close_ret) - 1)]) if len(close_ret) else None,
        "close_ret_0_24_bps": float(close_ret[min(23, len(close_ret) - 1)]) if len(close_ret) else None,
        "close_ret_0_36_bps": float(close_ret[min(35, len(close_ret) - 1)]) if len(close_ret) else None,
        "mfe_0_6_bps": float(np.nanmax(finite_high[:6])) if len(finite_high[:6]) else None,
        "mfe_0_12_bps": float(np.nanmax(finite_high[:12])) if len(finite_high[:12]) else None,
        "mfe_13_24_bps": float(np.nanmax(finite_high[12:24])) if len(finite_high[12:24]) else None,
        "mfe_25_48_bps": float(np.nanmax(finite_high[24:48])) if len(finite_high[24:48]) else None,
        "mae_0_6_bps": float(np.nanmin(finite_low[:6])) if len(finite_low[:6]) else None,
        "mae_0_12_bps": float(np.nanmin(finite_low[:12])) if len(finite_low[:12]) else None,
        "mae_13_24_bps": float(np.nanmin(finite_low[12:24])) if len(finite_low[12:24]) else None,
        "mae_25_48_bps": float(np.nanmin(finite_low[24:48])) if len(finite_low[24:48]) else None,
        "positive_close_fraction": float(np.mean(np.diff(np.r_[entry_price, path["close"].to_numpy(dtype=float)]) > 0.0)) if len(path) else None,
    }
    out["path_class"] = _path_class(out["time_to_mfe_bars"], out["time_to_mae_bars"], exit_ret, mfe or 0.0, mae or 0.0)
    # Causal state at each checkpoint.  These values use only candles through
    # that checkpoint; the eventual label remains a diagnostic outcome.
    for age in (6, 12, 18, 24, 36, 48):
        count = min(age, len(finite_high))
        if count <= 0:
            continue
        h = finite_high[:count]
        l = finite_low[:count]
        c = close_ret[:count]
        running = np.maximum.accumulate(h)
        updates = np.r_[True, np.diff(running) > 1e-12] if len(running) else np.asarray([], dtype=bool)
        positions = np.flatnonzero(updates)
        out[f"bar{age}_mfe_bps"] = float(np.nanmax(h)) if np.isfinite(h).any() else None
        out[f"bar{age}_mae_bps"] = float(np.nanmin(l)) if np.isfinite(l).any() else None
        out[f"bar{age}_close_ret_bps"] = float(c[-1]) if len(c) and np.isfinite(c[-1]) else None
        out[f"bar{age}_bars_since_high"] = int(count - 1 - positions[-1]) if len(positions) else None
        out[f"bar{age}_new_high_count"] = int(len(positions))
        out[f"bar{age}_up_close_fraction"] = float(np.mean(np.diff(np.r_[entry_price, path["close"].to_numpy(dtype=float)[:count]]) > 0.0))
        out[f"bar{age}_flow_mean"] = float(pd.to_numeric(path["flow_delta"].iloc[:count], errors="coerce").mean()) if "flow_delta" in path else None
        out[f"bar{age}_delta_mean"] = float(pd.to_numeric(path["delta_ratio"].iloc[:count], errors="coerce").mean()) if "delta_ratio" in path else None
    _snapshot(row, frame, signal, "signal", out)
    _snapshot(row, frame, entry, "entry", out)
    # The phase snapshots are descriptive only: they make it possible to see
    # whether the market state deteriorated or improved after entry.
    for age in (6, 12, 24, 36, 48):
        index = entry + age - 1
        if index <= last:
            _snapshot(row, frame, index, f"bar{age}", out)
    return out


def _summary_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    positives = values[values > 0.0]
    negatives = values[values < 0.0]
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(positives)),
        "negative_trades": int(len(negatives)),
        "win_rate_pct": float((values > 0.0).mean() * 100.0) if len(values) else None,
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "gross_winner_bps": float(positives.sum()) if len(positives) else 0.0,
        "gross_loser_bps": float(negatives.sum()) if len(negatives) else 0.0,
        "mean_return_bps": float(values.mean()) if len(values) else None,
        "median_return_bps": float(np.median(values)) if len(values) else None,
        "profit_factor": float(positives.sum() / abs(negatives.sum())) if len(negatives) else None,
        "worst_loss_bps": float(values.min()) if len(values) else None,
    }


def _group_table(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        value = row.get(key)
        bucket = "missing" if value is None or (isinstance(value, float) and not math.isfinite(value)) else str(value)
        groups.setdefault(bucket, []).append(row)
    return [{"group": group, **_summary_rows(items)} for group, items in sorted(groups.items(), key=lambda pair: pair[0])]


def _phase_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    phases = (
        ("0_6", "close_ret_0_6_bps", "mfe_0_6_bps", "mae_0_6_bps"),
        ("0_12", "close_ret_0_12_bps", "mfe_0_12_bps", "mae_0_12_bps"),
        ("0_24", "close_ret_0_24_bps", "mfe_0_12_bps", "mae_0_12_bps"),
        ("0_36", "close_ret_0_36_bps", "mfe_0_12_bps", "mae_0_12_bps"),
        ("exit", "net_return_bps", "mfe_path_bps", "mae_path_bps"),
    )
    output: list[dict[str, Any]] = []
    for label, close_key, mfe_key, mae_key in phases:
        for group_name, selected in (("ALL", rows), ("WIN", [r for r in rows if r["label"] == "WIN"]), ("LOSS", [r for r in rows if r["label"] == "LOSS"])):
            def med(key: str) -> float | None:
                vals = pd.to_numeric(pd.Series([r.get(key) for r in selected]), errors="coerce").dropna()
                return float(vals.median()) if len(vals) else None
            output.append({"phase": label, "group": group_name, "median_close_or_net_bps": med(close_key), "median_mfe_bps": med(mfe_key), "median_mae_bps": med(mae_key), "count": len(selected)})
    return output


def _auc_winner_greater(values: pd.Series, labels: pd.Series) -> float | None:
    data = pd.DataFrame({"value": _num(values), "label": labels}).dropna()
    wins = data.loc[data["label"] == "WIN", "value"]
    losses = data.loc[data["label"] == "LOSS", "value"]
    if wins.empty or losses.empty:
        return None
    # Rank-sum AUC, with ties counting as half a win.  This is descriptive,
    # not a threshold-selection procedure.
    ranked = data["value"].rank(method="average")
    rank_sum = float(ranked[data["label"] == "WIN"].sum())
    auc = (rank_sum - len(wins) * (len(wins) + 1) / 2.0) / (len(wins) * len(losses))
    return float(auc)


def _feature_separation(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    labels = frame["label"]
    output: list[dict[str, Any]] = []
    for prefix, prefix_label in (("signal", "signal candle"), ("entry", "entry candle")):
        for name, label in SNAPSHOT_FEATURES:
            key = f"{prefix}_{name}"
            if key not in frame.columns:
                continue
            wins = _num(frame.loc[labels == "WIN", key]).dropna()
            losses = _num(frame.loc[labels == "LOSS", key]).dropna()
            if wins.empty or losses.empty:
                continue
            output.append({
                "feature": key,
                "description": f"{prefix_label}: {label}",
                "winner_count": int(len(wins)),
                "loser_count": int(len(losses)),
                "winner_median": float(wins.median()),
                "loser_median": float(losses.median()),
                "median_delta_winner_minus_loser": float(wins.median() - losses.median()),
                "winner_mean": float(wins.mean()),
                "loser_mean": float(losses.mean()),
                "auc_winner_greater": _auc_winner_greater(frame[key], labels),
                "missing_rate_pct": float(_num(frame[key]).isna().mean() * 100.0),
            })
    output.sort(key=lambda item: abs(float(item["auc_winner_greater"] or 0.5) - 0.5), reverse=True)
    return output


def _market_quadrants(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in rows:
        value = dict(row)
        loc = row.get("entry_range_pos_48")
        flow = row.get("entry_flow_delta")
        oi = row.get("entry_oi_pct_6")
        value["price_location_bucket"] = "low" if loc is not None and loc <= 0.33 else "high" if loc is not None and loc >= 0.67 else "middle" if loc is not None else "missing"
        value["flow_bucket"] = "sell" if flow is not None and flow <= -0.05 else "buy" if flow is not None and flow >= 0.05 else "balanced" if flow is not None else "missing"
        value["oi_bucket"] = "falling" if oi is not None and oi <= -0.01 else "rising" if oi is not None and oi >= 0.01 else "flat" if oi is not None else "missing"
        value["pa_bucket"] = (
            "sweep_reclaim" if bool(row.get("entry_reclaim_low_20")) or bool(row.get("entry_reclaim_low_48"))
            else "failed_upper" if bool(row.get("entry_reject_high_20")) or bool(row.get("entry_reject_high_48"))
            else "strong_body" if (row.get("entry_body_signed_bps") or 0.0) > 50.0 and (row.get("entry_body_to_range") or 0.0) >= 0.50
            else "inside_range"
        )
        value["context_bucket"] = (
            "peer_tailwind" if (row.get("entry_peer_basket_return_24") or 0.0) > 0.0 and (row.get("entry_relative_strength_24") or 0.0) >= -0.005
            else "peer_headwind" if (row.get("entry_peer_basket_return_24") or 0.0) < 0.0
            else "mixed"
        )
        enriched.append(value)
    tables: list[dict[str, Any]] = []
    for key in ("price_location_bucket", "flow_bucket", "oi_bucket", "pa_bucket", "context_bucket", "entry_trend_state", "entry_volatility_state", "path_class"):
        table = _group_table(enriched, key)
        for item in table:
            item["dimension"] = key
        tables.extend(table)
    return tables


def _period_splits(rows: list[dict[str, Any]], boundaries: dict[str, pd.Timestamp]) -> dict[str, dict[str, Any]]:
    def select(start: pd.Timestamp | None, end: pd.Timestamp | None) -> list[dict[str, Any]]:
        return [r for r in rows if (start is None or pd.Timestamp(r["signal_time"]) >= start) and (end is None or pd.Timestamp(r["signal_time"]) < end)]
    return {
        "train_60pct": _summary_rows(select(None, boundaries["tune_start"])),
        "tune_20pct": _summary_rows(select(boundaries["tune_start"], boundaries["lock_start"])),
        "lockbox_20pct": _summary_rows(select(boundaries["lock_start"], None)),
        "recent_120d": _summary_rows(select(boundaries["recent_start"], None)),
    }


def _age_state_separation(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare causal state at each age, with eventual outcome only as a label."""

    output: list[dict[str, Any]] = []
    for age in (6, 12, 18, 24, 36, 48):
        for key, description in (
            (f"bar{age}_close_ret_bps", "close return from entry"),
            (f"bar{age}_mfe_bps", "MFE accumulated so far"),
            (f"bar{age}_mae_bps", "MAE accumulated so far"),
            (f"bar{age}_bars_since_high", "bars since high"),
            (f"bar{age}_new_high_count", "running-high update count"),
            (f"bar{age}_up_close_fraction", "fraction of up closes"),
            (f"bar{age}_flow_mean", "mean flow through age"),
            (f"bar{age}_delta_mean", "mean delta through age"),
        ):
            values = pd.DataFrame(rows)
            if key not in values.columns:
                continue
            win = _num(values.loc[values["label"] == "WIN", key]).dropna()
            loss = _num(values.loc[values["label"] == "LOSS", key]).dropna()
            if win.empty or loss.empty:
                continue
            output.append({
                "age": age,
                "state": key,
                "description": description,
                "winner_count": int(len(win)),
                "loser_count": int(len(loss)),
                "winner_median": float(win.median()),
                "loser_median": float(loss.median()),
                "median_delta_winner_minus_loser": float(win.median() - loss.median()),
                "winner_mean": float(win.mean()),
                "loser_mean": float(loss.mean()),
                "auc_winner_greater": _auc_winner_greater(values[key], values["label"]),
            })
    return output


def _causal_state_buckets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Report non-optimized, interpretable state buckets at each checkpoint."""

    output: list[dict[str, Any]] = []
    for age in (6, 12, 18, 24):
        frame = pd.DataFrame(rows).copy()
        close = _num(frame.get(f"bar{age}_close_ret_bps"))
        mfe = _num(frame.get(f"bar{age}_mfe_bps"))
        mae = _num(frame.get(f"bar{age}_mae_bps"))
        stale = _num(frame.get(f"bar{age}_bars_since_high"))
        if close is None or mfe is None or mae is None or stale is None:
            continue
        frame["bucket"] = "neutral"
        # These are pre-registered qualitative buckets, not a fitted model.
        frame.loc[(mfe >= 100.0) & (close < 0.0), "bucket"] = "early_dip_after_upside"
        frame.loc[(mfe >= 100.0) & (close > 0.0) & (stale >= 6.0), "bucket"] = "upside_stale_failure_risk"
        frame.loc[(mae <= -75.0) & (close > 0.0), "bucket"] = "recovery_after_weakness"
        frame.loc[(close < 0.0) & (stale >= 6.0), "bucket"] = "negative_stale"
        for bucket, group in frame.groupby("bucket", dropna=False):
            items = group.to_dict("records")
            output.append({"age": age, "bucket": str(bucket), **_summary_rows(items), "count": len(items)})
    return output


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, csv_path: Path = CSV_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    base, base_diag = apply_window(raw_base, OVERLAY)
    stress_base, stress_diag = apply_window(raw_stress, OVERLAY)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    raw_frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prepare_frame(frame) for symbol, frame in raw_frames.items()}
    rows = [_trade_record(row, frames) for row in base]
    rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    if not rows:
        raise ValueError("69k baseline produced no accepted trades")

    times = [pd.Timestamp(row["signal_time"]) for row in rows]
    boundaries = {
        "tune_start": times[max(1, int(len(times) * 0.60))],
        "lock_start": times[max(2, int(len(times) * 0.80))],
        "recent_start": max(times) - pd.Timedelta(days=120),
    }
    by_symbol = [{"symbol": symbol, **_summary_rows([r for r in rows if r["symbol"] == symbol])} for symbol in sorted({r["symbol"] for r in rows})]
    by_label = [{"label": label, **_summary_rows([r for r in rows if r["label"] == label])} for label in ("WIN", "LOSS")]
    deep = [r for r in rows if r["deep_loss"]]
    path_table = _group_table(rows, "path_class")
    for item in path_table:
        item["group_key"] = "path_class"
    report: dict[str, Any] = {
        "schema_version": "long_50k_price_action_context_research_v1",
        "report": "LONG_50K_PRICE_ACTION_CONTEXT_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": EXTENSION_MIX,
            "reference_report": REFERENCE_REPORT,
            "accepted_overlay": OVERLAY.__dict__,
        },
        "reference_baseline": {
            "base": _summary(base),
            "stress": _summary(stress_base),
            "raw_input_trades": len(raw_base),
            "accepted_trades": len(base),
            "skipped_trades": base_diag["skipped_trades"],
            "stress_skipped_trades": stress_diag["skipped_trades"],
        },
        "execution_contract": {
            "signal_and_entry_unchanged": True,
            "closed_candle_features_only": True,
            "entry_fill": "next open as recorded by the 69k reference",
            "exit_unchanged": True,
            "path_fields_are_diagnostic_only": True,
            "split": "60% train / 20% tune / 20% untouched lockbox; descriptive tables do not tune thresholds",
        },
        "period_splits": _period_splits(rows, boundaries),
        "trade_path_summary": {
            "all": _summary_rows(rows),
            "winners": _summary_rows([r for r in rows if r["label"] == "WIN"]),
            "losers": _summary_rows([r for r in rows if r["label"] == "LOSS"]),
            "deep_losses": _summary_rows(deep),
            "winner_loss_path_ratio": {
                "winner_count": int(sum(r["label"] == "WIN" for r in rows)),
                "loser_count": int(sum(r["label"] == "LOSS" for r in rows)),
                "deep_loss_count": len(deep),
            },
        },
        "price_action_phase_table": _phase_table(rows),
        "age_state_separation": _age_state_separation(rows),
        "causal_state_buckets": _causal_state_buckets(rows),
        "by_symbol": by_symbol,
        "by_label": by_label,
        "path_class_table": path_table,
        "market_context_quadrants": _market_quadrants(rows),
        "feature_separation_descriptive": _feature_separation(rows),
        "signal_entry_feature_list": [{"name": name, "description": label} for name, label in SNAPSHOT_FEATURES],
        "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "interpretation": {
            "purpose": "Locate the causal price-action/context split between winners and losers before writing a new exit or entry rule.",
            "status": "RESEARCH_MORE",
            "promotion_decision": "No strategy or shadow bundle is created by this report.",
            "guardrails": [
                "Do not use time_to_mfe, time_to_mae, final path class, or any future path field as a live input.",
                "Use signal/entry snapshots only for any follow-up rule; retest on the untouched lockbox and stress ledger.",
                "Missing OI/large-flow fields are exposed as missing, never converted to a bullish/bearish assumption.",
                "A price-action pattern must improve net, lockbox, stress, and loss_saved/winner_sacrificed; drawdown alone is not enough.",
            ],
            "candidate_mechanisms_to_test_next": [
                "early-upside exhaustion plus negative continuation state, with a causal failure exit",
                "early-downside/recovery path with delayed profit exit, not fixed break-even",
                "sweep/reclaim plus peer-context and flow/OI persistence as an entry confirmation",
                "dynamic 48/72/96-bar horizon selected by closed-candle continuation value",
            ],
        },
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save), csv_path=Path(args.csv))
    ref = report["reference_baseline"]["base"]
    print("baseline_69k", "trades", ref["trade_count"], "net", round(ref["net_return_bps"], 2), "PF", round(ref["profit_factor"], 3))
    for group in report["by_label"]:
        print(group["label"], "trades", group["trade_count"], "net", round(group["net_return_bps"], 2), "median", round(group["median_return_bps"], 2))
    print("deep_losses", report["trade_path_summary"]["winner_loss_path_ratio"]["deep_loss_count"])
    print(f"Saved: {args.save}")
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
