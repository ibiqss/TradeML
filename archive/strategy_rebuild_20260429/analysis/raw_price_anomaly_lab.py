# -*- coding: utf-8 -*-
"""Raw price anomaly path-quality lab for SOL 15m research.

This module pivots the research stack away from indicator-combo discovery and
toward falsifiable raw price anomalies. It only measures path quality against
null baselines; it does not promote, approve, or write live strategy config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.liquidity_context import add_liquidity_context, build_liquidity_context_readiness_report  # noqa: E402
from analysis.multi_timeframe_context import add_mtf_context  # noqa: E402
from analysis.signal_falsification_lab import analyze_forward_excursions, run_null_baselines  # noqa: E402
from analysis.task_indicator_lab import _load_references, build_task_indicator_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


HORIZONS = (4, 8, 16, 32, 48)
ANOMALY_FAMILIES = (
    "liquidity_sweep_reclaim",
    "volatility_compression_expansion",
    "btc_beta_reaction",
)
EXTENDED_REGIME_COLUMNS = (
    "market_type",
    "volatility_bucket",
    "mtf_trend_alignment",
    "mtf_no_trade",
    "btc_trend",
    "btc_vol_rank_bucket",
    "corr_btc_96_bucket",
    "side",
)
MIN_SAMPLE = 30
MIN_GLOBAL_EDGE_SAMPLE = 80
MIN_REGIME_EDGE_SAMPLE = 40


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _numeric(value: Any, default: float = 0.0) -> float:
    if value == "inf":
        return 999.0
    try:
        numeric = float(value)
    except Exception:
        return default
    return numeric if np.isfinite(numeric) else default


def _empty_signals(index: pd.Index) -> pd.Series:
    return pd.Series(np.nan, index=index, dtype=object)


def _combine_signals(long_mask: pd.Series, short_mask: pd.Series, index: pd.Index) -> pd.Series:
    signals = _empty_signals(index)
    signals.loc[long_mask.fillna(False)] = "LONG"
    signals.loc[short_mask.fillna(False)] = "SHORT"
    signals.loc[long_mask.fillna(False) & short_mask.fillna(False)] = np.nan
    return signals


def _bucket_rank(series: pd.Series) -> pd.Series:
    out = pd.Series("unknown", index=series.index, dtype=object)
    values = pd.to_numeric(series, errors="coerce")
    out.loc[values < 0.30] = "low"
    out.loc[(values >= 0.30) & (values < 0.70)] = "normal"
    out.loc[(values >= 0.70) & (values < 0.90)] = "high"
    out.loc[values >= 0.90] = "extreme"
    return out


def _bucket_corr(series: pd.Series) -> pd.Series:
    out = pd.Series("unknown", index=series.index, dtype=object)
    values = pd.to_numeric(series, errors="coerce")
    out.loc[values < 0.20] = "low_corr"
    out.loc[(values >= 0.20) & (values < 0.60)] = "mid_corr"
    out.loc[values >= 0.60] = "high_corr"
    return out


def _add_reference_returns(features: pd.DataFrame, references: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = features.copy()
    sol_ret_4 = out["close"].pct_change(4)
    sol_ret_8 = out["close"].pct_change(8)
    out["sol_ret_4"] = sol_ret_4
    out["sol_ret_8"] = sol_ret_8

    btc = references.get("BTC")
    if btc is None or btc.empty:
        out["btc_ret_4"] = np.nan
        out["btc_ret_8"] = np.nan
        out["btc_impulse_direction"] = "none"
        return out

    ref = btc.copy()
    if "timestamp" in ref.columns:
        ref["timestamp"] = pd.to_datetime(ref["timestamp"], errors="coerce")
        ref = ref.set_index("timestamp")
    ref.index = pd.to_datetime(ref.index, errors="coerce")
    ref = ref[~ref.index.isna()].sort_index()
    joined = out[["close"]].join(ref[["close"]].rename(columns={"close": "btc_close"}), how="left").ffill()
    btc_close = pd.to_numeric(joined["btc_close"], errors="coerce")
    out["btc_ret_4"] = btc_close.pct_change(4)
    out["btc_ret_8"] = btc_close.pct_change(8)
    out["btc_impulse_direction"] = "none"
    out.loc[(out["btc_ret_4"] > 0) | (out["btc_ret_8"] > 0), "btc_impulse_direction"] = "up"
    out.loc[(out["btc_ret_4"] < 0) | (out["btc_ret_8"] < 0), "btc_impulse_direction"] = "down"
    return out


def build_anomaly_frame(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> pd.DataFrame:
    """Build the feature/context frame used by raw anomaly detectors."""

    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    references = _load_references(data_dir)
    features = build_task_indicator_frame(df, references)
    features = add_mtf_context(features, df)
    features = add_liquidity_context(features)
    features = _add_reference_returns(features, references)
    features["btc_vol_rank_bucket"] = _bucket_rank(features.get("btc_vol_rank", pd.Series(np.nan, index=features.index)))
    features["corr_btc_96_bucket"] = _bucket_corr(features.get("corr_btc_96", pd.Series(np.nan, index=features.index)))
    return features


def _contextual_sweep_signals(features: pd.DataFrame, reclaim_bars: int) -> pd.Series | None:
    low_level_cols = ["prev_day_low", "prior_session_low", "session_low_so_far", "last_swing_low"]
    high_level_cols = ["prev_day_high", "prior_session_high", "session_high_so_far", "last_swing_high"]
    if not set(low_level_cols + high_level_cols).issubset(features.columns):
        return None

    idx = features.index
    high = pd.to_numeric(features["high"], errors="coerce")
    low = pd.to_numeric(features["low"], errors="coerce")
    close = pd.to_numeric(features["close"], errors="coerce")
    close_location = pd.to_numeric(features.get("close_location_pct", pd.Series(np.nan, index=idx)), errors="coerce")

    long_mask = pd.Series(False, index=idx)
    short_mask = pd.Series(False, index=idx)
    bars = max(0, int(reclaim_bars))

    low_values = low.to_numpy(dtype=float)
    high_values = high.to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    location_values = close_location.to_numpy(dtype=float)

    for col in low_level_cols:
        levels = pd.to_numeric(features[col], errors="coerce").to_numpy(dtype=float)
        active_sweep_pos = -1
        active_level = np.nan
        signaled_sweep_pos = -1
        for pos in range(len(features)):
            level = levels[pos]
            if np.isfinite(level) and np.isfinite(low_values[pos]) and low_values[pos] < level:
                active_sweep_pos = pos
                active_level = level
            if active_sweep_pos < 0 or signaled_sweep_pos == active_sweep_pos or pos - active_sweep_pos > bars:
                continue
            if np.isfinite(close_values[pos]) and close_values[pos] > active_level and location_values[pos] >= 0.55:
                long_mask.iloc[pos] = True
                signaled_sweep_pos = active_sweep_pos

    for col in high_level_cols:
        levels = pd.to_numeric(features[col], errors="coerce").to_numpy(dtype=float)
        active_sweep_pos = -1
        active_level = np.nan
        signaled_sweep_pos = -1
        for pos in range(len(features)):
            level = levels[pos]
            if np.isfinite(level) and np.isfinite(high_values[pos]) and high_values[pos] > level:
                active_sweep_pos = pos
                active_level = level
            if active_sweep_pos < 0 or signaled_sweep_pos == active_sweep_pos or pos - active_sweep_pos > bars:
                continue
            if np.isfinite(close_values[pos]) and close_values[pos] < active_level and location_values[pos] <= 0.45:
                short_mask.iloc[pos] = True
                signaled_sweep_pos = active_sweep_pos

    return _combine_signals(long_mask, short_mask, idx)


def detect_liquidity_sweep_reclaim(features: pd.DataFrame, lookback: int = 20, reclaim_bars: int = 3) -> pd.Series:
    """Detect local liquidity sweep and reclaim/rejection events."""

    contextual = _contextual_sweep_signals(features, reclaim_bars)
    if contextual is not None:
        return contextual

    idx = features.index
    high = pd.to_numeric(features["high"], errors="coerce")
    low = pd.to_numeric(features["low"], errors="coerce")
    close = pd.to_numeric(features["close"], errors="coerce")
    close_location = pd.to_numeric(features.get("close_location_pct", pd.Series(np.nan, index=idx)), errors="coerce")

    prior_low = low.shift(1).rolling(int(lookback), min_periods=int(lookback)).min()
    prior_high = high.shift(1).rolling(int(lookback), min_periods=int(lookback)).max()
    bull_sweep_level = prior_low.where(low < prior_low)
    bear_sweep_level = prior_high.where(high > prior_high)

    long_mask = pd.Series(False, index=idx)
    short_mask = pd.Series(False, index=idx)
    bull_levels = bull_sweep_level.to_numpy(dtype=float)
    bear_levels = bear_sweep_level.to_numpy(dtype=float)
    last_bull_sweep_signaled = -1
    last_bear_sweep_signaled = -1
    bars = max(0, int(reclaim_bars))
    for pos in range(len(features)):
        start = max(0, pos - bars)
        current_close = close.iloc[pos]
        if not np.isfinite(current_close):
            continue
        bull_candidates = [candidate for candidate in range(start, pos + 1) if np.isfinite(bull_levels[candidate])]
        bear_candidates = [candidate for candidate in range(start, pos + 1) if np.isfinite(bear_levels[candidate])]
        bull_pos = bull_candidates[-1] if bull_candidates else None
        bear_pos = bear_candidates[-1] if bear_candidates else None
        if (
            bull_pos is not None
            and bull_pos != last_bull_sweep_signaled
            and current_close > float(bull_levels[bull_pos])
            and close_location.iloc[pos] >= 0.55
        ):
            long_mask.iloc[pos] = True
            last_bull_sweep_signaled = bull_pos
        if (
            bear_pos is not None
            and bear_pos != last_bear_sweep_signaled
            and current_close < float(bear_levels[bear_pos])
            and close_location.iloc[pos] <= 0.45
        ):
            short_mask.iloc[pos] = True
            last_bear_sweep_signaled = bear_pos
    return _combine_signals(long_mask, short_mask, idx)


def detect_volatility_compression_expansion(
    features: pd.DataFrame,
    compression_window: int = 96,
    expansion_bars: int = 8,
) -> pd.Series:
    """Detect squeeze/compression releases through the recent compression range."""

    idx = features.index
    high = pd.to_numeric(features["high"], errors="coerce")
    low = pd.to_numeric(features["low"], errors="coerce")
    close = pd.to_numeric(features["close"], errors="coerce")
    atr_rank = pd.to_numeric(features.get("atr_pct_rank_200", pd.Series(np.nan, index=idx)), errors="coerce")
    range_expansion = pd.to_numeric(features.get("range_expansion_ratio", pd.Series(np.nan, index=idx)), errors="coerce")
    rvol = pd.to_numeric(features.get("rvol_20", pd.Series(np.nan, index=idx)), errors="coerce")
    market_type = features.get("market_type", pd.Series("", index=idx)).fillna("").astype(str)

    compression = (atr_rank <= 0.25) & (range_expansion <= 0.90) & ((rvol <= 0.90) | market_type.eq("squeeze"))
    if "near_liquidity_level" in features.columns:
        compression = compression & features["near_liquidity_level"].fillna(False).astype(bool)
    expansion_quality = (range_expansion >= 1.20) | (rvol >= 1.20)
    bars = max(1, min(int(expansion_bars), int(compression_window)))

    long_mask = pd.Series(False, index=idx)
    short_mask = pd.Series(False, index=idx)
    last_compression_pos: int | None = None
    signaled_compression_pos: int | None = None
    for pos in range(len(features)):
        if bool(compression.iloc[pos]):
            last_compression_pos = pos
            continue
        if last_compression_pos is None or signaled_compression_pos == last_compression_pos:
            continue
        if pos - last_compression_pos > bars or not bool(expansion_quality.iloc[pos]):
            continue
        start = max(0, last_compression_pos - bars + 1)
        compression_slice = compression.iloc[start : last_compression_pos + 1]
        compression_index = compression_slice[compression_slice].index
        if len(compression_index) == 0:
            continue
        compression_high = float(high.loc[compression_index].max())
        compression_low = float(low.loc[compression_index].min())
        current_close = float(close.iloc[pos])
        if current_close > compression_high:
            long_mask.iloc[pos] = True
            signaled_compression_pos = last_compression_pos
        elif current_close < compression_low:
            short_mask.iloc[pos] = True
            signaled_compression_pos = last_compression_pos
    return _combine_signals(long_mask, short_mask, idx)


def detect_btc_beta_reaction(features: pd.DataFrame) -> pd.Series:
    """Detect conservative SOL reactions to BTC impulse and relative strength context."""

    idx = features.index
    required = {"btc_ret_4", "btc_ret_8", "btc_vol_rank", "sol_vs_btc_rs_96", "corr_btc_96"}
    if not required.issubset(features.columns):
        return _empty_signals(idx)

    close = pd.to_numeric(features["close"], errors="coerce")
    low = pd.to_numeric(features["low"], errors="coerce")
    high = pd.to_numeric(features["high"], errors="coerce")
    btc_ret_4 = pd.to_numeric(features["btc_ret_4"], errors="coerce")
    btc_ret_8 = pd.to_numeric(features["btc_ret_8"], errors="coerce")
    btc_vol_rank = pd.to_numeric(features["btc_vol_rank"], errors="coerce")
    sol_vs_btc = pd.to_numeric(features["sol_vs_btc_rs_96"], errors="coerce")
    corr = pd.to_numeric(features["corr_btc_96"], errors="coerce")
    close_location = pd.to_numeric(features.get("close_location_pct", pd.Series(np.nan, index=idx)), errors="coerce")
    vwap_side = pd.to_numeric(features.get("price_vs_vwap_96_pct", pd.Series(np.nan, index=idx)), errors="coerce")
    near_liquidity = features.get("near_liquidity_level", pd.Series(True, index=idx)).fillna(False).astype(bool)
    prior_high = high.shift(1).rolling(20, min_periods=5).max()
    prior_low = low.shift(1).rolling(20, min_periods=5).min()

    btc_up_impulse = ((btc_ret_4 >= 0.004) | (btc_ret_8 >= 0.006)) & (btc_vol_rank >= 0.70) & (corr >= 0.20)
    btc_down_impulse = ((btc_ret_4 <= -0.004) | (btc_ret_8 <= -0.006)) & (btc_vol_rank >= 0.70) & (corr >= 0.20)
    sol_reclaiming = (close > prior_high) | ((vwap_side > -0.20) & (close_location >= 0.55))
    sol_breaking_down = (close < prior_low) | ((vwap_side < 0.20) & (close_location <= 0.45))

    long_mask = btc_up_impulse & (sol_vs_btc < 0.0) & sol_reclaiming & near_liquidity
    short_mask = btc_down_impulse & (sol_vs_btc < 0.0) & sol_breaking_down & near_liquidity
    return _combine_signals(long_mask, short_mask, idx)


def _timing_summary(df: pd.DataFrame, signals: pd.Series, horizons: tuple[int, ...]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    index = df.index
    active = signals.dropna()
    locs = index.get_indexer(active.index)
    for horizon in horizons:
        mfe_times: list[int] = []
        mae_times: list[int] = []
        mfe_before_mae: list[bool] = []
        for (_, side), signal_loc in zip(active.items(), locs):
            entry_loc = signal_loc + 1
            end_loc = entry_loc + int(horizon)
            if side not in {"LONG", "SHORT"} or signal_loc < 0 or end_loc >= len(df):
                continue
            segment = df.iloc[entry_loc : end_loc + 1]
            if segment.empty:
                continue
            if side == "LONG":
                mfe_pos = int(np.argmax(segment["high"].to_numpy(dtype=float)))
                mae_pos = int(np.argmin(segment["low"].to_numpy(dtype=float)))
            else:
                mfe_pos = int(np.argmin(segment["low"].to_numpy(dtype=float)))
                mae_pos = int(np.argmax(segment["high"].to_numpy(dtype=float)))
            mfe_times.append(mfe_pos)
            mae_times.append(mae_pos)
            mfe_before_mae.append(mfe_pos <= mae_pos)
        rows[str(horizon)] = {
            "avg_time_to_mfe_bars": _round(np.mean(mfe_times)) if mfe_times else 0.0,
            "avg_time_to_mae_bars": _round(np.mean(mae_times)) if mae_times else 0.0,
            "mfe_before_mae_rate": _round(np.mean(mfe_before_mae) * 100.0) if mfe_before_mae else 0.0,
        }
    return rows


def _summary_events(events: pd.DataFrame, horizons: tuple[int, ...]) -> dict[str, Any]:
    if events.empty:
        return {"sample": 0, "side_counts": {}, "horizons": {}}
    out: dict[str, Any] = {
        "sample": int(len(events)),
        "side_counts": {str(k): int(v) for k, v in events["side"].value_counts().to_dict().items()},
        "horizons": {},
    }
    for horizon in horizons:
        forward = pd.to_numeric(events[f"forward_bps_{horizon}"], errors="coerce").dropna()
        mfe = pd.to_numeric(events[f"mfe_bps_{horizon}"], errors="coerce").dropna()
        mae = pd.to_numeric(events[f"mae_bps_{horizon}"], errors="coerce").dropna()
        gross_profit = float(forward[forward > 0].sum()) if not forward.empty else 0.0
        gross_loss = abs(float(forward[forward < 0].sum())) if not forward.empty else 0.0
        if gross_loss == 0 and gross_profit > 0:
            profit_factor: float | str = "inf"
        elif gross_loss == 0:
            profit_factor = 0.0
        else:
            profit_factor = _round(gross_profit / gross_loss)
        out["horizons"][str(horizon)] = {
            "mean_forward_bps": _round(forward.mean()) if not forward.empty else 0.0,
            "median_forward_bps": _round(forward.median()) if not forward.empty else 0.0,
            "profit_factor": profit_factor,
            "hit_rate": _round((forward > 0).mean() * 100.0) if not forward.empty else 0.0,
            "favorable_gt_adverse_rate": _round((mfe > mae).mean() * 100.0) if not mfe.empty and not mae.empty else 0.0,
            "avg_mfe_bps": _round(mfe.mean()) if not mfe.empty else 0.0,
            "avg_mae_bps": _round(mae.mean()) if not mae.empty else 0.0,
            "mfe_mae_ratio": _round(mfe.mean() / mae.mean()) if not mfe.empty and not mae.empty and float(mae.mean()) > 0 else 999.0,
        }
    return out


def _augment_events(events: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.copy()
    out = events.copy()
    feature_cols = [
        "btc_trend",
        "btc_vol_rank",
        "corr_btc_96",
        "mtf_trend_alignment",
        "mtf_no_trade",
        "market_type",
        "volatility_bucket",
    ]
    indexed = features.reindex(pd.to_datetime(out["signal_time"]))
    for col in feature_cols:
        if col in indexed.columns:
            out[col] = indexed[col].to_numpy()
    out["btc_vol_rank_bucket"] = _bucket_rank(pd.to_numeric(out.get("btc_vol_rank", pd.Series(np.nan, index=out.index)), errors="coerce"))
    out["corr_btc_96_bucket"] = _bucket_corr(pd.to_numeric(out.get("corr_btc_96", pd.Series(np.nan, index=out.index)), errors="coerce"))
    return out


def _extended_regime_splits(events: pd.DataFrame, horizons: tuple[int, ...]) -> dict[str, Any]:
    splits: dict[str, Any] = {}
    if events.empty:
        return splits
    for col in EXTENDED_REGIME_COLUMNS:
        if col not in events.columns:
            continue
        rows = []
        for value, group in events.groupby(col, dropna=False, sort=True):
            summary = _summary_events(group, horizons)
            rows.append(
                {
                    "bucket": str(value),
                    "decision": "INSUFFICIENT_SAMPLE" if int(summary.get("sample", 0) or 0) < MIN_REGIME_EDGE_SAMPLE else "MEASURED",
                    **summary,
                }
            )
        splits[col] = rows
    return splits


def evaluate_anomaly_path_quality(
    df: pd.DataFrame,
    features: pd.DataFrame,
    signals: pd.Series,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, Any]:
    """Measure forward path quality from the existing next-bar-open contract."""

    forward = analyze_forward_excursions(df, features, signals, tuple(horizons))
    events = _augment_events(forward["events"], features)
    summary = _summary_events(events, tuple(horizons))
    return {
        "contract": {"signal_time": "closed_15m_bar", "entry": "next_bar_open"},
        "events": events,
        "summary": summary,
        "by_regime": _extended_regime_splits(events, tuple(horizons)),
        "timing": _timing_summary(df, signals, tuple(horizons)),
    }


def _beats_null(summary: dict[str, Any], nulls: dict[str, Any], horizon: int, percentile: str) -> bool:
    real = summary.get("horizons", {}).get(str(horizon), {})
    null = nulls.get("distribution", {}).get(str(horizon), {})
    return _numeric(real.get("mean_forward_bps")) > _numeric(null.get("mean_forward_bps", {}).get(percentile))


def _best_regime_edge(forward: dict[str, Any], nulls: dict[str, Any]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    threshold = _numeric(nulls.get("distribution", {}).get("16", {}).get("mean_forward_bps", {}).get("p90"))
    for split_name, buckets in forward.get("by_regime", {}).items():
        for bucket in buckets:
            sample = int(bucket.get("sample", 0) or 0)
            h16 = bucket.get("horizons", {}).get("16", {})
            if sample < MIN_REGIME_EDGE_SAMPLE:
                continue
            if (
                _numeric(h16.get("mean_forward_bps")) > threshold
                and _numeric(h16.get("mfe_mae_ratio")) >= 1.20
                and _numeric(h16.get("favorable_gt_adverse_rate")) >= 55.0
            ):
                candidate = {"split": split_name, "bucket": bucket.get("bucket"), "sample": sample, "horizon_16": h16}
                if best is None or _numeric(h16.get("mean_forward_bps")) > _numeric(best.get("horizon_16", {}).get("mean_forward_bps")):
                    best = candidate
    return best


def _classify_anomaly(forward: dict[str, Any], nulls: dict[str, Any]) -> str:
    sample = int(forward.get("summary", {}).get("sample", 0) or 0)
    if sample < MIN_SAMPLE:
        return "INSUFFICIENT_SAMPLE"
    h16 = forward.get("summary", {}).get("horizons", {}).get("16", {})
    global_edge = (
        sample >= MIN_GLOBAL_EDGE_SAMPLE
        and _beats_null(forward.get("summary", {}), nulls, 16, "p90")
        and _numeric(h16.get("mfe_mae_ratio")) >= 1.20
        and _numeric(h16.get("favorable_gt_adverse_rate")) >= 55.0
    )
    if global_edge:
        return "ANOMALY_HAS_EDGE"
    if _best_regime_edge(forward, nulls) is not None:
        return "REGIME_ONLY_EDGE"
    watchlist = (
        sample < MIN_GLOBAL_EDGE_SAMPLE
        and _beats_null(forward.get("summary", {}), nulls, 16, "p75")
        and _numeric(h16.get("mfe_mae_ratio")) >= 1.15
        and _numeric(h16.get("favorable_gt_adverse_rate")) >= 52.0
    )
    if watchlist:
        return "WATCHLIST_ONLY"
    if _numeric(h16.get("mfe_mae_ratio")) <= 1.0:
        return "PATH_WEAK"
    if not _beats_null(forward.get("summary", {}), nulls, 16, "p75"):
        return "RANDOM_LIKE"
    return "KILL_ANOMALY"


def _json_safe_forward(forward: dict[str, Any]) -> dict[str, Any]:
    return {
        "contract": forward["contract"],
        "summary": forward["summary"],
        "by_regime": forward["by_regime"],
        "timing": forward["timing"],
    }


def _signal_sets(features: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "liquidity_sweep_reclaim": detect_liquidity_sweep_reclaim(features),
        "volatility_compression_expansion": detect_volatility_compression_expansion(features),
        "btc_beta_reaction": detect_btc_beta_reaction(features),
    }


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    null_runs: int = 300,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    features = build_anomaly_frame(symbol, data_dir)
    signals_by_family = _signal_sets(features)

    results: list[dict[str, Any]] = []
    for name in ANOMALY_FAMILIES:
        signals = signals_by_family[name]
        forward = evaluate_anomaly_path_quality(df, features, signals, HORIZONS)
        nulls = run_null_baselines(df, signals, seed=seed, null_runs=null_runs, features=features, horizons=HORIZONS)
        decision = _classify_anomaly(forward, nulls)
        results.append(
            {
                "name": name,
                "decision": decision,
                "signals": {
                    "total": int(signals.notna().sum()),
                    "long": int((signals == "LONG").sum()),
                    "short": int((signals == "SHORT").sum()),
                },
                "forward": _json_safe_forward(forward),
                "null_baseline": nulls,
                "best_regime_edge": _best_regime_edge(forward, nulls),
            }
        )

    decision_counts = {str(k): int(v) for k, v in pd.Series([row["decision"] for row in results]).value_counts().to_dict().items()}
    ranking = sorted(
        results,
        key=lambda row: (
            {
                "ANOMALY_HAS_EDGE": 5,
                "REGIME_ONLY_EDGE": 4,
                "WATCHLIST_ONLY": 3,
                "KILL_ANOMALY": 2,
                "RANDOM_LIKE": 1,
                "PATH_WEAK": 0,
                "INSUFFICIENT_SAMPLE": -1,
            }.get(row["decision"], -1),
            _numeric(row["forward"]["summary"].get("horizons", {}).get("16", {}).get("mean_forward_bps")),
            _numeric(row["forward"]["summary"].get("horizons", {}).get("16", {}).get("mfe_mae_ratio")),
        ),
        reverse=True,
    )
    return {
        "schema_version": "raw_price_anomaly_lab_v1",
        "report": "SOL_RAW_PRICE_ANOMALY_PATH_QUALITY_V1",
        "generated_at_utc": utc_run_id("raw_price_anomaly_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "legacy_combo_scope": False,
        "contract": {"signal_time": "closed_15m_bar", "entry": "next_bar_open"},
        "params": {"null_runs": int(null_runs), "seed": int(seed), "horizons": list(HORIZONS)},
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "liquidity_context_readiness": build_liquidity_context_readiness_report(features),
        "anomaly_families": results,
        "decision_counts": decision_counts,
        "ranking": [row["name"] for row in ranking],
        "next_step_rule": "Only anomalies beating null globally or inside a regime bucket advance to frozen validation.",
    }


def summarize_raw_anomaly_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "decision_counts": report.get("decision_counts"),
        "top": report.get("ranking", [])[:3],
        "anomaly_families": len(report.get("anomaly_families", [])),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | decisions={report['decision_counts']}")
    for name in report.get("ranking", []):
        row = next(item for item in report["anomaly_families"] if item["name"] == name)
        h16 = row["forward"]["summary"].get("horizons", {}).get("16", {})
        print(
            f"  {name}: {row['decision']} signals={row['signals']['total']} "
            f"fwd16={h16.get('mean_forward_bps')}bps ratio={h16.get('mfe_mae_ratio')} "
            f"fav>{h16.get('favorable_gt_adverse_rate')}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL raw price anomaly path-quality lab")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--null-runs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", default="analysis/reports/raw_price_anomaly_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, null_runs=args.null_runs, seed=args.seed)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("raw_price_anomaly_lab", args.symbol, "15m"),
            run_type="raw_price_anomaly_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/raw_price_anomaly_lab.py",
            params={"symbol": args.symbol.upper(), "null_runs": int(args.null_runs), "seed": int(args.seed)},
            result=summarize_raw_anomaly_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
