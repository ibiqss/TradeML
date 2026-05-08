# -*- coding: utf-8 -*-
"""Baseline hypothesis lab for strategy research.

This module intentionally does not use the legacy indicator-combo pipeline. It
tests simple market-behavior hypotheses with fixed parameters and the shared
backtest execution model. The goal is not to optimize; it is to decide whether a
plain idea has enough evidence to deserve deeper research.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.historical_loader import load_historical_ohlcv  # noqa: E402
from analysis.scoring import build_pipeline_backtest, score_result  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.evidence_ledger import summarize_hypothesis_report, utc_run_id, write_manifest  # noqa: E402
from strategy.indicators import calc_atr  # noqa: E402


BASELINE_EXIT_PARAMS = {
    # Research baseline for volatile 15m crypto. The first lab version used
    # 2ATR/3ATR/24 bars, which was too easy to shake out on SOL and mostly
    # measured risk-of-ruin. Keep this fixed and explicit; do not optimize here.
    "hard_stop_loss_atr": 3.0,
    "tp_atr_mult": 4.5,
    "trailing_activation_atr": 999.0,
    "trailing_step_atr": 1.0,
    "max_bars": 48,
    "stale_timeout_bars": 0,
    "partial_close_pct": 999.0,
    "partial_size": 0.0,
    "retrace_trigger": 999.0,
    "retrace_exit_pct": 999.0,
}
RESEARCH_RISK_PER_TRADE = 0.005


@dataclass(frozen=True)
class HypothesisSpec:
    name: str
    description: str
    params: dict[str, Any]


HYPOTHESES = [
    HypothesisSpec(
        name="volatility_breakout",
        description="Compression followed by close beyond prior range continues in breakout direction.",
        params={
            "breakout_lookback": 20,
            "compression_lookback": 20,
            "compression_rank_window": 200,
            "compression_quantile": 0.35,
        },
    ),
    HypothesisSpec(
        name="mean_reversion",
        description="Large z-score deviation from rolling mean reverts over the next bars.",
        params={"window": 40, "entry_z": 2.0},
    ),
    HypothesisSpec(
        name="mean_reversion_trend_filtered",
        description="Mean reversion only in EMA200 trend direction: buy pullbacks in uptrend, short bounces in downtrend.",
        params={"window": 40, "entry_z": 2.0, "ema_period": 200, "volume_window": 20, "min_volume_ratio": 1.0},
    ),
    HypothesisSpec(
        name="mean_reversion_trend_filtered_low_atr",
        description="EMA200-directional mean reversion, only when ATR% is in the low-volatility bucket.",
        params={
            "window": 40,
            "entry_z": 2.0,
            "ema_period": 200,
            "volume_window": 20,
            "min_volume_ratio": 1.0,
            "max_atr_pct": 0.6,
        },
    ),
    HypothesisSpec(
        name="mean_reversion_trend_filtered_low_atr_quiet_tape",
        description="Low-ATR EMA200 mean reversion, avoiding relative-volume surge conditions.",
        params={
            "window": 40,
            "entry_z": 2.0,
            "ema_period": 200,
            "volume_window": 20,
            "min_volume_ratio": 1.0,
            "max_atr_pct": 0.6,
            "max_rvol_20": 1.8,
        },
    ),
    HypothesisSpec(
        name="liquidity_sweep_reversal",
        description="Sweep of prior high/low followed by close back inside reverses short-term.",
        params={"lookback": 24},
    ),
]


def load_ohlcv(symbol: str, data_dir: Path) -> pd.DataFrame:
    df = load_historical_ohlcv(symbol, data_dir, timeframe="15m", index=True)
    return df[~df.index.duplicated(keep="last")]


def signal_volatility_breakout(df: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
    lookback = int(params["breakout_lookback"])
    compression_lookback = int(params["compression_lookback"])
    rank_window = int(params["compression_rank_window"])
    quantile = float(params["compression_quantile"])

    prev_high = df["high"].shift(1).rolling(lookback, min_periods=lookback).max()
    prev_low = df["low"].shift(1).rolling(lookback, min_periods=lookback).min()
    range_high = df["high"].shift(1).rolling(compression_lookback, min_periods=compression_lookback).max()
    range_low = df["low"].shift(1).rolling(compression_lookback, min_periods=compression_lookback).min()
    range_pct = (range_high - range_low) / df["close"].shift(1).replace(0, np.nan)
    compression_threshold = range_pct.shift(1).rolling(rank_window, min_periods=50).quantile(quantile)
    compressed = range_pct <= compression_threshold

    long_sig = compressed & (df["close"] > prev_high)
    short_sig = compressed & (df["close"] < prev_low)
    return _signals_from_masks(df.index, long_sig, short_sig)


def signal_mean_reversion(df: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
    window = int(params["window"])
    entry_z = float(params["entry_z"])
    mean = df["close"].rolling(window, min_periods=window).mean()
    std = df["close"].rolling(window, min_periods=window).std().replace(0, np.nan)
    z = (df["close"] - mean) / std

    long_sig = (z < -entry_z) & (z.shift(1) >= -entry_z)
    short_sig = (z > entry_z) & (z.shift(1) <= entry_z)
    return _signals_from_masks(df.index, long_sig, short_sig)


def signal_mean_reversion_trend_filtered(df: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
    window = int(params["window"])
    entry_z = float(params["entry_z"])
    ema_period = int(params["ema_period"])
    volume_window = int(params.get("volume_window", 20))
    min_volume_ratio = float(params.get("min_volume_ratio", 0.0))

    mean = df["close"].rolling(window, min_periods=window).mean()
    std = df["close"].rolling(window, min_periods=window).std().replace(0, np.nan)
    z = (df["close"] - mean) / std
    ema = df["close"].ewm(span=ema_period, adjust=False).mean()
    vol_sma = df["volume"].rolling(volume_window, min_periods=volume_window).mean()
    volume_ok = df["volume"] >= (vol_sma * min_volume_ratio)

    # Conditional hypothesis: do not fade strong trends. Only take pullback
    # reversal in the prevailing EMA200 direction.
    long_sig = (df["close"] > ema) & (z < -entry_z) & (z.shift(1) >= -entry_z) & volume_ok
    short_sig = (df["close"] < ema) & (z > entry_z) & (z.shift(1) <= entry_z) & volume_ok
    return _signals_from_masks(df.index, long_sig, short_sig)


def signal_mean_reversion_trend_filtered_low_atr(df: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
    base = signal_mean_reversion_trend_filtered(df, params)
    atr = calc_atr(df["high"], df["low"], df["close"])
    atr_pct = (atr / df["close"].replace(0, np.nan)) * 100.0
    low_atr = atr_pct < float(params["max_atr_pct"])
    return base.where(low_atr, np.nan)


def signal_mean_reversion_trend_filtered_low_atr_quiet_tape(
    df: pd.DataFrame, params: dict[str, Any]
) -> pd.Series:
    base = signal_mean_reversion_trend_filtered_low_atr(df, params)
    features = build_feature_frame(df)
    quiet_tape = features["rvol_20"] < float(params["max_rvol_20"])
    return base.where(quiet_tape.reindex(base.index).fillna(False), np.nan)


def signal_liquidity_sweep_reversal(df: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
    lookback = int(params["lookback"])
    prev_high = df["high"].shift(1).rolling(lookback, min_periods=lookback).max()
    prev_low = df["low"].shift(1).rolling(lookback, min_periods=lookback).min()

    long_sig = (df["low"] < prev_low) & (df["close"] > prev_low) & (df["close"] > df["open"])
    short_sig = (df["high"] > prev_high) & (df["close"] < prev_high) & (df["close"] < df["open"])
    return _signals_from_masks(df.index, long_sig, short_sig)


def _signals_from_masks(index: pd.Index, long_sig: pd.Series, short_sig: pd.Series) -> pd.Series:
    signals = pd.Series(index=index, dtype=object)
    signals.loc[long_sig.fillna(False)] = "LONG"
    signals.loc[short_sig.fillna(False)] = "SHORT"
    both = long_sig.fillna(False) & short_sig.fillna(False)
    if bool(both.any()):
        signals.loc[both] = np.nan
    return signals


def generate_signals(df: pd.DataFrame, spec: HypothesisSpec) -> pd.Series:
    if spec.name == "volatility_breakout":
        return signal_volatility_breakout(df, spec.params)
    if spec.name == "mean_reversion":
        return signal_mean_reversion(df, spec.params)
    if spec.name == "mean_reversion_trend_filtered":
        return signal_mean_reversion_trend_filtered(df, spec.params)
    if spec.name == "mean_reversion_trend_filtered_low_atr":
        return signal_mean_reversion_trend_filtered_low_atr(df, spec.params)
    if spec.name == "mean_reversion_trend_filtered_low_atr_quiet_tape":
        return signal_mean_reversion_trend_filtered_low_atr_quiet_tape(df, spec.params)
    if spec.name == "liquidity_sweep_reversal":
        return signal_liquidity_sweep_reversal(df, spec.params)
    raise ValueError(f"unknown hypothesis: {spec.name}")


def run_backtest(df: pd.DataFrame, signals: pd.Series) -> dict[str, Any]:
    signals_dict = {
        ts: sig
        for ts, sig in signals.dropna().items()
        if isinstance(sig, str) and sig in {"LONG", "SHORT"}
    }
    if len(signals_dict) < 3:
        return {"error": "not_enough_signals", "signal_count": len(signals_dict)}

    bt = build_pipeline_backtest(BASELINE_EXIT_PARAMS, risk_per_trade=RESEARCH_RISK_PER_TRADE)
    bt._external_signals = signals_dict
    result = bt.run(df)
    if result is None:
        return {"error": "backtest_none", "signal_count": len(signals_dict)}
    if isinstance(result, dict) and "error" in result:
        return {"error": result["error"], "signal_count": len(signals_dict)}
    return result


def summarize_result(
    result: dict[str, Any], n_bars: int, df: pd.DataFrame | None = None
) -> dict[str, Any]:
    if "error" in result:
        return {
            "error": result["error"],
            "signal_count": int(result.get("signal_count", 0)),
            "score": -999.0,
        }

    trades = result.get("trades")
    side_counts = {"LONG": 0, "SHORT": 0}
    monthly: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    if isinstance(trades, pd.DataFrame) and not trades.empty:
        side_counts = {str(k): int(v) for k, v in trades["side"].value_counts().to_dict().items()}
        trades = trades.copy()
        trades["month"] = pd.to_datetime(trades["exit_time"]).dt.to_period("M").astype(str)
        grouped = trades.groupby("month")
        monthly = [
            {
                "month": str(month),
                "trades": int(len(group)),
                "pnl": round(float(group["pnl"].sum()), 4),
                "wins": int((group["pnl"] > 0).sum()),
            }
            for month, group in grouped
        ]
        if df is not None and not df.empty:
            diagnostics = build_failure_diagnostics(trades, df)

    return {
        "total_trades": int(result.get("total_trades", 0)),
        "win_rate": round(float(result.get("win_rate", 0.0)), 4),
        "total_pnl_pct": round(float(result.get("total_pnl_pct", 0.0)), 4),
        "max_drawdown": round(float(result.get("max_drawdown", 0.0)), 4),
        "profit_factor": _safe_float(result.get("profit_factor", 0.0)),
        "sharpe_ratio": round(float(result.get("sharpe_ratio", 0.0)), 4),
        "avg_win": round(float(result.get("avg_win", 0.0) or 0.0), 4),
        "avg_loss": round(float(result.get("avg_loss", 0.0) or 0.0), 4),
        "score": score_result(result, n_bars=n_bars),
        "side_counts": side_counts,
        "reason_counts": result.get("reason_counts", {}),
        "monthly": monthly,
        "diagnostics": diagnostics,
    }


def build_failure_diagnostics(trades: pd.DataFrame, df: pd.DataFrame) -> dict[str, Any]:
    enriched = enrich_trades_with_context(trades, df)
    if enriched.empty:
        return {}

    losses = enriched[enriched["pnl"] < 0]
    return {
        "mae_mfe": {
            "avg_mae_pct": _round(enriched["mae_pct"].mean()),
            "avg_mfe_pct": _round(enriched["mfe_pct"].mean()),
            "median_mae_atr": _round(enriched["mae_atr"].median()),
            "median_mfe_atr": _round(enriched["mfe_atr"].median()),
            "loss_median_mae_atr": _round(losses["mae_atr"].median()) if not losses.empty else 0.0,
            "win_median_mfe_atr": _round(enriched.loc[enriched["pnl"] > 0, "mfe_atr"].median()),
        },
        "by_reason": _group_quality(enriched, "reason"),
        "by_side": _group_quality(enriched, "side"),
        "by_trend_context": _group_quality(enriched, "trend_context"),
        "by_hour": _group_quality(enriched, "entry_hour"),
        "by_day_of_week": _group_quality(enriched, "entry_day_name"),
        "by_atr_bucket": _group_quality(enriched, "atr_pct_bucket"),
        "by_volume_bucket": _group_quality(enriched, "volume_ratio_bucket"),
        "by_vwap_z_bucket": _group_quality(enriched, "vwap_z_bucket"),
        "by_delta_bucket": _group_quality(enriched, "delta_ratio_bucket"),
        "by_rvol_bucket": _group_quality(enriched, "rvol_bucket"),
        "by_atr_regime_bucket": _group_quality(enriched, "atr_regime_bucket"),
        "by_overextension_bucket": _group_quality(enriched, "overextension_bucket"),
        "by_taker_buy_ratio_bucket": _group_quality(enriched, "taker_buy_ratio_bucket"),
        "worst_failure_clusters": _worst_clusters(enriched),
        "filter_candidates": _filter_candidates(enriched),
    }


def enrich_trades_with_context(trades: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    frame = build_feature_frame(df.copy().sort_index())
    frame["ema_200"] = frame["close"].ewm(span=200, adjust=False).mean()
    mean40 = frame["close"].rolling(40, min_periods=40).mean()
    std40 = frame["close"].rolling(40, min_periods=40).std().replace(0, np.nan)
    frame["z_40"] = (frame["close"] - mean40) / std40

    rows: list[dict[str, Any]] = []
    for _, trade in trades.iterrows():
        entry_ts = pd.Timestamp(trade["entry_time"])
        exit_ts = pd.Timestamp(trade["exit_time"])
        if entry_ts not in frame.index:
            loc = frame.index.searchsorted(entry_ts)
            if loc >= len(frame):
                continue
            entry_ts = pd.Timestamp(frame.index[loc])
        if exit_ts not in frame.index:
            loc = frame.index.searchsorted(exit_ts)
            if loc >= len(frame):
                exit_ts = pd.Timestamp(frame.index[-1])
            else:
                exit_ts = pd.Timestamp(frame.index[loc])

        segment = frame.loc[entry_ts:exit_ts]
        if segment.empty:
            continue
        entry = frame.loc[entry_ts]
        entry_price = float(trade["entry_price"])
        side = str(trade["side"])
        atr = float(entry.get("atr", np.nan) or np.nan)
        atr = atr if np.isfinite(atr) and atr > 0 else np.nan

        if side == "LONG":
            mae_price = max(0.0, entry_price - float(segment["low"].min()))
            mfe_price = max(0.0, float(segment["high"].max()) - entry_price)
        else:
            mae_price = max(0.0, float(segment["high"].max()) - entry_price)
            mfe_price = max(0.0, entry_price - float(segment["low"].min()))

        volume_sma = float(entry.get("volume_sma_20", np.nan) or np.nan)
        volume_ratio = float(entry["volume"] / volume_sma) if np.isfinite(volume_sma) and volume_sma > 0 else np.nan
        atr_pct = float(atr / entry_price * 100.0) if np.isfinite(atr) else np.nan
        z_40 = float(entry.get("z_40", np.nan) or np.nan)
        ema_200 = float(entry.get("ema_200", np.nan) or np.nan)
        vwap_z = float(entry.get("vwap_z", np.nan) or np.nan)
        delta_ratio = float(entry.get("delta_ratio", np.nan) or np.nan)
        rvol_20 = float(entry.get("rvol_20", np.nan) or np.nan)
        overextension_up = float(entry.get("overextension_up_pct_50", np.nan) or np.nan)
        taker_buy_ratio = float(entry.get("taker_buy_ratio", np.nan) or np.nan)

        enriched = dict(trade.to_dict())
        enriched.update(
            {
                "entry_hour": int(entry_ts.hour),
                "entry_day_name": entry_ts.day_name(),
                "holding_bars": int(max(0, round((exit_ts - entry_ts) / pd.Timedelta(minutes=15)))),
                "mae_pct": _round(mae_price / entry_price * 100.0),
                "mfe_pct": _round(mfe_price / entry_price * 100.0),
                "mae_atr": _round(mae_price / atr) if np.isfinite(atr) else np.nan,
                "mfe_atr": _round(mfe_price / atr) if np.isfinite(atr) else np.nan,
                "atr_pct": _round(atr_pct) if np.isfinite(atr_pct) else np.nan,
                "volume_ratio": _round(volume_ratio) if np.isfinite(volume_ratio) else np.nan,
                "z_40": _round(z_40) if np.isfinite(z_40) else np.nan,
                "vwap_z": _round(vwap_z) if np.isfinite(vwap_z) else np.nan,
                "delta_ratio": _round(delta_ratio) if np.isfinite(delta_ratio) else np.nan,
                "rvol_20": _round(rvol_20) if np.isfinite(rvol_20) else np.nan,
                "overextension_up_pct_50": _round(overextension_up) if np.isfinite(overextension_up) else np.nan,
                "taker_buy_ratio": _round(taker_buy_ratio) if np.isfinite(taker_buy_ratio) else np.nan,
                "trend_context": _trend_context(side, float(entry["close"]), ema_200),
                "atr_pct_bucket": _bucket(atr_pct, [0.6, 1.0, 1.5], ["low", "normal", "high", "extreme"]),
                "volume_ratio_bucket": _bucket(volume_ratio, [0.8, 1.2, 1.8], ["dry", "normal", "active", "surge"]),
                "vwap_z_bucket": str(entry.get("vwap_z_bucket", _signed_bucket(vwap_z, [-2.0, -1.0, 1.0, 2.0], ["far_below", "below", "near", "above", "far_above"]))),
                "delta_ratio_bucket": str(entry.get("delta_ratio_bucket", _signed_bucket(delta_ratio, [-0.35, -0.10, 0.10, 0.35], ["sell_aggressive", "sell_lean", "balanced", "buy_lean", "buy_aggressive"]))),
                "rvol_bucket": str(entry.get("rvol_bucket", _bucket(rvol_20, [0.8, 1.2, 1.8], ["dry", "normal", "active", "surge"]))),
                "atr_regime_bucket": str(entry.get("atr_regime_bucket", _bucket(atr_pct, [0.6, 1.0, 1.5], ["low", "normal", "high", "extreme"]))),
                "overextension_bucket": str(entry.get("overextension_bucket", _bucket(overextension_up, [2.0, 5.0, 10.0], ["near_low", "normal", "extended", "very_extended"]))),
                "taker_buy_ratio_bucket": str(entry.get("taker_buy_ratio_bucket", _bucket(taker_buy_ratio, [0.45, 0.55, 0.65], ["sell_dominant", "balanced", "buy_lean", "buy_dominant"]))),
            }
        )
        rows.append(enriched)

    return pd.DataFrame(rows)


def _trend_context(side: str, close: float, ema_200: float) -> str:
    if not np.isfinite(ema_200):
        return "unknown"
    above = close >= ema_200
    if side == "LONG":
        return "with_trend" if above else "against_trend"
    return "with_trend" if not above else "against_trend"


def _bucket(value: float, cuts: list[float], labels: list[str]) -> str:
    if not np.isfinite(value):
        return "unknown"
    for cut, label in zip(cuts, labels):
        if value < cut:
            return label
    return labels[-1]


def _signed_bucket(value: float, cuts: list[float], labels: list[str]) -> str:
    if not np.isfinite(value):
        return "unknown"
    for cut, label in zip(cuts, labels):
        if value < cut:
            return label
    return labels[-1]


def _group_quality(df: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, group in df.groupby(column, dropna=False):
        pnl = pd.to_numeric(group["pnl"], errors="coerce")
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gross_loss = abs(float(losses.sum()))
        pf: float | str = "inf" if gross_loss == 0 and float(wins.sum()) > 0 else _round(float(wins.sum()) / gross_loss) if gross_loss > 0 else 0.0
        out.append(
            {
                str(column): str(key),
                "trades": int(len(group)),
                "win_rate": _round(float((pnl > 0).mean() * 100.0)),
                "pnl": _round(float(pnl.sum())),
                "profit_factor": pf,
                "avg_mae_atr": _round(pd.to_numeric(group["mae_atr"], errors="coerce").mean()),
                "avg_mfe_atr": _round(pd.to_numeric(group["mfe_atr"], errors="coerce").mean()),
            }
        )
    return sorted(out, key=lambda item: float(item["pnl"]), reverse=False)


def _worst_clusters(df: pd.DataFrame) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    for cols in [("reason", "trend_context"), ("reason", "atr_pct_bucket"), ("reason", "entry_hour")]:
        grouped = df.groupby(list(cols), dropna=False)
        for key, group in grouped:
            if len(group) < 5:
                continue
            pnl = float(pd.to_numeric(group["pnl"], errors="coerce").sum())
            if pnl >= 0:
                continue
            clusters.append(
                {
                    "group": {col: str(val) for col, val in zip(cols, key if isinstance(key, tuple) else (key,))},
                    "trades": int(len(group)),
                    "pnl": _round(pnl),
                    "avg_mae_atr": _round(pd.to_numeric(group["mae_atr"], errors="coerce").mean()),
                    "avg_mfe_atr": _round(pd.to_numeric(group["mfe_atr"], errors="coerce").mean()),
                }
            )
    return sorted(clusters, key=lambda item: float(item["pnl"]))[:10]


def _filter_candidates(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Rank possible context filters by comparing keep-vs-drop outcomes.

    This avoids the trap of ranking only losing clusters by absolute PnL. A
    filter candidate is useful only if dropping that context improves the kept
    population without deleting most of the evidence.
    """

    candidates: list[dict[str, Any]] = []
    total_trades = max(len(df), 1)
    baseline = _quality_summary(df)
    for column in [
        "atr_pct_bucket",
        "volume_ratio_bucket",
        "vwap_z_bucket",
        "delta_ratio_bucket",
        "entry_hour",
        "entry_day_name",
        "trend_context",
        "rvol_bucket",
        "atr_regime_bucket",
        "overextension_bucket",
        "taker_buy_ratio_bucket",
    ]:
        for value, group in df.groupby(column, dropna=False):
            drop = group
            keep = df[df[column] != value]
            if len(drop) < 5 or len(keep) < 20:
                continue
            drop_quality = _quality_summary(drop)
            keep_quality = _quality_summary(keep)
            dropped_ratio = len(drop) / total_trades
            pf_gain = _numeric_pf(keep_quality["profit_factor"]) - _numeric_pf(baseline["profit_factor"])
            dd_proxy = float(drop_quality["pnl"])
            score = pf_gain * 100.0 + max(-dd_proxy, 0.0) / 100.0
            if keep_quality["pnl"] <= baseline["pnl"] and pf_gain <= 0:
                continue
            candidates.append(
                {
                    "filter": f"{column} != {value}",
                    "drop_context": {column: str(value)},
                    "dropped_trades": int(len(drop)),
                    "dropped_trade_ratio": _round(dropped_ratio),
                    "drop_quality": drop_quality,
                    "keep_quality": keep_quality,
                    "baseline_quality": baseline,
                    "pf_gain": _round(pf_gain),
                    "candidate_score": _round(score),
                }
            )
    return sorted(candidates, key=lambda item: float(item["candidate_score"]), reverse=True)[:10]


def _quality_summary(df: pd.DataFrame) -> dict[str, Any]:
    pnl = pd.to_numeric(df["pnl"], errors="coerce")
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_loss = abs(float(losses.sum()))
    gross_win = float(wins.sum())
    pf: float | str = "inf" if gross_loss == 0 and gross_win > 0 else _round(gross_win / gross_loss) if gross_loss > 0 else 0.0
    return {
        "trades": int(len(df)),
        "win_rate": _round(float((pnl > 0).mean() * 100.0)) if len(df) else 0.0,
        "pnl": _round(float(pnl.sum())),
        "profit_factor": pf,
        "avg_mae_atr": _round(pd.to_numeric(df["mae_atr"], errors="coerce").mean()) if "mae_atr" in df else 0.0,
        "avg_mfe_atr": _round(pd.to_numeric(df["mfe_atr"], errors="coerce").mean()) if "mfe_atr" in df else 0.0,
    }


def _numeric_pf(value: Any) -> float:
    if value == "inf":
        return 10.0
    try:
        return float(value)
    except Exception:
        return 0.0


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 0.0
    return round(numeric, digits)


def _safe_float(value: Any) -> float | str:
    try:
        numeric = float(value)
    except Exception:
        return str(value)
    if np.isinf(numeric):
        return "inf"
    return round(numeric, 4)


def evaluate_hypothesis(df: pd.DataFrame, spec: HypothesisSpec, windows: int) -> dict[str, Any]:
    signals = generate_signals(df, spec)
    full_result = run_backtest(df, signals)
    window_results: list[dict[str, Any]] = []

    if windows > 1:
        chunk = len(df) // windows
        for idx in range(windows):
            start = idx * chunk
            end = len(df) if idx == windows - 1 else (idx + 1) * chunk
            window_df = df.iloc[start:end].copy()
            window_signals = signals.loc[window_df.index]
            summary = summarize_result(
                run_backtest(window_df, window_signals),
                n_bars=len(window_df),
                df=window_df,
            )
            window_results.append(
                {
                    "window": idx + 1,
                    "start": str(window_df.index[0]),
                    "end": str(window_df.index[-1]),
                    **summary,
                }
            )

    return {
        "name": spec.name,
        "description": spec.description,
        "params": spec.params,
        "signals": {
            "long": int((signals == "LONG").sum()),
            "short": int((signals == "SHORT").sum()),
            "total": int(signals.notna().sum()),
        },
        "full": summarize_result(full_result, n_bars=len(df), df=df),
        "windows": window_results,
    }


def build_report(symbol: str, data_dir: Path, windows: int = 6) -> dict[str, Any]:
    df = load_ohlcv(symbol, data_dir)
    results = [evaluate_hypothesis(df, spec, windows=windows) for spec in HYPOTHESES]
    ranked = sorted(
        results,
        key=lambda r: (
            float(r["full"].get("score", -999.0)),
            float(r["full"].get("total_pnl_pct", -999.0)) if "error" not in r["full"] else -999.0,
        ),
        reverse=True,
    )
    return {
        "report": "HYPOTHESIS_LAB_BASELINE_V1",
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "exit_model": BASELINE_EXIT_PARAMS,
        "risk_model": {
            "risk_per_trade": RESEARCH_RISK_PER_TRADE,
            "note": "Research risk only; used to reduce risk-of-ruin distortion while measuring signal edge.",
        },
        "hypotheses": results,
        "ranking": [r["name"] for r in ranked],
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"HYPOTHESIS_LAB_BASELINE_V1 | {report['symbol']} | {report['data']['start']} -> {report['data']['end']}")
    print("Ranking: " + ", ".join(report["ranking"]))
    for item in sorted(
        report["hypotheses"],
        key=lambda r: float(r["full"].get("score", -999.0)),
        reverse=True,
    ):
        full = item["full"]
        if "error" in full:
            print(f"  {item['name']}: ERROR {full['error']} | signals={full.get('signal_count', 0)}")
            continue
        print(
            f"  {item['name']}: score={full['score']:.4f} trades={full['total_trades']} "
            f"pnl={full['total_pnl_pct']:+.2f}% pf={full['profit_factor']} "
            f"dd={full['max_drawdown']:.2f}% wr={full['win_rate']:.1f}% "
            f"signals={item['signals']['total']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline market-hypothesis research")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "historical"))
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--save", default=str(ROOT / "analysis" / "hypothesis_lab_report.json"))
    parser.add_argument("--ledger", action="store_true", help="Write an evidence manifest under analysis/runs/")
    args = parser.parse_args()

    report = build_report(args.symbol, Path(args.data_dir), windows=max(1, int(args.windows)))
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("hypothesis_lab", args.symbol, "15m"),
            run_type="hypothesis_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/hypothesis_lab.py",
            params={"symbol": args.symbol.upper(), "windows": max(1, int(args.windows))},
            result=summarize_hypothesis_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
