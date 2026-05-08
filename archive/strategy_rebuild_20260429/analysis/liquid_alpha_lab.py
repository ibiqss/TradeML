# -*- coding: utf-8 -*-
"""Liquid-Alpha hierarchical research lab.

This lab validates a single disciplined stack:
regime -> liquidity setup -> trigger -> flow guard -> R/path validation.
It is research-only and never writes strategy candidates or live config.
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
from analysis.task_indicator_lab import _load_references, build_task_indicator_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


HORIZONS = (16, 32, 48)
HURST_WINDOW = 96
MIN_SERIOUS_SAMPLE = 80


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _empty_signals(index: pd.Index) -> pd.Series:
    return pd.Series(np.nan, index=index, dtype=object)


def _combine_signals(long_mask: pd.Series, short_mask: pd.Series, index: pd.Index) -> pd.Series:
    out = _empty_signals(index)
    out.loc[long_mask.fillna(False)] = "LONG"
    out.loc[short_mask.fillna(False)] = "SHORT"
    out.loc[long_mask.fillna(False) & short_mask.fillna(False)] = np.nan
    return out


def hurst_exponent(values: np.ndarray, min_lag: int = 2, max_lag: int = 20) -> float:
    series = np.asarray(values, dtype=float)
    series = series[np.isfinite(series)]
    if len(series) < max_lag + 5:
        return np.nan
    diffs = np.diff(series)
    if len(diffs) and np.nanstd(diffs) < 1e-9 and abs(float(series[-1] - series[0])) > 1e-9:
        return 1.0
    lags = np.arange(int(min_lag), int(max_lag) + 1)
    tau = np.array([np.std(series[lag:] - series[:-lag]) for lag in lags], dtype=float)
    valid = np.isfinite(tau) & (tau > 0)
    if valid.sum() < 5 and abs(float(series[-1] - series[0])) > 1e-9:
        return 1.0
    if valid.sum() < 5:
        return np.nan
    slope = np.polyfit(np.log(lags[valid]), np.log(tau[valid]), 1)[0]
    return float(np.clip(slope, 0.0, 1.0))


def add_hurst_regime(features: pd.DataFrame, window: int = HURST_WINDOW) -> pd.DataFrame:
    out = features.copy()
    close = pd.to_numeric(out["close"], errors="coerce")
    out[f"hurst_{window}"] = close.rolling(int(window), min_periods=int(window)).apply(hurst_exponent, raw=True)
    out["hurst_regime"] = "neutral"
    out.loc[out[f"hurst_{window}"] > 0.55, "hurst_regime"] = "trend"
    out.loc[out[f"hurst_{window}"] < 0.45, "hurst_regime"] = "mean_reversion"
    return out


def build_liquid_alpha_frame(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> pd.DataFrame:
    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    refs = _load_references(data_dir)
    features = build_task_indicator_frame(df, refs)
    features = add_mtf_context(features, df)
    features = add_liquidity_context(features)
    return add_hurst_regime(features)


def _liquidity_setup(features: pd.DataFrame, reclaim_bars: int = 3) -> pd.Series:
    from analysis.raw_price_anomaly_lab import detect_liquidity_sweep_reclaim

    return detect_liquidity_sweep_reclaim(features, reclaim_bars=reclaim_bars)


def _fvg_reclaim_trigger(features: pd.DataFrame, max_age: int = 12) -> pd.Series:
    idx = features.index
    high = pd.to_numeric(features["high"], errors="coerce")
    low = pd.to_numeric(features["low"], errors="coerce")
    close = pd.to_numeric(features["close"], errors="coerce")
    open_ = pd.to_numeric(features["open"], errors="coerce")
    close_location = pd.to_numeric(features.get("close_location_pct", pd.Series(np.nan, index=idx)), errors="coerce")
    long_mask = pd.Series(False, index=idx)
    short_mask = pd.Series(False, index=idx)
    active_bull: list[tuple[int, float]] = []
    active_bear: list[tuple[int, float]] = []
    for pos in range(2, len(features)):
        if low.iloc[pos] > high.iloc[pos - 2]:
            active_bull.append((pos, float((low.iloc[pos] + high.iloc[pos - 2]) / 2.0)))
        if high.iloc[pos] < low.iloc[pos - 2]:
            active_bear.append((pos, float((low.iloc[pos - 2] + high.iloc[pos]) / 2.0)))

        next_bull = []
        for created, mid in active_bull:
            age = pos - created
            if age <= 0:
                next_bull.append((created, mid))
            elif age <= int(max_age) and low.iloc[pos] <= mid <= high.iloc[pos]:
                if close.iloc[pos] > open_.iloc[pos] and close_location.iloc[pos] >= 0.55:
                    long_mask.iloc[pos] = True
            elif age <= int(max_age):
                next_bull.append((created, mid))
        active_bull = next_bull

        next_bear = []
        for created, mid in active_bear:
            age = pos - created
            if age <= 0:
                next_bear.append((created, mid))
            elif age <= int(max_age) and low.iloc[pos] <= mid <= high.iloc[pos]:
                if close.iloc[pos] < open_.iloc[pos] and close_location.iloc[pos] <= 0.45:
                    short_mask.iloc[pos] = True
            elif age <= int(max_age):
                next_bear.append((created, mid))
        active_bear = next_bear
    return _combine_signals(long_mask, short_mask, idx)


def _engulfing_trigger(features: pd.DataFrame) -> pd.Series:
    idx = features.index
    open_ = pd.to_numeric(features["open"], errors="coerce")
    high = pd.to_numeric(features["high"], errors="coerce")
    low = pd.to_numeric(features["low"], errors="coerce")
    close = pd.to_numeric(features["close"], errors="coerce")
    close_location = pd.to_numeric(features.get("close_location_pct", pd.Series(np.nan, index=idx)), errors="coerce")
    bullish = ((open_ <= close.shift(1)) & (close >= open_.shift(1)) & (close > open_)) | (close > high.shift(1))
    bearish = ((open_ >= close.shift(1)) & (close <= open_.shift(1)) & (close < open_)) | (close < low.shift(1))
    return _combine_signals(bullish & (close_location >= 0.60), bearish & (close_location <= 0.40), idx)


def _trigger_after_setup(setup: pd.Series, trigger: pd.Series, max_bars_after_setup: int = 12) -> pd.Series:
    idx = setup.index
    out = _empty_signals(idx)
    active_setup: dict[str, int] = {}
    for pos, ts in enumerate(idx):
        side = setup.iloc[pos]
        if side in {"LONG", "SHORT"}:
            active_setup[str(side)] = pos
        trig = trigger.iloc[pos]
        if trig in {"LONG", "SHORT"}:
            setup_pos = active_setup.get(str(trig))
            if setup_pos is not None and 0 <= pos - setup_pos <= int(max_bars_after_setup):
                out.iloc[pos] = trig
    return out


def _flow_guard(features: pd.DataFrame, signals: pd.Series, min_participation: float = 1.5) -> pd.Series:
    out = signals.copy()
    taker = pd.to_numeric(features.get("taker_buy_ratio", pd.Series(np.nan, index=features.index)), errors="coerce")
    participation = pd.to_numeric(features.get("participation_score", pd.Series(np.nan, index=features.index)), errors="coerce")
    long_ok = (taker > 0.55) & (participation > float(min_participation))
    short_ok = (taker < 0.45) & (participation > float(min_participation))
    out.loc[(out == "LONG") & ~long_ok] = np.nan
    out.loc[(out == "SHORT") & ~short_ok] = np.nan
    return out


def generate_liquid_alpha_signals(features: pd.DataFrame) -> pd.Series:
    trend_ok = features.get("hurst_regime", pd.Series("neutral", index=features.index)).eq("trend")
    setup = _liquidity_setup(features)
    trigger = _fvg_reclaim_trigger(features)
    engulf = _engulfing_trigger(features)
    trigger = trigger.where(trigger.notna(), engulf)
    signals = _trigger_after_setup(setup, trigger)
    signals.loc[~trend_ok] = np.nan
    return _flow_guard(features, signals)


def _validation_slice(index: pd.Index, holdout_days: int = 90) -> pd.Index:
    cutoff = pd.Timestamp(index.max()) - pd.Timedelta(days=int(holdout_days))
    return index[index >= cutoff]


def _event_rows(
    df: pd.DataFrame,
    features: pd.DataFrame,
    signals: pd.Series,
    *,
    atr_buffer: float = 0.15,
    lookback: int = 16,
    target_r: float = 1.5,
    stress_cost_bps: float = 18.0,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    idx = df.index
    active = signals.dropna()
    locs = idx.get_indexer(active.index)
    for (ts, side), signal_loc in zip(active.items(), locs):
        entry_loc = signal_loc + 1
        if side not in {"LONG", "SHORT"} or signal_loc < 0 or entry_loc + max(HORIZONS) >= len(df):
            continue
        entry = float(df["open"].iloc[entry_loc])
        atr = float(features.get("atr_14", pd.Series(np.nan, index=features.index)).iloc[signal_loc])
        if not np.isfinite(entry) or not np.isfinite(atr) or entry <= 0 or atr <= 0:
            continue
        start = max(0, signal_loc - int(lookback))
        if side == "LONG":
            wick = float(df["low"].iloc[start : signal_loc + 1].min())
            stop = wick - atr * float(atr_buffer)
            risk = entry - stop
        else:
            wick = float(df["high"].iloc[start : signal_loc + 1].max())
            stop = wick + atr * float(atr_buffer)
            risk = stop - entry
        if risk <= 0:
            continue
        risk_bps = risk / entry * 10000.0
        row: dict[str, Any] = {
            "signal_time": ts,
            "entry_time": idx[entry_loc],
            "side": side,
            "entry_price": entry,
            "stop_price": stop,
            "risk_bps": _round(risk_bps),
            "stress_cost_r": _round(float(stress_cost_bps) / risk_bps) if risk_bps > 0 else 0.0,
        }
        for horizon in HORIZONS:
            segment = df.iloc[entry_loc : entry_loc + int(horizon) + 1]
            if side == "LONG":
                favorable_r_path = (segment["high"].astype(float) - entry) / risk
                adverse_r_path = (entry - segment["low"].astype(float)) / risk
                close_r = (float(segment["close"].iloc[-1]) - entry) / risk
            else:
                favorable_r_path = (entry - segment["low"].astype(float)) / risk
                adverse_r_path = (segment["high"].astype(float) - entry) / risk
                close_r = (entry - float(segment["close"].iloc[-1])) / risk
            first_target = next((i for i, value in enumerate(favorable_r_path) if value >= float(target_r)), None)
            first_stop = next((i for i, value in enumerate(adverse_r_path) if value >= 1.0), None)
            if first_target is not None and (first_stop is None or first_target <= first_stop):
                outcome_r = float(target_r)
            elif first_stop is not None:
                outcome_r = -1.0
            else:
                outcome_r = float(np.clip(close_r, -1.0, float(target_r)))
            row[f"mfe_r_{horizon}"] = _round(favorable_r_path.max())
            row[f"mae_r_{horizon}"] = _round(adverse_r_path.max())
            row[f"hit_{target_r}r_before_stop_{horizon}"] = bool(first_target is not None and (first_stop is None or first_target <= first_stop))
            row[f"outcome_r_{horizon}"] = _round(outcome_r)
            row[f"stress_outcome_r_{horizon}"] = _round(outcome_r - row["stress_cost_r"])
        rows.append(row)
    events = pd.DataFrame(rows)
    for col in [col for col in events.columns if col.startswith("hit_")]:
        events[col] = events[col].astype(object)
    return events


def _summarize_events(events: pd.DataFrame, horizon: int = 48) -> dict[str, Any]:
    if events.empty:
        return {"sample": 0, "expectancy_r": 0.0, "profit_factor": 0.0, "win_rate": 0.0}
    returns = pd.to_numeric(events[f"outcome_r_{horizon}"], errors="coerce").dropna()
    stress_returns = pd.to_numeric(events[f"stress_outcome_r_{horizon}"], errors="coerce").dropna()
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    gross_profit = float(wins.sum()) if not wins.empty else 0.0
    gross_loss = abs(float(losses.sum())) if not losses.empty else 0.0
    pf: float | str = "inf" if gross_loss == 0 and gross_profit > 0 else (0.0 if gross_loss == 0 else _round(gross_profit / gross_loss))
    win_rate = float((returns > 0).mean() * 100.0) if not returns.empty else 0.0
    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
    expectancy = (win_rate / 100.0 * avg_win) - ((1.0 - win_rate / 100.0) * avg_loss)
    return {
        "sample": int(len(events)),
        "side_counts": {str(k): int(v) for k, v in events["side"].value_counts().to_dict().items()},
        "profit_factor": pf,
        "win_rate": _round(win_rate),
        "avg_win_r": _round(avg_win),
        "avg_loss_r": _round(avg_loss),
        "expectancy_r": _round(expectancy),
        "stress_expectancy_r": _round(stress_returns.mean()) if not stress_returns.empty else 0.0,
        "avg_mfe_r": _round(pd.to_numeric(events[f"mfe_r_{horizon}"], errors="coerce").mean()),
        "avg_mae_r": _round(pd.to_numeric(events[f"mae_r_{horizon}"], errors="coerce").mean()),
        "target_before_stop_rate": _round(pd.Series(events[f"hit_1.5r_before_stop_{horizon}"]).mean() * 100.0),
    }


def _max_drawdown_pct(returns_r: np.ndarray, risk_pct: float = 1.0) -> float:
    equity = 100.0
    peak = equity
    worst = 0.0
    for value in returns_r:
        if not np.isfinite(value):
            continue
        equity *= 1.0 + (float(value) * float(risk_pct) / 100.0)
        peak = max(peak, equity)
        if peak > 0:
            worst = max(worst, (peak - equity) / peak * 100.0)
    return _round(worst)


def analyze_path_quality(events: pd.DataFrame, horizon: int = 48) -> dict[str, Any]:
    if events.empty:
        return {"sample": 0, "decision": "INSUFFICIENT_SAMPLE"}
    mae = pd.to_numeric(events[f"mae_r_{horizon}"], errors="coerce").dropna()
    mfe = pd.to_numeric(events[f"mfe_r_{horizon}"], errors="coerce").dropna()
    outcomes = pd.to_numeric(events[f"outcome_r_{horizon}"], errors="coerce").dropna()
    winners = events.loc[outcomes[outcomes > 0].index] if not outcomes.empty else pd.DataFrame()
    winner_mae = pd.to_numeric(winners[f"mae_r_{horizon}"], errors="coerce").dropna() if not winners.empty else pd.Series(dtype=float)
    near_stop_rate = float((mae >= 0.80).mean() * 100.0) if not mae.empty else 0.0
    winner_near_stop_rate = float((winner_mae >= 0.80).mean() * 100.0) if not winner_mae.empty else 0.0
    p75_mae = float(np.percentile(mae, 75)) if not mae.empty else 0.0
    decision = "PATH_OK"
    if p75_mae >= 1.0 or winner_near_stop_rate >= 35.0:
        decision = "CLIFF_EDGE_PATH"
    elif near_stop_rate >= 45.0:
        decision = "FRAGILE_PATH"
    return {
        "sample": int(len(events)),
        "avg_mfe_r": _round(mfe.mean()) if not mfe.empty else 0.0,
        "avg_mae_r": _round(mae.mean()) if not mae.empty else 0.0,
        "p75_mae_r": _round(p75_mae),
        "p90_mae_r": _round(np.percentile(mae, 90)) if not mae.empty else 0.0,
        "near_stop_rate": _round(near_stop_rate),
        "winner_near_stop_rate": _round(winner_near_stop_rate),
        "decision": decision,
    }


def analyze_walk_forward(events: pd.DataFrame, windows: int = 6, horizon: int = 48) -> dict[str, Any]:
    if events.empty or len(events) < 2:
        return {"windows": [], "positive_oos_windows": 0, "median_retention": 0.0, "decision": "INSUFFICIENT_SAMPLE"}
    ordered = events.sort_values("signal_time").reset_index(drop=True)
    chunks = [chunk for chunk in np.array_split(ordered.index, max(2, int(windows))) if len(chunk)]
    rows: list[dict[str, Any]] = []
    retentions: list[float] = []
    for idx in range(1, len(chunks)):
        train = ordered.loc[np.concatenate([np.asarray(chunk) for chunk in chunks[:idx]])]
        test = ordered.loc[chunks[idx]]
        train_summary = _summarize_events(train, horizon)
        test_summary = _summarize_events(test, horizon)
        train_exp = float(train_summary.get("expectancy_r", 0.0) or 0.0)
        test_exp = float(test_summary.get("expectancy_r", 0.0) or 0.0)
        retention = test_exp / train_exp if train_exp > 0 else 0.0
        retentions.append(retention)
        rows.append(
            {
                "window": idx,
                "train_sample": train_summary.get("sample", 0),
                "oos_sample": test_summary.get("sample", 0),
                "train_expectancy_r": _round(train_exp),
                "oos_expectancy_r": _round(test_exp),
                "oos_profit_factor": test_summary.get("profit_factor"),
                "retention_ratio": _round(retention),
            }
        )
    positive_oos = sum(1 for row in rows if float(row.get("oos_expectancy_r", 0.0) or 0.0) > 0)
    median_retention = float(np.median(retentions)) if retentions else 0.0
    final_retention = float(retentions[-1]) if retentions else 0.0
    if len(events) < MIN_SERIOUS_SAMPLE:
        decision = "INSUFFICIENT_SAMPLE"
    elif median_retention < 0.50 or final_retention < 0.50:
        decision = "OVERFIT_RISK"
    elif median_retention > 0.70 and positive_oos >= max(1, int(np.ceil(len(rows) * 0.60))):
        decision = "WFA_PASS"
    else:
        decision = "WFA_WEAK"
    return {
        "windows": rows,
        "positive_oos_windows": int(positive_oos),
        "median_retention": _round(median_retention),
        "final_retention": _round(final_retention),
        "decision": decision,
        "rule": "OOS expectancy should retain at least 50-70% of prior in-sample expectancy.",
    }


def run_monte_carlo_on_events(
    events: pd.DataFrame,
    n_sims: int = 1000,
    seed: int = 42,
    horizon: int = 48,
    risk_pct: float = 1.0,
) -> dict[str, Any]:
    returns = pd.to_numeric(events.get(f"stress_outcome_r_{horizon}", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(returns) == 0:
        return {"sample": 0, "decision": "INSUFFICIENT_SAMPLE"}
    rng = np.random.default_rng(int(seed))
    final_returns = np.empty(int(n_sims), dtype=float)
    max_dds = np.empty(int(n_sims), dtype=float)
    for i in range(int(n_sims)):
        sample = rng.choice(returns, size=len(returns), replace=True)
        final_returns[i] = float(np.sum(sample))
        max_dds[i] = _max_drawdown_pct(sample, risk_pct=risk_pct)
    p95_dd = float(np.percentile(max_dds, 95))
    decision = "MC_PASS" if p95_dd < 50.0 and float(np.percentile(final_returns, 5)) > 0 else "MC_FAIL"
    return {
        "sample": int(len(returns)),
        "simulations": int(n_sims),
        "seed": int(seed),
        "risk_pct_per_trade": float(risk_pct),
        "p5_total_r": _round(np.percentile(final_returns, 5)),
        "median_total_r": _round(np.percentile(final_returns, 50)),
        "p95_total_r": _round(np.percentile(final_returns, 95)),
        "p95_max_drawdown_pct": _round(p95_dd),
        "profitable_simulation_rate": _round(float(np.mean(final_returns > 0) * 100.0)),
        "decision": decision,
        "rule": "Reject if p95 max drawdown >= 50% or worst 5% total-R is not positive.",
    }


def random_walk_p_value(events: pd.DataFrame, n_sims: int = 2000, seed: int = 42, horizon: int = 48) -> dict[str, Any]:
    returns = pd.to_numeric(events.get(f"outcome_r_{horizon}", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(returns) == 0:
        return {"sample": 0, "p_value": 1.0, "decision": "INSUFFICIENT_SAMPLE"}
    observed = float(np.mean(returns))
    magnitudes = np.abs(returns)
    rng = np.random.default_rng(int(seed))
    null_means = np.empty(int(n_sims), dtype=float)
    for i in range(int(n_sims)):
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(magnitudes), replace=True)
        null_means[i] = float(np.mean(magnitudes * signs))
    p_value = float((np.sum(null_means >= observed) + 1.0) / (len(null_means) + 1.0))
    return {
        "sample": int(len(returns)),
        "observed_expectancy_r": _round(observed),
        "null_p95_expectancy_r": _round(np.percentile(null_means, 95)),
        "p_value": _round(p_value, 6),
        "decision": "SIGNIFICANT" if p_value < 0.05 and len(returns) >= MIN_SERIOUS_SAMPLE else "NOT_SIGNIFICANT",
        "rule": "p-value must be < 0.05 with at least 80 independent events.",
    }


def _engineering_decision(
    *,
    full: dict[str, Any],
    holdout: dict[str, Any],
    walk_forward: dict[str, Any],
    monte_carlo: dict[str, Any],
    path_quality: dict[str, Any],
    significance: dict[str, Any],
) -> str:
    pf = holdout.get("profit_factor")
    numeric_pf = 999.0 if pf == "inf" else float(pf or 0.0)
    if int(full.get("sample", 0) or 0) < MIN_SERIOUS_SAMPLE:
        return "REJECT_INSUFFICIENT_SAMPLE"
    if significance.get("decision") != "SIGNIFICANT":
        return "REJECT_NOT_STATISTICALLY_SIGNIFICANT"
    if walk_forward.get("decision") != "WFA_PASS":
        return "REJECT_WFA_CONFIDENCE_GAP"
    if monte_carlo.get("decision") != "MC_PASS":
        return "REJECT_MONTE_CARLO_RISK"
    if path_quality.get("decision") != "PATH_OK":
        return "REJECT_PATH_FRAGILITY"
    if int(holdout.get("sample", 0) or 0) >= MIN_SERIOUS_SAMPLE and numeric_pf >= 1.30 and float(holdout.get("stress_expectancy_r", 0.0) or 0.0) > 0:
        return "LIMITED_SUCCESS"
    return "RESEARCH_MORE"


def evaluate_liquid_alpha(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, holdout_days: int = 90) -> dict[str, Any]:
    events = _event_rows(df, features, signals)
    holdout_index = _validation_slice(df.index, holdout_days)
    holdout_events = events[events["signal_time"].isin(holdout_index)] if not events.empty else events
    full = _summarize_events(events)
    holdout = _summarize_events(holdout_events)
    walk_forward = analyze_walk_forward(events)
    monte_carlo = run_monte_carlo_on_events(events)
    path_quality = analyze_path_quality(events)
    significance = random_walk_p_value(events)
    decision = _engineering_decision(
        full=full,
        holdout=holdout,
        walk_forward=walk_forward,
        monte_carlo=monte_carlo,
        path_quality=path_quality,
        significance=significance,
    )
    return {
        "events": events,
        "full": full,
        "holdout_90d": holdout,
        "walk_forward": walk_forward,
        "monte_carlo": monte_carlo,
        "path_quality": path_quality,
        "statistical_significance": significance,
        "decision": decision,
        "criteria": {
            "minimum_independent_events": MIN_SERIOUS_SAMPLE,
            "holdout_pf": ">=1.30",
            "holdout_sample": ">=80",
            "stress_expectancy_r": ">0",
            "wfa_retention": ">=0.50, ideally >=0.70",
            "monte_carlo_p95_drawdown": "<50%",
            "p_value": "<0.05",
            "path_quality": "not cliff-edge",
        },
    }


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    features = build_liquid_alpha_frame(symbol, data_dir)
    signals = generate_liquid_alpha_signals(features)
    evaluation = evaluate_liquid_alpha(df, features, signals)
    return {
        "schema_version": "liquid_alpha_lab_v1",
        "report": "SOL_LIQUID_ALPHA_HIERARCHICAL_VALIDATION_V1",
        "generated_at_utc": utc_run_id("liquid_alpha_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "legacy_combo_scope": False,
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "stack": {
            "regime": "hurst_96 > 0.55 trend mode",
            "setup": "contextual liquidity sweep and reclaim",
            "trigger": "FVG reclaim or engulfing after setup",
            "flow_guard": "LONG taker_buy_ratio > 0.55 / SHORT < 0.45 and participation_score > 1.5",
            "risk": "wick extreme plus 0.15 ATR buffer",
            "validation": "last 90 days holdout with 0.10% slippage plus taker fee stress proxy",
        },
        "liquidity_context_readiness": build_liquidity_context_readiness_report(features),
        "signals": {"total": int(signals.notna().sum()), "long": int((signals == "LONG").sum()), "short": int((signals == "SHORT").sum())},
        "evaluation": {k: v for k, v in evaluation.items() if k != "events"},
    }


def summarize_liquid_alpha_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "signals": report.get("signals"),
        "decision": report.get("evaluation", {}).get("decision"),
        "holdout_90d": report.get("evaluation", {}).get("holdout_90d"),
    }


def print_summary(report: dict[str, Any]) -> None:
    evaluation = report["evaluation"]
    print(f"{report['report']} | {report['symbol']} | decision={evaluation['decision']} signals={report['signals']}")
    print(f"  full={evaluation['full']}")
    print(f"  holdout_90d={evaluation['holdout_90d']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL Liquid-Alpha hierarchical research lab")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--save", default="analysis/reports/liquid_alpha_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("liquid_alpha_lab", args.symbol, "15m"),
            run_type="liquid_alpha_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/liquid_alpha_lab.py",
            params={"symbol": args.symbol.upper()},
            result=summarize_liquid_alpha_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
