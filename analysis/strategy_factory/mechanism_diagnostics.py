# -*- coding: utf-8 -*-
"""Forward diagnostics for reviewed mechanisms.

Diagnostics happen before strategy construction: no entries, no exits, no
position sizing. The goal is to decide whether a mechanism behaves differently
from null timing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.futures_context_features import add_futures_context  # noqa: E402
from analysis.microstructure_features import add_microstructure_context  # noqa: E402
from analysis.microstructure_features import build_microstructure_readiness_report  # noqa: E402
from analysis.strategy_factory.mechanism import NextAction, load_mechanisms  # noqa: E402
from analysis.strategy_factory.mechanism_review import build_report as build_review_report  # noqa: E402
from analysis.strategy_factory.research_contracts import (  # noqa: E402
    mechanism_artifact_hash,
    validate_report_contract,
)
from analysis.strategy_factory.residual_alpha import (  # noqa: E402
    build_residual_frame,
    generate_residual_mean_reversion_signals,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402


DEFAULT_MECHANISM_DIR = Path("analysis/strategy_factory/mechanisms")
DEFAULT_REVIEW_REPORT = Path("analysis/reports/mechanism_review_report.json")
DEFAULT_REPORT = Path("analysis/reports/mechanism_diagnostics_report.json")
DEFAULT_FUTURES_CONTEXT_DIR = Path("data/futures_context")
DEFAULT_MICROSTRUCTURE_DIR = Path("data/microstructure")
DEFAULT_HORIZONS = (1, 2, 4, 8, 16, 32)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value


def _ensure_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out.sort_index()


def _ensure_event_index(events: pd.Series) -> pd.Series:
    out = events.copy()
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out.sort_index()


def load_feature_frame(
    symbol: str,
    data_dir: str | Path,
    futures_context_dir: str | Path = DEFAULT_FUTURES_CONTEXT_DIR,
    microstructure_dir: str | Path = DEFAULT_MICROSTRUCTURE_DIR,
) -> pd.DataFrame:
    raw = load_historical_ohlcv(symbol, Path(data_dir), timeframe="1h", index=True)
    features = build_feature_frame(raw)
    with_futures = add_futures_context(features, symbol=symbol, context_dir=futures_context_dir)
    return add_microstructure_context(with_futures, symbol=symbol, context_dir=microstructure_dir)


def load_review_actions(
    symbol: str,
    data_dir: str | Path,
    mechanism_dir: str | Path,
    review_report_path: str | Path = DEFAULT_REVIEW_REPORT,
) -> dict[str, dict[str, Any]]:
    path = Path(review_report_path)
    if path.exists():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
    else:
        report = build_review_report(symbol=symbol, data_dir=data_dir, mechanism_dir=mechanism_dir)
    ok, _reason = validate_report_contract(
        report,
        "mechanism_review_v1",
        symbol=symbol,
        timeframe="1h",
    )
    if not ok:
        return {}
    actions: dict[str, dict[str, Any]] = {}
    for row in report.get("reviews", []):
        actions[str(row.get("mechanism_id"))] = {
            "next_action": str(row.get("next_action")),
            "mechanism_sha256": row.get("mechanism_sha256"),
        }
    return actions


def build_btc_sol_lag_events(
    sol_features: pd.DataFrame,
    btc_df: pd.DataFrame,
    *,
    lookback: int = 4,
    btc_impulse_bps: float = 60.0,
    lag_fraction: float = 0.55,
) -> pd.Series:
    """Detect BTC impulse events where SOL has underreacted so far."""

    sol = _ensure_index(sol_features)
    btc = _ensure_index(btc_df).reindex(sol.index).ffill()
    btc_ret_bps = (btc["close"] / btc["close"].shift(lookback) - 1.0) * 10000.0
    sol_ret_bps = (sol["close"] / sol["close"].shift(lookback) - 1.0) * 10000.0

    long_event = (
        btc_ret_bps.ge(btc_impulse_bps)
        & sol_ret_bps.ge(0.0)
        & sol_ret_bps.le(btc_ret_bps * lag_fraction)
        & sol["atr_regime_bucket"].ne("extreme")
    )
    short_event = (
        btc_ret_bps.le(-btc_impulse_bps)
        & sol_ret_bps.le(0.0)
        & sol_ret_bps.ge(btc_ret_bps * lag_fraction)
        & sol["atr_regime_bucket"].ne("extreme")
    )

    events = pd.Series(index=sol.index, dtype=object)
    events.loc[long_event & ~short_event] = "LONG"
    events.loc[short_event & ~long_event] = "SHORT"
    return events


def build_funding_extreme_reversion_events(features: pd.DataFrame) -> pd.Series:
    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    bucket = frame.get("funding_extreme_bucket", pd.Series("unknown", index=frame.index)).astype(str)
    funding = pd.to_numeric(frame.get("funding_rate", pd.Series(np.nan, index=frame.index)), errors="coerce")
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    delta = pd.to_numeric(frame.get("delta_ratio", pd.Series(np.nan, index=frame.index)), errors="coerce")

    long_ok = (
        bucket.eq("negative_extreme")
        & funding.lt(0)
        & close_location.ge(0.45)
        & delta.ge(-0.30)
    )
    short_ok = (
        bucket.eq("positive_extreme")
        & funding.gt(0)
        & close_location.le(0.55)
        & delta.le(0.30)
    )
    events.loc[long_ok & ~short_ok] = "LONG"
    events.loc[short_ok & ~long_ok] = "SHORT"
    return events


def build_premium_dislocation_snapback_events(features: pd.DataFrame) -> pd.Series:
    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    bucket = frame.get("premium_pressure_bucket", pd.Series("unknown", index=frame.index)).astype(str)
    basis_z = pd.to_numeric(frame.get("premium_basis_z_96", pd.Series(np.nan, index=frame.index)), errors="coerce")
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    delta = pd.to_numeric(frame.get("delta_ratio", pd.Series(np.nan, index=frame.index)), errors="coerce")
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")

    long_ok = (
        bucket.eq("negative_extreme")
        & basis_z.le(-1.5)
        & close_location.ge(0.55)
        & delta.ge(-0.20)
        & non_extreme_vol
    )
    short_ok = (
        bucket.eq("positive_extreme")
        & basis_z.ge(1.5)
        & close_location.le(0.45)
        & delta.le(0.20)
        & non_extreme_vol
    )
    events.loc[long_ok & ~short_ok] = "LONG"
    events.loc[short_ok & ~long_ok] = "SHORT"
    return events


def build_premium_breakout_acceptance_events(features: pd.DataFrame) -> pd.Series:
    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    basis = pd.to_numeric(frame.get("premium_basis_bps", pd.Series(np.nan, index=frame.index)), errors="coerce")
    basis_delta_4 = basis.diff(4)
    breakout_up = frame.get("breakout_up_20", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    breakout_down = frame.get("breakout_down_20", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")

    long_ok = breakout_up & basis.gt(0) & basis_delta_4.gt(0.5) & close_location.ge(0.55) & non_extreme_vol
    short_ok = breakout_down & basis.lt(0) & basis_delta_4.lt(-0.5) & close_location.le(0.45) & non_extreme_vol
    events.loc[long_ok & ~short_ok] = "LONG"
    events.loc[short_ok & ~long_ok] = "SHORT"
    return events


def build_premium_price_divergence_reversal_events(features: pd.DataFrame) -> pd.Series:
    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    basis = pd.to_numeric(frame.get("premium_basis_bps", pd.Series(np.nan, index=frame.index)), errors="coerce")
    basis_delta_4 = basis.diff(4)
    price_ret_4_bps = frame["close"].pct_change(4) * 10000.0
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")

    long_ok = price_ret_4_bps.le(-50.0) & basis_delta_4.gt(0.5) & close_location.ge(0.45) & non_extreme_vol
    short_ok = price_ret_4_bps.ge(50.0) & basis_delta_4.lt(-0.5) & close_location.le(0.55) & non_extreme_vol
    events.loc[long_ok & ~short_ok] = "LONG"
    events.loc[short_ok & ~long_ok] = "SHORT"
    return events


def build_perp_pressure_failed_acceptance_unwind_events(features: pd.DataFrame) -> pd.Series:
    """Detect failed price acceptance after extreme perp-pressure context.

    This is intentionally a proxy, not a liquidation/forced-flow claim. The
    event requires closed-bar evidence of pressure, failed acceptance, and
    pressure release on the same decision bar.
    """

    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    basis = pd.to_numeric(frame.get("premium_basis_bps", pd.Series(np.nan, index=frame.index)), errors="coerce")
    basis_z = pd.to_numeric(frame.get("premium_basis_z_96", pd.Series(np.nan, index=frame.index)), errors="coerce")
    mark_basis = pd.to_numeric(frame.get("mark_index_basis_bps", pd.Series(np.nan, index=frame.index)), errors="coerce")
    mark_z = pd.to_numeric(frame.get("mark_index_basis_z_96", pd.Series(np.nan, index=frame.index)), errors="coerce")
    delta = pd.to_numeric(frame.get("delta_ratio", pd.Series(np.nan, index=frame.index)), errors="coerce")
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    upper_wick = pd.to_numeric(frame.get("upper_wick_to_range", pd.Series(np.nan, index=frame.index)), errors="coerce")
    lower_wick = pd.to_numeric(frame.get("lower_wick_to_range", pd.Series(np.nan, index=frame.index)), errors="coerce")
    participation = pd.to_numeric(frame.get("participation_score", pd.Series(np.nan, index=frame.index)), errors="coerce")

    ready = frame.get("perp_pressure_context_ready", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    ready &= frame.get("premium_available", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")

    prior_high = frame["high"].shift(1).rolling(20, min_periods=20).max()
    prior_low = frame["low"].shift(1).rolling(20, min_periods=20).min()
    basis_delta_2 = basis.diff(2)
    mark_delta_2 = mark_basis.diff(2)

    positive_pressure = basis.gt(0) & basis_z.ge(1.5) & mark_basis.gt(0) & mark_z.ge(0.75)
    negative_pressure = basis.lt(0) & basis_z.le(-1.5) & mark_basis.lt(0) & mark_z.le(-0.75)

    failed_up_acceptance = (
        frame["high"].ge(prior_high)
        & frame["close"].le(prior_high)
        & close_location.le(0.45)
        & upper_wick.ge(0.25)
    )
    failed_down_acceptance = (
        frame["low"].le(prior_low)
        & frame["close"].ge(prior_low)
        & close_location.ge(0.55)
        & lower_wick.ge(0.25)
    )

    pressure_release_short = basis_delta_2.le(-0.10) & mark_delta_2.le(0.0) & delta.le(0.05)
    pressure_release_long = basis_delta_2.ge(0.10) & mark_delta_2.ge(0.0) & delta.ge(-0.05)
    enough_participation = participation.ge(0.80)

    short_ok = (
        ready
        & non_extreme_vol
        & positive_pressure
        & failed_up_acceptance
        & pressure_release_short
        & enough_participation
    )
    long_ok = (
        ready
        & non_extreme_vol
        & negative_pressure
        & failed_down_acceptance
        & pressure_release_long
        & enough_participation
    )
    events.loc[long_ok & ~short_ok] = "LONG"
    events.loc[short_ok & ~long_ok] = "SHORT"
    return events


def build_large_sell_absorption_reclaim_events(features: pd.DataFrame) -> pd.Series:
    """Detect lower-level reclaim while large aggTrade flow is sell-dominant.

    The mechanism is not "large sells are bullish". It is: large sell notional
    appeared on a level sweep, yet the closed candle reclaimed the prior level.
    That is the observable pressure/release pair we can test without pretending
    to have liquidation labels.
    """

    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    ready = frame.get("micro_large_flow_context_ready", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    large_share = pd.to_numeric(frame.get("micro_large_trade_share_10k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    large_delta = pd.to_numeric(frame.get("micro_large_delta_ratio_10k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    large_delta_50k = pd.to_numeric(frame.get("micro_large_delta_ratio_50k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    rvol = pd.to_numeric(frame.get("rvol_20", pd.Series(np.nan, index=frame.index)), errors="coerce")
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")
    prior_low = frame["low"].shift(1).rolling(20, min_periods=20).min()

    lower_sweep_reclaim = frame["low"].le(prior_low) & frame["close"].ge(prior_low)
    large_sell_pressure = large_share.ge(0.18) & large_delta.le(-0.10) & large_delta_50k.le(0.03)
    release_close = close_location.ge(0.55) & rvol.ge(0.70)
    long_ok = ready & non_extreme_vol & lower_sweep_reclaim & large_sell_pressure & release_close
    events.loc[long_ok] = "LONG"
    return events


def build_large_buy_exhaustion_reject_events(features: pd.DataFrame) -> pd.Series:
    """Detect upper-level rejection while large aggTrade flow is buy-dominant."""

    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    ready = frame.get("micro_large_flow_context_ready", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    large_share = pd.to_numeric(frame.get("micro_large_trade_share_10k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    large_delta = pd.to_numeric(frame.get("micro_large_delta_ratio_10k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    large_delta_50k = pd.to_numeric(frame.get("micro_large_delta_ratio_50k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    rvol = pd.to_numeric(frame.get("rvol_20", pd.Series(np.nan, index=frame.index)), errors="coerce")
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")
    prior_high = frame["high"].shift(1).rolling(20, min_periods=20).max()

    upper_sweep_reject = frame["high"].ge(prior_high) & frame["close"].le(prior_high)
    large_buy_pressure = large_share.ge(0.18) & large_delta.ge(0.10) & large_delta_50k.ge(-0.03)
    rejection_close = close_location.le(0.45) & rvol.ge(0.70)
    short_ok = ready & non_extreme_vol & upper_sweep_reject & large_buy_pressure & rejection_close
    events.loc[short_ok] = "SHORT"
    return events


def build_large_flow_breakout_acceptance_events(features: pd.DataFrame) -> pd.Series:
    """Detect breakout acceptance only when large-trade flow agrees."""

    frame = _ensure_index(features)
    events = pd.Series(index=frame.index, dtype=object)
    required = [
        "micro_large_flow_context_ready",
        "micro_large_trade_share_10k",
        "micro_large_delta_ratio_10k",
        "micro_max_trade_quote_z_96",
        "close_location_pct",
        "breakout_participation_score",
        "range_expansion_ratio",
        "breakout_up_20",
        "breakout_down_20",
        "atr_regime_bucket",
    ]
    if any(col not in frame.columns for col in required):
        return events
    ready = frame.get("micro_large_flow_context_ready", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    large_share = pd.to_numeric(frame.get("micro_large_trade_share_10k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    large_delta = pd.to_numeric(frame.get("micro_large_delta_ratio_10k", pd.Series(np.nan, index=frame.index)), errors="coerce")
    large_size_z = pd.to_numeric(frame.get("micro_max_trade_quote_z_96", pd.Series(np.nan, index=frame.index)), errors="coerce")
    close_location = pd.to_numeric(frame.get("close_location_pct", pd.Series(np.nan, index=frame.index)), errors="coerce")
    participation = pd.to_numeric(frame["breakout_participation_score"], errors="coerce")
    range_expansion = pd.to_numeric(frame["range_expansion_ratio"], errors="coerce")
    breakout_up = frame["breakout_up_20"].fillna(False).astype(bool)
    breakout_down = frame["breakout_down_20"].fillna(False).astype(bool)
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")

    meaningful_large_flow = large_share.ge(0.15) & large_size_z.ge(-0.50)
    healthy_expansion = range_expansion.le(2.50)
    long_ok = (
        ready
        & non_extreme_vol
        & breakout_up
        & meaningful_large_flow
        & large_delta.ge(0.10)
        & close_location.ge(0.60)
        & participation.ge(0.80)
        & healthy_expansion
    )
    short_ok = (
        ready
        & non_extreme_vol
        & breakout_down
        & meaningful_large_flow
        & large_delta.le(-0.10)
        & close_location.le(0.40)
        & participation.ge(0.80)
        & healthy_expansion
    )
    events.loc[long_ok & ~short_ok] = "LONG"
    events.loc[short_ok & ~long_ok] = "SHORT"
    return events


def build_large_flow_breakout_trap_reversal_delayed_events(features: pd.DataFrame) -> pd.Series:
    """Fade large-flow breakout acceptance after one full confirmation bar.

    This is deliberately separate from same-bar breakout acceptance. The prior
    mechanism failed because entering with the large-flow breakout was late.
    This event asks a different timing question: after one closed bar has
    elapsed, does the accepted large-flow break behave like an exhaustion/trap?
    """

    frame = _ensure_index(features)
    acceptance = build_large_flow_breakout_acceptance_events(frame).dropna()
    events = pd.Series(index=frame.index, dtype=object)
    if acceptance.empty:
        return events
    positions = pd.Series(np.arange(len(frame.index)), index=frame.index)
    current_non_extreme = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")
    current_ready = frame.get("micro_large_flow_context_ready", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    for ts, side in acceptance.items():
        loc = int(positions.loc[ts]) + 1
        if loc >= len(frame.index):
            continue
        decision_ts = frame.index[loc]
        if not bool(current_non_extreme.loc[decision_ts] and current_ready.loc[decision_ts]):
            continue
        events.loc[decision_ts] = "SHORT" if str(side) == "LONG" else "LONG"
    return events


def build_sol_btc_eth_residual_reversion_events(
    sol_features: pd.DataFrame,
    btc_df: pd.DataFrame,
    eth_df: pd.DataFrame,
    *,
    beta_window: int = 384,
    z_window: int = 384,
    entry_z: float = 2.0,
) -> pd.Series:
    residual = build_residual_frame(
        sol_features,
        btc_df,
        eth_df,
        beta_window=beta_window,
        z_window=z_window,
    )
    return generate_residual_mean_reversion_signals(residual, entry_z=entry_z)


def build_events_for_mechanism(
    mechanism_id: str,
    sol_features: pd.DataFrame,
    data_dir: str | Path,
) -> pd.Series:
    if mechanism_id == "btc_sol_lag_reaction":
        btc = load_historical_ohlcv("BTC", Path(data_dir), timeframe="1h", index=True)
        return build_btc_sol_lag_events(sol_features, btc)
    if mechanism_id == "funding_extreme_mean_reversion":
        return build_funding_extreme_reversion_events(sol_features)
    if mechanism_id == "premium_dislocation_snapback":
        return build_premium_dislocation_snapback_events(sol_features)
    if mechanism_id == "premium_breakout_acceptance":
        return build_premium_breakout_acceptance_events(sol_features)
    if mechanism_id == "premium_price_divergence_reversal":
        return build_premium_price_divergence_reversal_events(sol_features)
    if mechanism_id == "perp_pressure_failed_acceptance_unwind":
        return build_perp_pressure_failed_acceptance_unwind_events(sol_features)
    if mechanism_id == "large_sell_absorption_reclaim":
        return build_large_sell_absorption_reclaim_events(sol_features)
    if mechanism_id == "large_buy_exhaustion_reject":
        return build_large_buy_exhaustion_reject_events(sol_features)
    if mechanism_id == "large_flow_breakout_acceptance":
        return build_large_flow_breakout_acceptance_events(sol_features)
    if mechanism_id == "large_flow_breakout_trap_reversal_delayed":
        return build_large_flow_breakout_trap_reversal_delayed_events(sol_features)
    if mechanism_id == "sol_btc_eth_residual_mean_reversion":
        data_path = Path(data_dir)
        btc = load_historical_ohlcv("BTC", data_path, timeframe="1h", index=True)
        eth = load_historical_ohlcv("ETH", data_path, timeframe="1h", index=True)
        return build_sol_btc_eth_residual_reversion_events(sol_features, btc, eth)
    return pd.Series(index=sol_features.index, dtype=object)


def forward_event_rows(
    features: pd.DataFrame,
    events: pd.Series,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    frame = _ensure_index(features)
    events = _ensure_event_index(events)
    event_series = events.reindex(frame.index).dropna()
    if event_series.empty:
        return pd.DataFrame()

    max_horizon = max(horizons)
    valid_cutoff = len(frame) - max_horizon - 1
    if valid_cutoff <= 0:
        return pd.DataFrame()
    valid_positions = pd.Series(np.arange(len(frame)), index=frame.index)
    event_series = event_series.loc[valid_positions.loc[event_series.index] < valid_cutoff]
    if event_series.empty:
        return pd.DataFrame()

    idx = event_series.index
    rows = pd.DataFrame(index=idx)
    rows["timestamp"] = idx
    rows["side"] = event_series.astype(str).values
    rows["market_type"] = frame.get(
        "trend_regime_bucket",
        pd.Series(index=frame.index, dtype=object),
    ).reindex(idx).astype(str).values
    rows["volatility_bucket"] = frame.get(
        "atr_regime_bucket",
        pd.Series(index=frame.index, dtype=object),
    ).reindex(idx).astype(str).values

    entry = frame["open"].shift(-1).reindex(idx).astype(float)
    direction = pd.Series(np.where(rows["side"].eq("LONG"), 1.0, -1.0), index=idx)
    valid_entry = entry.gt(0) & entry.notna()
    rows = rows.loc[valid_entry]
    entry = entry.loc[valid_entry]
    direction = direction.loc[valid_entry]
    if rows.empty:
        return pd.DataFrame()

    for horizon in horizons:
        future_close = frame["close"].shift(-(horizon + 1)).reindex(rows.index).astype(float)
        future_high_from_entry = (
            frame["high"]
            .rolling(horizon + 1, min_periods=horizon + 1)
            .max()
            .shift(-horizon)
            .shift(-1)
            .reindex(rows.index)
            .astype(float)
        )
        future_low_from_entry = (
            frame["low"]
            .rolling(horizon + 1, min_periods=horizon + 1)
            .min()
            .shift(-horizon)
            .shift(-1)
            .reindex(rows.index)
            .astype(float)
        )

        raw_bps = direction * ((future_close / entry) - 1.0) * 10000.0
        long_mfe = ((future_high_from_entry / entry) - 1.0) * 10000.0
        long_mae = ((entry / future_low_from_entry) - 1.0) * 10000.0
        short_mfe = ((entry / future_low_from_entry) - 1.0) * 10000.0
        short_mae = ((future_high_from_entry / entry) - 1.0) * 10000.0

        rows[f"forward_bps_{horizon}"] = raw_bps - cost_bps
        rows[f"mfe_bps_{horizon}"] = np.where(direction.gt(0), long_mfe, short_mfe)
        rows[f"mae_bps_{horizon}"] = np.where(direction.gt(0), long_mae, short_mae)

    return rows.reset_index(drop=True)


def summarize_forward_rows(rows: pd.DataFrame, horizon: int = 16) -> dict[str, Any]:
    if rows.empty:
        return {
            "sample_size": 0,
            "mean_forward_bps": 0.0,
            "median_forward_bps": 0.0,
            "hit_rate": 0.0,
            "mfe_mae_ratio": 0.0,
        }
    fwd = rows[f"forward_bps_{horizon}"].astype(float)
    mfe = rows[f"mfe_bps_{horizon}"].astype(float)
    mae = rows[f"mae_bps_{horizon}"].astype(float)
    return {
        "sample_size": int(len(rows)),
        "mean_forward_bps": float(fwd.mean()),
        "median_forward_bps": float(fwd.median()),
        "hit_rate": float((fwd > 0).mean()),
        "mfe_mae_ratio": float(mfe.mean() / max(mae.mean(), 1e-9)),
    }


def build_null_controls(
    events: pd.Series,
    runs: int = 300,
    seed: int = 42,
) -> dict[str, pd.Series]:
    base = events.dropna()
    if base.empty:
        return {}
    rng = np.random.default_rng(seed)
    eligible = np.array(events.index[:-33], dtype=object)
    side_counts = base.value_counts().to_dict()
    controls: dict[str, pd.Series] = {}
    for run in range(max(0, int(runs))):
        signal = pd.Series(index=events.index, dtype=object)
        available = np.array(eligible, dtype=object)
        for side, count in side_counts.items():
            size = min(int(count), len(available))
            if size <= 0:
                continue
            chosen = rng.choice(available, size=size, replace=False)
            signal.loc[list(chosen)] = side
            chosen_set = set(chosen)
            available = np.array([item for item in available if item not in chosen_set], dtype=object)
        controls[f"random_{run:03d}"] = signal
    return controls


def null_summary(
    features: pd.DataFrame,
    events: pd.Series,
    runs: int = 300,
    horizon: int = 16,
) -> dict[str, Any]:
    events = _ensure_event_index(events)
    base = events.dropna()
    if base.empty:
        return {
            "runs": 0,
            "mean_forward_bps_p50": 0.0,
            "mean_forward_bps_p90": 0.0,
            "hit_rate_p50": 0.0,
            "hit_rate_p90": 0.0,
        }
    eligible = pd.Index(events.index[:-33])
    side_counts = {str(k): int(v) for k, v in base.value_counts().to_dict().items()}
    side_rows: dict[str, pd.DataFrame] = {}
    for side in sorted(side_counts):
        side_signal = pd.Series(index=events.index, dtype=object)
        side_signal.loc[eligible] = side
        rows = forward_event_rows(features, side_signal)
        if not rows.empty and "timestamp" in rows.columns:
            rows = rows.set_index("timestamp", drop=False)
        side_rows[side] = rows

    common_eligible = eligible
    for rows in side_rows.values():
        if rows.empty:
            common_eligible = pd.Index([])
            break
        common_eligible = common_eligible.intersection(rows.index)
    total_count = sum(side_counts.values())
    if len(common_eligible) == 0 or total_count <= 0:
        return {
            "runs": 0,
            "mean_forward_bps_p50": 0.0,
            "mean_forward_bps_p90": 0.0,
            "hit_rate_p50": 0.0,
            "hit_rate_p90": 0.0,
        }

    common_values = np.array(common_eligible, dtype=object)
    side_forward = {
        side: rows.reindex(common_eligible)[f"forward_bps_{horizon}"].to_numpy(dtype=float)
        for side, rows in side_rows.items()
    }
    rng = np.random.default_rng(42)
    means: list[float] = []
    hits: list[float] = []
    completed_runs = 0
    for _ in range(max(0, int(runs))):
        chosen_positions = rng.choice(
            np.arange(len(common_values)),
            size=min(total_count, len(common_values)),
            replace=False,
        )
        offset = 0
        sampled_forward: list[np.ndarray] = []
        for side in sorted(side_counts):
            values = side_forward.get(side)
            if values is None or len(values) == 0:
                continue
            size = min(side_counts[side], len(chosen_positions) - offset)
            if size <= 0:
                continue
            chosen = chosen_positions[offset : offset + size]
            offset += size
            sampled_forward.append(values[chosen])
        if not sampled_forward:
            continue
        sampled_values = np.concatenate(sampled_forward)
        means.append(float(np.nanmean(sampled_values)))
        hits.append(float(np.nanmean(sampled_values > 0)))
        completed_runs += 1
    return {
        "runs": completed_runs,
        "mean_forward_bps_p50": float(np.percentile(means, 50)) if means else 0.0,
        "mean_forward_bps_p90": float(np.percentile(means, 90)) if means else 0.0,
        "hit_rate_p50": float(np.percentile(hits, 50)) if hits else 0.0,
        "hit_rate_p90": float(np.percentile(hits, 90)) if hits else 0.0,
    }


def summarize_horizons(rows: pd.DataFrame, horizons: tuple[int, ...] = DEFAULT_HORIZONS) -> dict[str, dict[str, Any]]:
    return {str(horizon): summarize_forward_rows(rows, horizon=horizon) for horizon in horizons}


def shifted_control_summary(
    features: pd.DataFrame,
    events: pd.Series,
    *,
    shifts: tuple[int, ...] = (-8, -4, -2, -1, 1, 2, 4, 8),
    horizon: int = 16,
) -> dict[str, Any]:
    events = _ensure_event_index(events)
    base = events.dropna()
    summaries: dict[str, dict[str, Any]] = {}
    if base.empty:
        return {"shifts": summaries, "max_mean_forward_bps": 0.0}
    positions = pd.Series(np.arange(len(events.index)), index=events.index)
    for shift in shifts:
        shifted = pd.Series(index=events.index, dtype=object)
        for ts, side in base.items():
            loc = int(positions.loc[ts]) + int(shift)
            if 0 <= loc < len(events.index):
                shifted.iloc[loc] = side
        rows = forward_event_rows(features, shifted)
        summaries[str(shift)] = summarize_forward_rows(rows, horizon=horizon)
    means = [float(item.get("mean_forward_bps", 0.0) or 0.0) for item in summaries.values()]
    return {
        "shifts": summaries,
        "max_mean_forward_bps": max(means) if means else 0.0,
    }


def matched_null_summary(
    features: pd.DataFrame,
    events: pd.Series,
    *,
    runs: int = 300,
    horizon: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    frame = _ensure_index(features)
    events = _ensure_event_index(events)
    base_rows = forward_event_rows(frame, events)
    if base_rows.empty:
        return {
            "runs": 0,
            "mean_forward_bps_p50": 0.0,
            "mean_forward_bps_p90": 0.0,
            "hit_rate_p50": 0.0,
            "hit_rate_p90": 0.0,
            "fallback_counts": {},
        }

    max_horizon = max(DEFAULT_HORIZONS)
    eligible_index = frame.index[: max(0, len(frame) - max_horizon - 1)]
    side_tables: dict[str, pd.DataFrame] = {}
    for side in sorted(base_rows["side"].astype(str).unique()):
        side_signal = pd.Series(index=frame.index, dtype=object)
        side_signal.loc[eligible_index] = side
        side_table = forward_event_rows(frame, side_signal)
        if side_table.empty:
            side_tables[side] = pd.DataFrame()
            continue
        side_tables[side] = side_table.set_index("timestamp", drop=False)

    rng = np.random.default_rng(seed)
    fallback_counts = {"exact": 0, "market_type": 0, "global": 0}
    means: list[float] = []
    hits: list[float] = []
    grouped_counts = (
        base_rows.groupby(["side", "market_type", "volatility_bucket"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    exact_pools: dict[tuple[str, str, str], np.ndarray] = {}
    market_pools: dict[tuple[str, str], np.ndarray] = {}
    global_pools: dict[str, np.ndarray] = {}
    for side, table in side_tables.items():
        if table.empty:
            continue
        global_pools[side] = table[f"forward_bps_{horizon}"].to_numpy(dtype=float)
        for market_type, subset in table.groupby("market_type", dropna=False):
            market_pools[(side, str(market_type))] = subset[f"forward_bps_{horizon}"].to_numpy(dtype=float)
        for (market_type, volatility_bucket), subset in table.groupby(
            ["market_type", "volatility_bucket"],
            dropna=False,
        ):
            exact_pools[(side, str(market_type), str(volatility_bucket))] = subset[
                f"forward_bps_{horizon}"
            ].to_numpy(dtype=float)

    for _ in range(max(0, int(runs))):
        sampled_forward: list[np.ndarray] = []
        for row in grouped_counts.itertuples(index=False):
            side = str(row.side)
            exact_pool = exact_pools.get((side, str(row.market_type), str(row.volatility_bucket)), np.array([]))
            market_pool = market_pools.get((side, str(row.market_type)), np.array([]))
            global_pool = global_pools.get(side, np.array([]))
            needed = int(row.count)
            if len(exact_pool) >= needed:
                pool = exact_pool
                fallback_counts["exact"] += needed
            elif len(market_pool) >= needed:
                pool = market_pool
                fallback_counts["market_type"] += needed
            elif not global_pool.empty:
                pool = global_pool
                fallback_counts["global"] += min(needed, len(global_pool))
            else:
                continue
            size = min(needed, len(pool))
            sampled_forward.append(rng.choice(pool, size=size, replace=False))
        if not sampled_forward:
            continue
        sampled_values = np.concatenate(sampled_forward)
        means.append(float(np.nanmean(sampled_values)))
        hits.append(float(np.nanmean(sampled_values > 0)))
    return {
        "runs": len(means),
        "mean_forward_bps_p50": float(np.percentile(means, 50)) if means else 0.0,
        "mean_forward_bps_p90": float(np.percentile(means, 90)) if means else 0.0,
        "hit_rate_p50": float(np.percentile(hits, 50)) if hits else 0.0,
        "hit_rate_p90": float(np.percentile(hits, 90)) if hits else 0.0,
        "fallback_counts": fallback_counts,
    }


def classify_diagnostics(
    summary: dict[str, Any],
    nulls: dict[str, Any],
    regime_summaries: dict[str, dict[str, Any]] | None = None,
    *,
    matched_nulls: dict[str, Any] | None = None,
    shifted_controls: dict[str, Any] | None = None,
    min_sample: int = 80,
    regime_min_sample: int = 40,
    max_blueprint_sample: int = 1000,
) -> tuple[NextAction, str]:
    sample = int(summary.get("sample_size", 0) or 0)
    mean_bps = float(summary.get("mean_forward_bps", 0.0) or 0.0)
    hit_rate = float(summary.get("hit_rate", 0.0) or 0.0)
    ratio = float(summary.get("mfe_mae_ratio", 0.0) or 0.0)
    null_p90 = float(nulls.get("mean_forward_bps_p90", 0.0) or 0.0)
    matched_value = (matched_nulls or {}).get("mean_forward_bps_p90")
    shifted_value = (shifted_controls or {}).get("max_mean_forward_bps")
    matched_p90 = float(null_p90 if matched_value is None else matched_value)
    shifted_max = float(-np.inf if shifted_value is None else shifted_value)

    if sample < min_sample:
        return NextAction.NEEDS_DATA, "INSUFFICIENT_SAMPLE_FOR_MECHANISM_DIAGNOSTICS"

    if sample > max_blueprint_sample:
        return NextAction.MECHANISM_RANDOM_LIKE, "EVENT_DEFINITION_TOO_BROAD_FOR_BLUEPRINT"

    if (
        sample >= min_sample
        and mean_bps > null_p90
        and mean_bps > matched_p90
        and mean_bps >= shifted_max
        and hit_rate >= 0.53
        and ratio >= 1.10
    ):
        return NextAction.BLUEPRINT_READY, "GLOBAL_FORWARD_EDGE_BEATS_NULL"

    for name, item in (regime_summaries or {}).items():
        r_sample = int(item.get("sample_size", 0) or 0)
        r_mean = float(item.get("mean_forward_bps", 0.0) or 0.0)
        r_hit = float(item.get("hit_rate", 0.0) or 0.0)
        r_ratio = float(item.get("mfe_mae_ratio", 0.0) or 0.0)
        if r_sample >= regime_min_sample and r_mean > max(null_p90, matched_p90) and r_hit >= 0.55 and r_ratio >= 1.10:
            return NextAction.REGIME_CONDITIONAL, f"REGIME_EDGE:{name}"

    return NextAction.MECHANISM_RANDOM_LIKE, "FORWARD_BEHAVIOR_DID_NOT_BEAT_NULL"


def futures_context_coverage(features: pd.DataFrame) -> dict[str, Any]:
    frame = _ensure_index(features)
    funding_rows = int(frame["funding_rate"].notna().sum()) if "funding_rate" in frame.columns else 0
    premium_rows = int(frame["premium_basis_bps"].notna().sum()) if "premium_basis_bps" in frame.columns else 0
    premium_index = frame.index[frame["premium_basis_bps"].notna()] if "premium_basis_bps" in frame.columns else pd.Index([])
    premium_days = float((premium_index.max() - premium_index.min()) / pd.Timedelta(days=1)) if len(premium_index) > 1 else 0.0
    return {
        "funding_rows": funding_rows,
        "premium_rows": premium_rows,
        "premium_coverage_days": premium_days,
    }


def microstructure_context_coverage(features: pd.DataFrame) -> dict[str, Any]:
    frame = _ensure_index(features)
    readiness = build_microstructure_readiness_report(frame)
    micro_index = frame.index[frame["microstructure_available"].fillna(False).astype(bool)] if "microstructure_available" in frame.columns else pd.Index([])
    coverage_days = float((micro_index.max() - micro_index.min()) / pd.Timedelta(days=1)) if len(micro_index) > 1 else 0.0
    return {
        **readiness,
        "coverage_days": coverage_days,
    }


def evaluate_mechanism_diagnostics(
    mechanism: dict[str, Any],
    features: pd.DataFrame,
    data_dir: str | Path,
    *,
    null_runs: int = 300,
) -> dict[str, Any]:
    mechanism_id = str(mechanism.get("id", ""))
    mechanism_sha256 = mechanism_artifact_hash(mechanism)
    events = build_events_for_mechanism(mechanism_id, features, data_dir)
    rows = forward_event_rows(features, events)
    summary = summarize_forward_rows(rows)
    nulls = null_summary(features, events, runs=null_runs)
    matched_nulls = matched_null_summary(features, events, runs=null_runs)
    shifted_controls = shifted_control_summary(features, events)
    coverage = futures_context_coverage(features)
    microstructure_coverage = microstructure_context_coverage(features)

    regime_summaries: dict[str, dict[str, Any]] = {}
    if not rows.empty and "market_type" in rows.columns:
        for regime, subset in rows.groupby("market_type"):
            regime_summaries[str(regime)] = summarize_forward_rows(subset)
    action, reason = classify_diagnostics(
        summary,
        nulls,
        regime_summaries,
        matched_nulls=matched_nulls,
        shifted_controls=shifted_controls,
    )
    return {
        "mechanism_id": mechanism_id,
        "mechanism_sha256": mechanism_sha256,
        "status": "EVALUATED",
        "next_action": action.value,
        "reason": reason,
        "event_count": int(events.notna().sum()),
        "sample_size": int(summary.get("sample_size", 0)),
        "side_counts": {str(k): int(v) for k, v in events.dropna().value_counts().to_dict().items()},
        "forward_summary": summary,
        "forward_by_horizon": summarize_horizons(rows),
        "null_summary": nulls,
        "matched_null_summary": matched_nulls,
        "shifted_controls": shifted_controls,
        "regime_summaries": regime_summaries,
        "futures_context_coverage": coverage,
        "microstructure_context_coverage": microstructure_coverage,
        "sample_rows": rows.head(20).to_dict(orient="records") if not rows.empty else [],
    }


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    mechanism_dir: str | Path = DEFAULT_MECHANISM_DIR,
    review_report_path: str | Path = DEFAULT_REVIEW_REPORT,
    futures_context_dir: str | Path = DEFAULT_FUTURES_CONTEXT_DIR,
    microstructure_dir: str | Path = DEFAULT_MICROSTRUCTURE_DIR,
    null_runs: int = 300,
) -> dict[str, Any]:
    mechanisms = load_mechanisms(mechanism_dir)
    actions = load_review_actions(symbol, data_dir, mechanism_dir, review_report_path)
    features = load_feature_frame(symbol, data_dir, futures_context_dir, microstructure_dir)

    diagnostics: list[dict[str, Any]] = []
    for mechanism in mechanisms:
        mechanism_id = str(mechanism.get("id", ""))
        review = actions.get(mechanism_id, {})
        current_sha = mechanism_artifact_hash(mechanism)
        if review.get("mechanism_sha256") and current_sha and review.get("mechanism_sha256") != current_sha:
            diagnostics.append(
                {
                    "mechanism_id": mechanism_id,
                    "mechanism_sha256": current_sha,
                    "status": "SKIPPED",
                    "next_action": NextAction.MECHANISM_REJECTED.value,
                    "reason": "STALE_MECHANISM_REVIEW_HASH_MISMATCH",
                    "review_mechanism_sha256": review.get("mechanism_sha256"),
                }
            )
            continue
        if review.get("next_action") != NextAction.RUN_MECHANISM_DIAGNOSTICS.value:
            diagnostics.append(
                {
                    "mechanism_id": mechanism_id,
                    "mechanism_sha256": current_sha,
                    "status": "SKIPPED",
                    "next_action": review.get("next_action", NextAction.MECHANISM_REJECTED.value),
                    "reason": "MECHANISM_REVIEW_DID_NOT_REQUEST_DIAGNOSTICS",
                }
            )
            continue
        diagnostics.append(
            evaluate_mechanism_diagnostics(
                mechanism,
                features,
                data_dir,
                null_runs=null_runs,
            )
        )

    counts: dict[str, int] = {}
    for row in diagnostics:
        action = str(row.get("next_action"))
        counts[action] = counts.get(action, 0) + 1
    return {
        "schema_version": "mechanism_diagnostics_v1",
        "report": "SOL_MECHANISM_DIAGNOSTICS",
        "generated_at_utc": utc_run_id("mechanism_diagnostics", symbol, "1h"),
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism_dir": str(mechanism_dir),
        "futures_context_dir": str(futures_context_dir),
        "microstructure_dir": str(microstructure_dir),
        "null_runs": int(null_runs),
        "next_action_counts": counts,
        "diagnostics": diagnostics,
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "next_action_counts": report.get("next_action_counts"),
        "strategy_candidate_generation": report.get("strategy_candidate_generation"),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']}")
    for row in report.get("diagnostics", []):
        print(
            f"  {row['mechanism_id']}: {row.get('next_action')} | "
            f"samples={row.get('sample_size', 0)} | {row.get('reason')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-strategy mechanism diagnostics")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--mechanism-dir", default=str(DEFAULT_MECHANISM_DIR))
    parser.add_argument("--review-report", default=str(DEFAULT_REVIEW_REPORT))
    parser.add_argument("--futures-context-dir", default=str(DEFAULT_FUTURES_CONTEXT_DIR))
    parser.add_argument("--microstructure-dir", default=str(DEFAULT_MICROSTRUCTURE_DIR))
    parser.add_argument("--null-runs", type=int, default=300)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(
        symbol=args.symbol,
        data_dir=args.data_dir,
        mechanism_dir=args.mechanism_dir,
        review_report_path=args.review_report,
        futures_context_dir=args.futures_context_dir,
        microstructure_dir=args.microstructure_dir,
        null_runs=args.null_runs,
    )
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("mechanism_diagnostics", args.symbol, "1h"),
            run_type="mechanism_diagnostics",
            symbol=args.symbol,
            timeframe="1h",
            data_dir=Path(args.data_dir),
            script="analysis/strategy_factory/mechanism_diagnostics.py",
            params={
                "mechanism_dir": args.mechanism_dir,
                "review_report": args.review_report,
                "futures_context_dir": args.futures_context_dir,
                "microstructure_dir": args.microstructure_dir,
                "null_runs": args.null_runs,
                "research_only": True,
            },
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
