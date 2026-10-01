# -*- coding: utf-8 -*-
"""BTC/ETH beta residual helpers for SOL 1h research.

This module is intentionally small and causal.  It does not create strategies
or live configs; it only builds a residual context and deterministic signal
events that can be used by mechanism diagnostics and the validation harness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ensure_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def _rolling_beta_two_factor(
    y: pd.Series,
    x1: pd.Series,
    x2: pd.Series,
    *,
    window: int,
    min_periods: int,
) -> tuple[pd.Series, pd.Series]:
    """Return causal rolling OLS betas for y ~ x1 + x2 without intercept.

    The rolling covariance estimates are shifted by one bar, so the beta used at
    decision bar ``t`` was fit only on bars that closed before ``t``.
    """

    cov_y1 = y.rolling(window, min_periods=min_periods).cov(x1).shift(1)
    cov_y2 = y.rolling(window, min_periods=min_periods).cov(x2).shift(1)
    var_1 = x1.rolling(window, min_periods=min_periods).var().shift(1)
    var_2 = x2.rolling(window, min_periods=min_periods).var().shift(1)
    cov_12 = x1.rolling(window, min_periods=min_periods).cov(x2).shift(1)

    denom = (var_1 * var_2 - cov_12 * cov_12).replace(0.0, np.nan)
    beta_1 = ((cov_y1 * var_2 - cov_y2 * cov_12) / denom).clip(-5.0, 5.0)
    beta_2 = ((cov_y2 * var_1 - cov_y1 * cov_12) / denom).clip(-5.0, 5.0)
    return beta_1, beta_2


def build_residual_frame(
    sol_features: pd.DataFrame,
    btc_df: pd.DataFrame,
    eth_df: pd.DataFrame,
    *,
    beta_window: int = 384,
    z_window: int = 384,
    min_periods: int | None = None,
    market_shock_lookback: int = 4,
) -> pd.DataFrame:
    """Add SOL-vs-BTC/ETH residual context to a SOL feature frame.

    Residual is calculated on log returns using rolling two-factor betas.  The
    residual return is accumulated into a rolling residual index, then z-scored
    with a shifted mean/std so the current bar never participates in its own
    normalization.
    """

    sol = _ensure_index(sol_features)
    btc = _ensure_index(btc_df).reindex(sol.index).ffill()
    eth = _ensure_index(eth_df).reindex(sol.index).ffill()
    out = sol.copy()

    periods = int(min_periods or max(48, min(beta_window, z_window) // 2))
    sol_log = np.log(out["close"].astype(float).replace(0.0, np.nan))
    btc_log = np.log(btc["close"].astype(float).replace(0.0, np.nan))
    eth_log = np.log(eth["close"].astype(float).replace(0.0, np.nan))
    sol_ret = sol_log.diff()
    btc_ret = btc_log.diff()
    eth_ret = eth_log.diff()

    beta_btc, beta_eth = _rolling_beta_two_factor(
        sol_ret,
        btc_ret,
        eth_ret,
        window=int(beta_window),
        min_periods=periods,
    )
    residual_ret = sol_ret - beta_btc * btc_ret - beta_eth * eth_ret
    residual_index = residual_ret.fillna(0.0).cumsum()
    residual_mean = residual_index.rolling(int(z_window), min_periods=periods).mean().shift(1)
    residual_std = residual_index.rolling(int(z_window), min_periods=periods).std().shift(1)
    residual_std = residual_std.mask(residual_std.abs() < 1e-8)
    residual_z = (residual_index - residual_mean) / residual_std

    btc_ret_4_bps = btc["close"].pct_change(int(market_shock_lookback)) * 10000.0
    eth_ret_4_bps = eth["close"].pct_change(int(market_shock_lookback)) * 10000.0

    out["residual_beta_btc"] = beta_btc
    out["residual_beta_eth"] = beta_eth
    out["residual_return_bps"] = residual_ret * 10000.0
    out["residual_index"] = residual_index
    out["residual_z"] = residual_z
    out["residual_z_delta"] = residual_z - residual_z.shift(1)
    out["btc_ret_4_bps"] = btc_ret_4_bps
    out["eth_ret_4_bps"] = eth_ret_4_bps
    out["residual_model_ready"] = (
        out["residual_z"].notna()
        & out["residual_beta_btc"].notna()
        & out["residual_beta_eth"].notna()
    )
    return out


def generate_residual_mean_reversion_signals(
    residual_frame: pd.DataFrame,
    *,
    entry_z: float = 2.0,
    turn_delta: float = 0.10,
    max_abs_z: float = 3.75,
    max_btc_shock_bps: float = 160.0,
    max_eth_shock_bps: float = 190.0,
) -> pd.Series:
    """Generate SOL-only directional residual mean-reversion signals.

    Negative residual means SOL underperformed its BTC/ETH beta model, so the
    directional SOL signal is LONG after the residual starts turning upward.
    Positive residual maps to SHORT after the residual starts turning downward.
    """

    frame = _ensure_index(residual_frame)
    z = pd.to_numeric(frame.get("residual_z"), errors="coerce")
    z_delta = pd.to_numeric(frame.get("residual_z_delta"), errors="coerce")
    ready = frame.get("residual_model_ready", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    non_extreme_vol = frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")
    btc_ok = pd.to_numeric(frame.get("btc_ret_4_bps", pd.Series(np.nan, index=frame.index)), errors="coerce").abs().le(max_btc_shock_bps)
    eth_ok = pd.to_numeric(frame.get("eth_ret_4_bps", pd.Series(np.nan, index=frame.index)), errors="coerce").abs().le(max_eth_shock_bps)
    location = pd.to_numeric(frame.get("close_location_pct", pd.Series(0.5, index=frame.index)), errors="coerce")

    common = ready & non_extreme_vol & btc_ok & eth_ok & z.abs().le(max_abs_z)
    long_ok = common & z.le(-entry_z) & z_delta.ge(turn_delta) & location.ge(0.35)
    short_ok = common & z.ge(entry_z) & z_delta.le(-turn_delta) & location.le(0.65)

    signals = pd.Series(index=frame.index, dtype=object)
    signals.loc[long_ok & ~short_ok] = "LONG"
    signals.loc[short_ok & ~long_ok] = "SHORT"
    return signals
