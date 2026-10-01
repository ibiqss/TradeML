# -*- coding: utf-8 -*-
"""Research-only search for independent 5m mechanisms.

The frozen ``long_50k`` core is intentionally not imported here.  Every
candidate owns its own setup, signal, next-open entry and fixed-horizon exit;
the script is a discovery/validation report only and never writes strategy,
shadow or live configuration.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (12, 24, 48, 96, 192)  # 1h, 2h, 4h, 8h, 16h on 5m bars
ROUND_TRIP_COST_BPS = 20.0
STRESS_EXTRA_COST_BPS = 20.0


def _read_symbol(
    symbol: str,
    data_dir: str | Path,
    scope_end: pd.Timestamp,
    scope_days: int,
    futures_dir: str | Path = "data/futures_context",
) -> pd.DataFrame:
    path = Path(data_dir) / f"{symbol}USDT_5m.parquet"
    # Read only the five columns used by this independent screen.  The source
    # parquet also carries trade-count/taker columns; loading those for all
    # three 730-day frames needlessly pushes the local process toward OOM.
    raw = pd.read_parquet(
        path,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "taker_buy_volume",
        ],
    )
    if "timestamp" in raw.columns:
        ts = pd.to_datetime(raw.pop("timestamp"), utc=True, errors="coerce")
        raw.index = ts
    else:
        raw.index = pd.to_datetime(raw.index, utc=True, errors="coerce")
    raw = raw[~raw.index.isna()].sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    start = scope_end - pd.Timedelta(days=scope_days)
    raw = raw.loc[(raw.index >= start) & (raw.index <= scope_end)]
    keep = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]
    missing = sorted(set(keep) - set(raw.columns))
    if missing:
        raise ValueError(f"{symbol} missing columns: {missing}")
    out = raw[keep].apply(pd.to_numeric, errors="coerce").dropna(subset=["open", "high", "low", "close", "volume"])
    out = out.astype("float32")
    # Binance metrics_5m is a separate, historical OI/positioning lineage
    # (2021 onward).  Joining it by exact closed-bar timestamp keeps the
    # mechanism independent from the frozen core while avoiding stale 30-day
    # open-interest snapshots.
    metrics_path = Path(futures_dir) / f"{symbol}USDT_metrics_5m.parquet"
    if metrics_path.exists():
        context = pd.read_parquet(
            metrics_path,
            columns=[
                "create_time",
                "sum_open_interest",
                "sum_open_interest_value",
                "count_toptrader_long_short_ratio",
                "sum_toptrader_long_short_ratio",
                "count_long_short_ratio",
                "sum_taker_long_short_vol_ratio",
            ],
        )
        context.index = pd.to_datetime(context.pop("create_time"), utc=True, errors="coerce")
        context = context[~context.index.isna()].sort_index()
        context = context[~context.index.duplicated(keep="last")]
        context = context.reindex(out.index)
        for col in context.columns:
            out[f"ctx_{col}"] = pd.to_numeric(context[col], errors="coerce").astype("float32")
        out["oi_pct6"] = out["ctx_sum_open_interest"].pct_change(6)
        out["oi_pct48"] = out["ctx_sum_open_interest"].pct_change(48)
        out["oi_value_pct6"] = out["ctx_sum_open_interest_value"].pct_change(6)
        out["taker_ls"] = out["ctx_sum_taker_long_short_vol_ratio"]
        out["crowd_ls"] = out["ctx_count_long_short_ratio"]
    else:
        for col in ("oi_pct6", "oi_pct48", "oi_value_pct6", "taker_ls", "crowd_ls"):
            out[col] = np.nan
    out["taker_buy_ratio"] = out["taker_buy_volume"] / out["volume"].replace(0.0, np.nan)
    out["flow_ratio"] = out["taker_buy_ratio"] - 0.5
    # Percentile context is a causal way to compare positioning across years
    # with different absolute OI levels.  The current closed observation is
    # ranked only against its rolling history; thresholds are fixed in the
    # mechanism grid rather than fitted on the full sample.
    for column, name in (("crowd_ls", "crowd_pct288"), ("oi_pct6", "oi_pct6_pct288"), ("oi_value_pct6", "oi_value_pct6_pct288"), ("taker_ls", "taker_ls_pct288")):
        out[name] = out[column].rolling(288, min_periods=144).rank(pct=True)
    return out.astype("float32")


def _build_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Causal price/volume features; every rolling value is closed-bar only."""

    f = raw.copy()
    close, high, low, open_price, volume = (f[c] for c in ("close", "high", "low", "open", "volume"))
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    f["atr14"] = tr.rolling(14, min_periods=14).mean()
    f["atr_pct"] = f["atr14"] / close
    f["atr_med96"] = f["atr_pct"].rolling(96, min_periods=48).median()
    f["atr_med288"] = f["atr_pct"].rolling(288, min_periods=144).median()
    f["atr_ratio96"] = f["atr_pct"] / f["atr_med96"].replace(0.0, np.nan)
    f["atr_ratio288"] = f["atr_pct"] / f["atr_med288"].replace(0.0, np.nan)
    f["range"] = high - low
    f["range_mean48"] = f["range"].rolling(48, min_periods=24).mean()
    f["range_mean288"] = f["range"].rolling(288, min_periods=144).mean()
    f["range_expansion48"] = f["range"] / f["range_mean48"].replace(0.0, np.nan)
    f["range_expansion288"] = f["range"] / f["range_mean288"].replace(0.0, np.nan)
    f["close_loc"] = ((close - low) / f["range"].replace(0.0, np.nan)).clip(0.0, 1.0)
    f["body_ratio"] = ((close - open_price).abs() / f["range"].replace(0.0, np.nan)).clip(0.0, 1.0)
    f["lower_wick"] = ((f[["open", "close"]].min(axis=1) - low) / f["range"].replace(0.0, np.nan)).clip(0.0, 1.0)
    f["upper_wick"] = ((high - f[["open", "close"]].max(axis=1)) / f["range"].replace(0.0, np.nan)).clip(0.0, 1.0)
    for span in (12, 24, 48, 96, 288):
        f[f"ema{span}"] = close.ewm(span=span, adjust=False, min_periods=span).mean()
        f[f"ret{span}"] = close.pct_change(span)
    for lookback in (12, 48, 96, 288):
        f[f"prior_high{lookback}"] = high.shift(1).rolling(lookback, min_periods=lookback).max()
        f[f"prior_low{lookback}"] = low.shift(1).rolling(lookback, min_periods=lookback).min()
        pv = close * volume
        f[f"vwap{lookback}"] = pv.rolling(lookback, min_periods=max(12, lookback // 2)).sum() / volume.rolling(lookback, min_periods=max(12, lookback // 2)).sum().replace(0.0, np.nan)
        f[f"vwap_slope{lookback}"] = f[f"vwap{lookback}"].pct_change(12)
    f["vol_ratio48"] = volume / volume.rolling(48, min_periods=24).mean().replace(0.0, np.nan)
    f["vol_ratio288"] = volume / volume.rolling(288, min_periods=144).mean().replace(0.0, np.nan)
    f["range_pos48"] = ((close - f["prior_low48"]) / (f["prior_high48"] - f["prior_low48"]).replace(0.0, np.nan)).clip(0.0, 1.0)
    f["range_pos288"] = ((close - f["prior_low288"]) / (f["prior_high288"] - f["prior_low288"]).replace(0.0, np.nan)).clip(0.0, 1.0)
    # Efficiency is a causal proxy for directional persistence.
    f["eff48"] = f["ret48"].abs() / close.diff().abs().rolling(48, min_periods=48).sum().div(close.shift(48)).replace(0.0, np.nan)
    f["eff288"] = f["ret288"].abs() / close.diff().abs().rolling(288, min_periods=288).sum().div(close.shift(288)).replace(0.0, np.nan)
    # Keep the wide feature frame compact: three 5m 730-day frames are still
    # large, while float32 is more than sufficient for bps-level research.
    return f.replace([np.inf, -np.inf], np.nan).astype("float32")


def _entry_state(condition: pd.Series) -> pd.Series:
    """One event when a setup becomes active, avoiding persistent-state churn."""

    value = condition.fillna(False).astype(bool)
    return value & ~value.shift(1).fillna(False)


def _families() -> list[dict[str, Any]]:
    """Small pre-registered grid: mechanism changes, not arbitrary optimising."""

    out: list[dict[str, Any]] = []
    for lookback in (48, 288):
        for compression in (0.75, 0.90):
            for expansion in (1.25, 1.50):
                for volume_floor in (1.10, 1.50):
                    for loc in (0.60, 0.70):
                        base = {"lookback": lookback, "compression": compression, "expansion": expansion, "volume_floor": volume_floor, "close_loc": loc}
                        out.append({"family": "compression_breakout_acceptance", "side": "LONG", "params": base, "signal": lambda f, p=base: _entry_state(
                            (f[f"atr_ratio{96 if p['lookback'] == 48 else 288}"] <= p["compression"])
                            & (f["close"] > f[f"prior_high{p['lookback']}"])
                            & (f[f"range_expansion{p['lookback']}"] >= p["expansion"])
                            & (f["vol_ratio48"] >= p["volume_floor"])
                            & (f["close_loc"] >= p["close_loc"])
                            & (f["body_ratio"] >= 0.45)
                        )})
                        out.append({"family": "compression_breakout_acceptance", "side": "SHORT", "params": base, "signal": lambda f, p=base: _entry_state(
                            (f[f"atr_ratio{96 if p['lookback'] == 48 else 288}"] <= p["compression"])
                            & (f["close"] < f[f"prior_low{p['lookback']}"])
                            & (f[f"range_expansion{p['lookback']}"] >= p["expansion"])
                            & (f["vol_ratio48"] >= p["volume_floor"])
                            & (f["close_loc"] <= 1.0 - p["close_loc"])
                            & (f["body_ratio"] >= 0.45)
                        )})
    for lookback in (48, 288):
        for wick in (0.25, 0.40):
            for loc in (0.60, 0.70):
                for volume_floor in (0.80, 1.20):
                    p = {"lookback": lookback, "wick": wick, "close_loc": loc, "volume_floor": volume_floor}
                    out.append({"family": "liquidity_sweep_reclaim", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["low"] < f[f"prior_low{p['lookback']}"])
                        & (f["close"] > f[f"prior_low{p['lookback']}"])
                        & (f["lower_wick"] >= p["wick"])
                        & (f["close_loc"] >= p["close_loc"])
                        & (f["vol_ratio48"] >= p["volume_floor"])
                    )})
                    out.append({"family": "liquidity_sweep_reclaim", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["high"] > f[f"prior_high{p['lookback']}"])
                        & (f["close"] < f[f"prior_high{p['lookback']}"])
                        & (f["upper_wick"] >= p["wick"])
                        & (f["close_loc"] <= 1.0 - p["close_loc"])
                        & (f["vol_ratio48"] >= p["volume_floor"])
                    )})
    for fast, slow in ((12, 48), (24, 96)):
        for ret_floor in (0.0, 0.0025, 0.005):
            for touch_atr in (0.20, 0.50):
                p = {"fast": fast, "slow": slow, "ret_floor": ret_floor, "touch_atr": touch_atr}
                out.append({"family": "trend_pullback_reclaim", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                    (f[f"ema{p['fast']}"] > f["ema96"])
                    & (f[f"ret{p['slow']}"] >= p["ret_floor"])
                    & (f["low"] <= f[f"ema{p['slow']}"] + p["touch_atr"] * f["atr14"])
                    & (f["close"] > f[f"ema{p['slow']}"])
                    & (f["close_loc"] >= 0.55)
                    & (f["vol_ratio48"] >= 0.80)
                )})
                out.append({"family": "trend_pullback_reclaim", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                    (f[f"ema{p['fast']}"] < f["ema96"])
                    & (f[f"ret{p['slow']}"] <= -p["ret_floor"])
                    & (f["high"] >= f[f"ema{p['slow']}"] - p["touch_atr"] * f["atr14"])
                    & (f["close"] < f[f"ema{p['slow']}"])
                    & (f["close_loc"] <= 0.45)
                    & (f["vol_ratio48"] >= 0.80)
                )})
    for pulse in (1.25, 1.50, 1.80):
        for loc in (0.60, 0.70):
            p = {"pulse": pulse, "close_loc": loc}
            out.append({"family": "impulse_retest_continuation", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                (f["close"].shift(1) > f["prior_high48"].shift(1))
                & (f["range_expansion48"].shift(1) >= p["pulse"])
                & (f["low"] >= ((f["open"].shift(1) + f["close"].shift(1)) / 2.0))
                & (f["close"] > f["close"].shift(1))
                & (f["close_loc"] >= p["close_loc"])
                & (f["vol_ratio48"] >= 1.0)
            )})
            out.append({"family": "impulse_retest_continuation", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                (f["close"].shift(1) < f["prior_low48"].shift(1))
                & (f["range_expansion48"].shift(1) >= p["pulse"])
                & (f["high"] <= ((f["open"].shift(1) + f["close"].shift(1)) / 2.0))
                & (f["close"] < f["close"].shift(1))
                & (f["close_loc"] <= 1.0 - p["close_loc"])
                & (f["vol_ratio48"] >= 1.0)
            )})
    for lookback in (48, 288):
        for loc in (0.55, 0.65):
            for slope in (0.0, 0.0005):
                p = {"lookback": lookback, "close_loc": loc, "slope": slope}
                out.append({"family": "vwap_reclaim_acceptance", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                    (f["close"] > f[f"vwap{p['lookback']}"])
                    & (f["close"].shift(1) <= f[f"vwap{p['lookback']}"].shift(1))
                    & (f[f"vwap_slope{p['lookback']}"] >= p["slope"])
                    & (f["close_loc"] >= p["close_loc"])
                    & (f["vol_ratio48"] >= 1.0)
                )})
                out.append({"family": "vwap_reclaim_acceptance", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                    (f["close"] < f[f"vwap{p['lookback']}"])
                    & (f["close"].shift(1) >= f[f"vwap{p['lookback']}"].shift(1))
                    & (f[f"vwap_slope{p['lookback']}"] <= -p["slope"])
                    & (f["close_loc"] <= 1.0 - p["close_loc"])
                    & (f["vol_ratio48"] >= 1.0)
                )})
    for rs_floor in (0.001, 0.003, 0.006, 0.010):
        for horizon in (48, 96, 288):
            p = {"relative_strength_floor": rs_floor, "relative_horizon": horizon}
            # Cross-asset columns are attached in ``run_screen``.
            out.append({"family": "relative_strength_leadership", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                (f[f"rs{p['relative_horizon']}"] >= p["relative_strength_floor"])
                & (f[f"rs{p['relative_horizon']}"] > f[f"rs{p['relative_horizon']}"].shift(1))
                & (f["peer_ret48"] > 0.0)
                & (f["close"] > f["ema48"])
                & (f["close_loc"] >= 0.55)
            )})
            out.append({"family": "relative_strength_leadership", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                (f[f"rs{p['relative_horizon']}"] <= -p["relative_strength_floor"])
                & (f[f"rs{p['relative_horizon']}"] < f[f"rs{p['relative_horizon']}"].shift(1))
                & (f["peer_ret48"] < 0.0)
                & (f["close"] < f["ema48"])
                & (f["close_loc"] <= 0.45)
            )})
    for shock in (1.5, 2.0):
        for loc in (0.60, 0.70):
            p = {"shock_ratio": shock, "close_loc": loc}
            out.append({"family": "volatility_shock_reversal", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                (f["atr_ratio96"] >= p["shock_ratio"])
                & (f["low"] < f["prior_low48"])
                & (f["close"] > f["prior_low48"])
                & (f["close_loc"] >= p["close_loc"])
                & (f["lower_wick"] >= 0.25)
            )})
            out.append({"family": "volatility_shock_reversal", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                (f["atr_ratio96"] >= p["shock_ratio"])
                & (f["high"] > f["prior_high48"])
                & (f["close"] < f["prior_high48"])
                & (f["close_loc"] <= 1.0 - p["close_loc"])
                & (f["upper_wick"] >= 0.25)
            )})
    # Historical positioning metrics provide a separate causal story: forced
    # deleveraging (OI collapse) can reverse a price shock, while rising OI on
    # an accepted break can represent fresh directional participation.  These
    # are deliberately separate from the core's SOL extension mix.
    for lookback in (48, 288):
        for oi_threshold in (-0.005, -0.010, -0.020):
            for price_shock in (-0.005, -0.010, -0.020):
                for loc in (0.60, 0.70):
                    p = {"lookback": lookback, "oi_drop_6": oi_threshold, "price_shock_12": price_shock, "close_loc": loc}
                    out.append({"family": "oi_capitulation_sweep_reversal", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["ret12"] <= p["price_shock_12"])
                        & (f["oi_pct6"] <= p["oi_drop_6"])
                        & (f["low"] < f[f"prior_low{p['lookback']}"])
                        & (f["close"] > f[f"prior_low{p['lookback']}"])
                        & (f["lower_wick"] >= 0.25)
                        & (f["close_loc"] >= p["close_loc"])
                        & (f["taker_ls"] <= 1.0)
                    )})
                    out.append({"family": "oi_capitulation_sweep_reversal", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["ret12"] >= -p["price_shock_12"])
                        & (f["oi_pct6"] <= p["oi_drop_6"])
                        & (f["high"] > f[f"prior_high{p['lookback']}"])
                        & (f["close"] < f[f"prior_high{p['lookback']}"])
                        & (f["upper_wick"] >= 0.25)
                        & (f["close_loc"] <= 1.0 - p["close_loc"])
                        & (f["taker_ls"] >= 1.0)
                    )})
    for lookback in (48, 288):
        for oi_rise in (0.005, 0.010, 0.020):
            for expansion in (1.25, 1.50):
                for loc in (0.60, 0.70):
                    p = {"lookback": lookback, "oi_rise_6": oi_rise, "range_expansion": expansion, "close_loc": loc}
                    out.append({"family": "oi_build_acceptance_breakout", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["close"] > f[f"prior_high{p['lookback']}"])
                        & (f["oi_pct6"] >= p["oi_rise_6"])
                        & (f[f"range_expansion{p['lookback']}"] >= p["range_expansion"])
                        & (f["taker_ls"] >= 1.0)
                        & (f["close_loc"] >= p["close_loc"])
                    )})
                    out.append({"family": "oi_build_acceptance_breakout", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["close"] < f[f"prior_low{p['lookback']}"])
                        & (f["oi_pct6"] >= p["oi_rise_6"])
                        & (f[f"range_expansion{p['lookback']}"] >= p["range_expansion"])
                        & (f["taker_ls"] <= 1.0)
                        & (f["close_loc"] <= 1.0 - p["close_loc"])
                    )})
    # A breakout can fail when the move is already overcrowded.  This family
    # deliberately tests the opposite mechanism: accepted range break with
    # neutral/early positioning, so continuation has room to develop.  It is
    # independent of the core's lower-extension/OI-shock entry.
    for lookback in (48, 288):
        for crowd_low, crowd_high in ((0.20, 0.80), (0.30, 0.70), (0.40, 0.60)):
            for expansion in (1.10, 1.35, 1.60):
                for loc in (0.60, 0.70):
                    p = {"lookback": lookback, "crowd_low": crowd_low, "crowd_high": crowd_high, "range_expansion": expansion, "close_loc": loc}
                    out.append({"family": "uncrowded_breakout_continuation", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["close"] > f[f"prior_high{p['lookback']}"])
                        & (f[f"range_expansion{p['lookback']}"] >= p["range_expansion"])
                        & (f["close_loc"] >= p["close_loc"])
                        & f["crowd_pct288"].between(p["crowd_low"], p["crowd_high"])
                        & (f["flow_ratio"] >= 0.0)
                    )})
                    out.append({"family": "uncrowded_breakout_continuation", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                        (f["close"] < f[f"prior_low{p['lookback']}"])
                        & (f[f"range_expansion{p['lookback']}"] >= p["range_expansion"])
                        & (f["close_loc"] <= 1.0 - p["close_loc"])
                        & f["crowd_pct288"].between(p["crowd_low"], p["crowd_high"])
                        & (f["flow_ratio"] <= 0.0)
                    )})
    for lookback in (48, 288):
        for oi_pct_floor in (0.60, 0.75, 0.90):
            for loc in (0.60, 0.70):
                p = {"lookback": lookback, "oi_pct_floor": oi_pct_floor, "close_loc": loc}
                out.append({"family": "fresh_oi_breakout_continuation", "side": "LONG", "params": p, "signal": lambda f, p=p: _entry_state(
                    (f["close"] > f[f"prior_high{p['lookback']}"])
                    & (f["oi_pct6_pct288"] >= p["oi_pct_floor"])
                    & (f["close_loc"] >= p["close_loc"])
                    & (f["taker_ls"] >= 1.0)
                )})
                out.append({"family": "fresh_oi_breakout_continuation", "side": "SHORT", "params": p, "signal": lambda f, p=p: _entry_state(
                    (f["close"] < f[f"prior_low{p['lookback']}"])
                    & (f["oi_pct6_pct288"] >= p["oi_pct_floor"])
                    & (f["close_loc"] <= 1.0 - p["close_loc"])
                    & (f["taker_ls"] <= 1.0)
                )})
    return out


def _attach_cross_asset(frames: dict[str, pd.DataFrame]) -> None:
    returns = pd.DataFrame({symbol: frame["close"].pct_change(48) for symbol, frame in frames.items()})
    peer = returns.median(axis=1, skipna=True)
    for symbol, frame in frames.items():
        for horizon in (48, 96, 288):
            own = frame["close"].pct_change(horizon)
            basket = pd.DataFrame({s: other["close"].pct_change(horizon) for s, other in frames.items()}).median(axis=1, skipna=True)
            frame[f"rs{horizon}"] = own - basket.reindex(frame.index)
        frame["peer_ret48"] = peer.reindex(frame.index)


def _non_overlapping(signal: pd.Series, horizon: int) -> np.ndarray:
    positions = np.flatnonzero(signal.fillna(False).to_numpy(dtype=bool))
    selected: list[int] = []
    last = -10**9
    for position in positions:
        if int(position) >= last + horizon:
            selected.append(int(position))
            last = int(position)
    return np.asarray(selected, dtype=int)


def _trade_values(frame: pd.DataFrame, positions: np.ndarray, horizon: int, side: str, cost_bps: float = ROUND_TRIP_COST_BPS) -> np.ndarray:
    if len(positions) == 0:
        return np.empty(0, dtype=float)
    entry_pos = positions + 1
    exit_pos = positions + horizon
    valid = (entry_pos < len(frame)) & (exit_pos < len(frame))
    positions, entry_pos, exit_pos = positions[valid], entry_pos[valid], exit_pos[valid]
    if len(positions) == 0:
        return np.empty(0, dtype=float)
    entry = frame["open"].to_numpy(dtype=float)[entry_pos]
    exit_price = frame["close"].to_numpy(dtype=float)[exit_pos]
    direction = 1.0 if side == "LONG" else -1.0
    return ((exit_price - entry) / entry * 10000.0 * direction - float(cost_bps)).astype(float)


def _summary(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"trades": 0, "net_return_bps": None, "avg_return_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values)
    dd = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(values)),
        "net_return_bps": float(values.sum()),
        "avg_return_bps": float(values.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((values > 0).mean()),
        "max_dd_bps": float(dd.max()) if len(dd) else 0.0,
    }


def _controls(frame: pd.DataFrame, signal: pd.Series, positions: np.ndarray, horizon: int, side: str, holdout_start: pd.Timestamp, scope_end: pd.Timestamp) -> dict[str, Any]:
    actual = _trade_values(frame, positions, horizon, side)
    # Keep the empty timestamp index timezone-compatible with the split
    # boundaries.  ``pd.DatetimeIndex([])`` is tz-naive by default and raises
    # on an otherwise valid zero-trade symbol when compared with UTC bounds.
    if len(actual):
        times = frame.index[positions[: len(actual)]]
    else:
        times = pd.DatetimeIndex([], tz=getattr(holdout_start, "tz", None))
    train_mask = times < holdout_start
    recent_mask = times >= scope_end - pd.Timedelta(days=120)
    holdout_mask = times >= holdout_start
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_positions = _non_overlapping(signal.shift(shift).fillna(False), horizon)
        shifted[str(shift)] = _summary(_trade_values(frame, shifted_positions, horizon, side))
    eligible = np.arange(0, max(0, len(frame) - horizon - 1), dtype=int)
    eligible_values = _trade_values(frame, eligible, horizon, side)
    rng = np.random.default_rng(20260830)
    random_totals: list[float] = []
    if len(actual) and len(eligible_values) >= len(actual):
        for _ in range(100):
            random_totals.append(float(rng.choice(eligible_values, size=len(actual), replace=False).sum()))
    fold_values: list[dict[str, Any]] = []
    if len(actual):
        fold_edges = np.linspace(0, len(actual), 7, dtype=int)
        for i in range(6):
            fold = actual[fold_edges[i]:fold_edges[i + 1]]
            fold_values.append({"fold": i + 1, **_summary(fold)})
    boot_positive = None
    if len(actual) >= 5:
        samples = rng.choice(actual, size=(1000, len(actual)), replace=True).sum(axis=1)
        boot_positive = float((samples > 0).mean())
    return {
        "full": _summary(actual),
        "train": _summary(actual[train_mask]),
        "holdout": _summary(actual[holdout_mask]),
        "recent_120d": _summary(actual[recent_mask]),
        "stress": _summary(actual - STRESS_EXTRA_COST_BPS),
        "shifted": shifted,
        "random": {"runs": len(random_totals), "p90_total_bps": float(np.percentile(random_totals, 90)) if random_totals else None, "actual_total_bps": float(actual.sum()) if len(actual) else None, "beaten": bool(random_totals and actual.sum() > np.percentile(random_totals, 90))},
        "walk_forward": {"folds": fold_values, "positive_fold_count": int(sum(item["net_return_bps"] is not None and item["net_return_bps"] > 0 for item in fold_values))},
        "monte_carlo": {"runs": 1000 if boot_positive is not None else 0, "terminal_positive_rate": boot_positive},
    }


def run_screen(
    *,
    scope_days: int = 730,
    data_dir: str | Path = "data/historical",
    futures_dir: str | Path = "data/futures_context",
    top_n: int = 100,
    side: str = "LONG",
) -> dict[str, Any]:
    # This screen is intentionally LONG-only for the active research goal.
    # Keep the opposite-side definitions in ``_families`` for historical
    # reproducibility, but never allow them into a run unless a future caller
    # explicitly changes this guard in a separate, scoped experiment.
    normalized_side = str(side).upper()
    if normalized_side != "LONG":
        raise ValueError("independent_5m_mechanism_screen is locked to LONG")
    family_specs = [spec for spec in _families() if str(spec.get("side", "")).upper() == normalized_side]
    raw: dict[str, pd.DataFrame] = {}
    latest = []
    for symbol in SYMBOLS:
        path = Path(data_dir) / f"{symbol}USDT_5m.parquet"
        data = pd.read_parquet(path, columns=["timestamp"])
        if "timestamp" in data.columns:
            latest.append(pd.to_datetime(data["timestamp"], utc=True, errors="coerce").max())
    scope_end = min(latest)
    for symbol in SYMBOLS:
        raw[symbol] = _read_symbol(symbol, data_dir, scope_end, scope_days, futures_dir)
    frames = {symbol: _build_frame(frame) for symbol, frame in raw.items()}
    _attach_cross_asset(frames)
    holdout_start = scope_end - pd.Timedelta(days=max(1, round(scope_days * 0.30)))
    # A signal is independent of the exit horizon.  Cache it once per family
    # and symbol instead of rebuilding the same pandas boolean expression five
    # times (one for each horizon).
    signal_cache: list[dict[str, pd.Series]] = []
    for spec in family_specs:
        signal_cache.append({
            symbol: spec["signal"](frame).fillna(False).astype(bool)
            for symbol, frame in frames.items()
        })
    candidates: list[dict[str, Any]] = []
    for spec_index, spec in enumerate(family_specs):
        for horizon in HORIZONS:
            pooled_values: list[np.ndarray] = []
            pooled_times: list[pd.DatetimeIndex] = []
            by_symbol: dict[str, Any] = {}
            for symbol, frame in frames.items():
                signal = signal_cache[spec_index][symbol]
                positions = _non_overlapping(signal, horizon)
                values = _trade_values(frame, positions, horizon, spec["side"])
                positions = positions[: len(values)]
                pooled_values.append(values)
                pooled_times.append(frame.index[positions] if len(values) else pd.DatetimeIndex([]))
                by_symbol[symbol] = {"signals": int(signal.sum()), "trades": int(len(values)), "summary": _summary(values)}
            values = np.concatenate(pooled_values) if pooled_values else np.empty(0, dtype=float)
            times = pooled_times[0].append(pooled_times[1:]) if pooled_times else pd.DatetimeIndex([])
            order = np.argsort(times.to_numpy()) if len(times) else np.empty(0, dtype=int)
            values = values[order] if len(values) else values
            times = times[order] if len(times) else times
            full = _summary(values)
            train = _summary(values[times < holdout_start]) if len(values) else _summary(values)
            holdout = _summary(values[times >= holdout_start]) if len(values) else _summary(values)
            candidates.append({"family": spec["family"], "side": spec["side"], "params": spec["params"], "horizon_bars": horizon, "full": full, "train": train, "holdout": holdout, "by_symbol": by_symbol, "signal_count": int(sum(item["signals"] for item in by_symbol.values()))})
    ranked = sorted(candidates, key=lambda x: (x["train"].get("net_return_bps") if x["train"].get("net_return_bps") is not None else -math.inf, x["train"].get("pf") or -math.inf), reverse=True)
    # Full controls only for a compact, train-first shortlist; this avoids
    # silently turning a discovery grid into a validation optimizer.
    shortlist = ranked[: max(20, int(top_n))]
    for item in shortlist:
        spec = next(spec for spec in family_specs if spec["family"] == item["family"] and spec["side"] == item["side"] and spec["params"] == item["params"])
        horizon = int(item["horizon_bars"])
        all_controls = []
        for symbol, frame in frames.items():
            signal = spec["signal"](frame).fillna(False).astype(bool)
            positions = _non_overlapping(signal, horizon)
            all_controls.append({"symbol": symbol, **_controls(frame, signal, positions, horizon, spec["side"], holdout_start, scope_end)})
        item["controls"] = all_controls
    return {
        "schema_version": "independent_5m_mechanism_screen_v1",
        "report": "INDEPENDENT_5M_MECHANISM_SCREEN",
        "strategy_role": "INDEPENDENT_ALTERNATIVE",
        "core_link": None,
        "entry_exit_owned": True,
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "side_scope": "LONG_ONLY",
        "timeframe": "5m",
        "scope": {"scope_days": scope_days, "scope_start": (scope_end - pd.Timedelta(days=scope_days)).isoformat(), "scope_end": scope_end.isoformat(), "holdout_start": holdout_start.isoformat()},
        "execution_contract": {"entry": "closed signal N -> next 5m open", "exit": "fixed horizon owned by this mechanism", "round_trip_cost_bps": ROUND_TRIP_COST_BPS, "stress_extra_cost_bps": STRESS_EXTRA_COST_BPS, "horizons": list(HORIZONS)},
        "selection_policy": "train-first discovery; compact shortlist receives controls; no candidate/shadow mutation",
        "candidate_count": len(candidates),
        "ranked": ranked[: max(1, int(top_n))],
        "all_candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--side", choices=["LONG"], default="LONG", help="Active research side; this screen is locked to LONG.")
    parser.add_argument("--save", default="analysis/reports/independent_5m_mechanism_screen_730d_20260830.json")
    args = parser.parse_args()
    report = run_screen(scope_days=max(180, int(args.scope_days)), data_dir=args.data_dir, futures_dir=args.futures_dir, top_n=max(20, int(args.top_n)), side=args.side)
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "candidate_count": report["candidate_count"], "shortlist": len(report["ranked"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
