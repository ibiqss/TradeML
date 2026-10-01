# -*- coding: utf-8 -*-
"""Independent, symmetric alpha families for research and shadow replay."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Mapping

import numpy as np
import pandas as pd

from analysis.strategy_factory.alpha_contracts import DECISION_COLUMNS, empty_decisions


def _series(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column in frame.columns:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(default, index=frame.index, dtype=float)


def _bool(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame.columns:
        return frame[column].fillna(False).astype(bool)
    return pd.Series(False, index=frame.index)


def _score(*conditions: pd.Series) -> pd.Series:
    if not conditions:
        return pd.Series(0.0)
    values = pd.concat([condition.astype(float) for condition in conditions], axis=1)
    return values.mean(axis=1).fillna(0.0).clip(0.0, 1.0)


def _json_evidence(family: str, columns: list[str]) -> str:
    return json.dumps(
        {
            "mechanism": family,
            "causal_features": columns,
            "future_labels_used_for_entry": False,
        },
        separators=(",", ":"),
    )


def _decisions(
    frame: pd.DataFrame,
    *,
    family: str,
    symbol: str,
    timeframe: str,
    long_mask: pd.Series,
    short_mask: pd.Series,
    long_confidence: pd.Series,
    short_confidence: pd.Series,
    long_invalidation: pd.Series,
    short_invalidation: pd.Series,
    entry_archetype: str,
    invalidation: str,
    exit_profile: str,
    evidence_columns: list[str],
) -> pd.DataFrame:
    out = empty_decisions(frame.index, family, symbol, timeframe)
    long_mask = long_mask.reindex(frame.index).fillna(False).astype(bool)
    short_mask = short_mask.reindex(frame.index).fillna(False).astype(bool)
    # A conflict is a WATCH state rather than an implicit choice.
    conflict = long_mask & short_mask
    long_mask &= ~conflict
    short_mask &= ~conflict
    out.loc[long_mask, "action"] = "ENTER"
    out.loc[short_mask, "action"] = "ENTER"
    out.loc[long_mask, "side"] = "LONG"
    out.loc[short_mask, "side"] = "SHORT"
    out.loc[long_mask, "confidence"] = long_confidence.reindex(frame.index).fillna(0.0).clip(0.0, 1.0)[long_mask]
    out.loc[short_mask, "confidence"] = short_confidence.reindex(frame.index).fillna(0.0).clip(0.0, 1.0)[short_mask]
    out.loc[long_mask, "invalidation_price"] = long_invalidation.reindex(frame.index)[long_mask]
    out.loc[short_mask, "invalidation_price"] = short_invalidation.reindex(frame.index)[short_mask]
    out.loc[long_mask | short_mask, "entry_archetype"] = entry_archetype
    out.loc[long_mask | short_mask, "invalidation"] = invalidation
    out.loc[long_mask | short_mask, "exit_profile"] = exit_profile
    close = _series(frame, "close")
    atr = _series(frame, "atr_14", _series(frame, "pa_atr"))
    invalidation_price = pd.to_numeric(out["invalidation_price"], errors="coerce")
    out["invalidation_price"] = invalidation_price
    out["stop_distance_atr"] = (close - invalidation_price).abs() / atr.replace(0.0, np.nan)
    out["stop_distance_pct"] = (
        (close - invalidation_price).abs() / close.replace(0.0, np.nan)
    )
    out["evidence_json"] = _json_evidence(family, evidence_columns)
    out.loc[~(long_mask | short_mask), "evidence_json"] = "{}"
    return out[DECISION_COLUMNS]


class AlphaFamily(ABC):
    """A signal producer with no execution side effects."""

    family_id: str = "abstract"

    @abstractmethod
    def evaluate(
        self,
        frame: pd.DataFrame,
        *,
        symbol: str,
        timeframe: str,
        peer_frames: Mapping[str, pd.DataFrame] | None = None,
    ) -> pd.DataFrame:
        raise NotImplementedError


class TrendContinuationFamily(AlphaFamily):
    family_id = "trend_continuation"

    def evaluate(self, frame: pd.DataFrame, *, symbol: str, timeframe: str, peer_frames=None) -> pd.DataFrame:
        close = _series(frame, "close")
        atr = _series(frame, "atr_14", _series(frame, "pa_atr"))
        ema50 = _series(frame, "ema_50", _series(frame, "pa_ema50"))
        ema200 = _series(frame, "ema_200")
        slope = _series(frame, "ema_50_slope_12_pct", _series(frame, "pa_ema50_slope"))
        prior_high = _series(frame, "prior_high_20", _series(frame, "pa_prior_high"))
        prior_low = _series(frame, "prior_low_20", _series(frame, "pa_prior_low"))
        prior_high_5 = frame["high"].shift(1).rolling(5, min_periods=5).max()
        prior_low_5 = frame["low"].shift(1).rolling(5, min_periods=5).min()
        loc = _series(frame, "close_location_pct")
        impulse = _series(frame, "impulse_signed_atr")
        long_pullback = (frame["low"] <= ema50 + 0.60 * atr) & (close > ema50) & (close > prior_high_5)
        short_pullback = (frame["high"] >= ema50 - 0.60 * atr) & (close < ema50) & (close < prior_low_5)
        long_break = close > prior_high
        short_break = close < prior_low
        long_mask = (long_break | long_pullback) & (slope >= 0.0) & (close >= ema200) & (loc >= 0.50) & (impulse > -0.5)
        short_mask = (short_break | short_pullback) & (slope <= 0.0) & (close <= ema200) & (loc <= 0.50) & (impulse < 0.5)
        long_score = _score(long_break, long_pullback, slope >= 0.0, close >= ema200, loc >= 0.50)
        short_score = _score(short_break, short_pullback, slope <= 0.0, close <= ema200, loc <= 0.50)
        return _decisions(
            frame,
            family=self.family_id,
            symbol=symbol,
            timeframe=timeframe,
            long_mask=long_mask,
            short_mask=short_mask,
            long_confidence=0.50 + 0.50 * long_score,
            short_confidence=0.50 + 0.50 * short_score,
            long_invalidation=pd.concat([prior_low, close - 1.50 * atr], axis=1).min(axis=1),
            short_invalidation=pd.concat([prior_high, close + 1.50 * atr], axis=1).max(axis=1),
            entry_archetype="breakout_or_pullback_continuation",
            invalidation="structure_or_atr_failure",
            exit_profile="structure_trailing_with_atr_timeout",
            evidence_columns=["prior_high_20", "prior_low_20", "ema_50_slope_12_pct", "impulse_signed_atr"],
        )


class VolatilityExpansionFamily(AlphaFamily):
    family_id = "volatility_expansion"

    def evaluate(self, frame: pd.DataFrame, *, symbol: str, timeframe: str, peer_frames=None) -> pd.DataFrame:
        close = _series(frame, "close")
        high = _series(frame, "high")
        low = _series(frame, "low")
        atr = _series(frame, "atr_14", _series(frame, "pa_atr"))
        prior_high = _series(frame, "prior_high_20", _series(frame, "pa_prior_high"))
        prior_low = _series(frame, "prior_low_20", _series(frame, "pa_prior_low"))
        atr_rank = _series(frame, "atr_pct_rank_200")
        expansion = _series(frame, "range_expansion_ratio", _series(frame, "pa_range_expansion"))
        rvol = _series(frame, "rvol_20", _series(frame, "pa_relative_volume"))
        loc = _series(frame, "close_location_pct")
        compressed = atr_rank.shift(1).le(0.55) | _series(frame, "range_width_atr_20").shift(1).le(8.0)
        displacement = expansion.ge(1.20) & rvol.ge(1.0)
        long_mask = compressed & displacement & (close > prior_high) & (loc >= 0.55)
        short_mask = compressed & displacement & (close < prior_low) & (loc <= 0.45)
        long_score = _score(compressed, displacement, close > prior_high, loc >= 0.55)
        short_score = _score(compressed, displacement, close < prior_low, loc <= 0.45)
        return _decisions(
            frame,
            family=self.family_id,
            symbol=symbol,
            timeframe=timeframe,
            long_mask=long_mask,
            short_mask=short_mask,
            long_confidence=0.50 + 0.50 * long_score,
            short_confidence=0.50 + 0.50 * short_score,
            long_invalidation=pd.concat([prior_high, close - 1.25 * atr], axis=1).min(axis=1),
            short_invalidation=pd.concat([prior_low, close + 1.25 * atr], axis=1).max(axis=1),
            entry_archetype="compression_displacement_acceptance",
            invalidation="breakout_level_reclaim",
            exit_profile="expansion_decay_or_atr_trailing",
            evidence_columns=["atr_pct_rank_200", "range_expansion_ratio", "rvol_20", "prior_high_20", "prior_low_20"],
        )


class LiquidityReversalFamily(AlphaFamily):
    family_id = "liquidity_reversal"

    def evaluate(self, frame: pd.DataFrame, *, symbol: str, timeframe: str, peer_frames=None) -> pd.DataFrame:
        close = _series(frame, "close")
        high = _series(frame, "high")
        low = _series(frame, "low")
        atr = _series(frame, "atr_14", _series(frame, "pa_atr"))
        prior_high = _series(frame, "prior_high_20", _series(frame, "pa_prior_high"))
        prior_low = _series(frame, "prior_low_20", _series(frame, "pa_prior_low"))
        loc = _series(frame, "close_location_pct")
        lower_wick = _series(frame, "lower_wick_to_range")
        upper_wick = _series(frame, "upper_wick_to_range")
        flow = _series(frame, "delta_ratio", _series(frame, "agg_delta_ratio", 0.0))
        long_mask = (low < prior_low) & (close > prior_low) & (loc >= 0.55) & (lower_wick >= 0.25) & (flow >= -0.20)
        short_mask = (high > prior_high) & (close < prior_high) & (loc <= 0.45) & (upper_wick >= 0.25) & (flow <= 0.20)
        long_score = _score(low < prior_low, close > prior_low, loc >= 0.55, lower_wick >= 0.25, flow >= -0.20)
        short_score = _score(high > prior_high, close < prior_high, loc <= 0.45, upper_wick >= 0.25, flow <= 0.20)
        return _decisions(
            frame,
            family=self.family_id,
            symbol=symbol,
            timeframe=timeframe,
            long_mask=long_mask,
            short_mask=short_mask,
            long_confidence=0.50 + 0.50 * long_score,
            short_confidence=0.50 + 0.50 * short_score,
            long_invalidation=low - 0.25 * atr,
            short_invalidation=high + 0.25 * atr,
            entry_archetype="liquidity_sweep_reclaim",
            invalidation="sweep_extreme_failure",
            exit_profile="opposite_balance_or_measured_rotation",
            evidence_columns=["prior_high_20", "prior_low_20", "lower_wick_to_range", "upper_wick_to_range", "delta_ratio"],
        )


class BalanceRotationFamily(AlphaFamily):
    family_id = "balance_rotation"

    def evaluate(self, frame: pd.DataFrame, *, symbol: str, timeframe: str, peer_frames=None) -> pd.DataFrame:
        close = _series(frame, "close")
        high = _series(frame, "high")
        low = _series(frame, "low")
        atr = _series(frame, "atr_14", _series(frame, "pa_atr"))
        position = _series(frame, "range_position_20")
        atr_rank = _series(frame, "atr_pct_rank_200")
        loc = _series(frame, "close_location_pct")
        vwap_side = close - _series(frame, "vwap_96", close)
        balance = atr_rank.le(0.75) & _series(frame, "range_width_atr_20").between(2.0, 16.0)
        long_mask = balance & (position <= 0.20) & (loc >= 0.55) & (close >= frame["open"])
        short_mask = balance & (position >= 0.80) & (loc <= 0.45) & (close <= frame["open"])
        long_score = _score(balance, position <= 0.20, loc >= 0.55, close >= frame["open"], vwap_side <= 0)
        short_score = _score(balance, position >= 0.80, loc <= 0.45, close <= frame["open"], vwap_side >= 0)
        return _decisions(
            frame,
            family=self.family_id,
            symbol=symbol,
            timeframe=timeframe,
            long_mask=long_mask,
            short_mask=short_mask,
            long_confidence=0.50 + 0.50 * long_score,
            short_confidence=0.50 + 0.50 * short_score,
            long_invalidation=low - 0.35 * atr,
            short_invalidation=high + 0.35 * atr,
            entry_archetype="balance_edge_rotation",
            invalidation="balance_edge_failure",
            exit_profile="vwap_or_balance_midpoint",
            evidence_columns=["range_position_20", "range_width_atr_20", "atr_pct_rank_200", "vwap_96"],
        )


class RelativeStrengthFamily(AlphaFamily):
    family_id = "relative_strength"

    def evaluate(self, frame: pd.DataFrame, *, symbol: str, timeframe: str, peer_frames=None) -> pd.DataFrame:
        close = _series(frame, "close")
        high = _series(frame, "high")
        low = _series(frame, "low")
        atr = _series(frame, "atr_14", _series(frame, "pa_atr"))
        relative_z = _series(frame, "relative_strength_z_96")
        relative = _series(frame, "relative_strength_24")
        loc = _series(frame, "close_location_pct")
        peer_count = _series(frame, "peer_count", 0.0)
        ready = peer_count.ge(2) & relative_z.notna()
        long_mask = ready & (relative_z <= -1.25) & (loc >= 0.55) & (close >= frame["open"])
        short_mask = ready & (relative_z >= 1.25) & (loc <= 0.45) & (close <= frame["open"])
        long_score = _score(ready, relative_z <= -1.25, loc >= 0.55, close >= frame["open"])
        short_score = _score(ready, relative_z >= 1.25, loc <= 0.45, close <= frame["open"])
        return _decisions(
            frame,
            family=self.family_id,
            symbol=symbol,
            timeframe=timeframe,
            long_mask=long_mask,
            short_mask=short_mask,
            long_confidence=0.50 + 0.50 * long_score,
            short_confidence=0.50 + 0.50 * short_score,
            long_invalidation=low - 0.50 * atr,
            short_invalidation=high + 0.50 * atr,
            entry_archetype="cross_asset_leader_laggard_reversion",
            invalidation="relative_strength_continuation_against_entry",
            exit_profile="relative_strength_mean_reversion_or_timeout",
            evidence_columns=["relative_strength_24", "relative_strength_z_96", "peer_basket_return_24", "peer_count"],
        )


DEFAULT_ALPHA_FAMILIES: tuple[AlphaFamily, ...] = (
    TrendContinuationFamily(),
    VolatilityExpansionFamily(),
    LiquidityReversalFamily(),
    BalanceRotationFamily(),
    RelativeStrengthFamily(),
)


def evaluate_all_families(
    frame: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    peer_frames: Mapping[str, pd.DataFrame] | None = None,
    families: tuple[AlphaFamily, ...] = DEFAULT_ALPHA_FAMILIES,
) -> dict[str, pd.DataFrame]:
    return {
        family.family_id: family.evaluate(
            frame,
            symbol=symbol,
            timeframe=timeframe,
            peer_frames=peer_frames,
        )
        for family in families
    }
