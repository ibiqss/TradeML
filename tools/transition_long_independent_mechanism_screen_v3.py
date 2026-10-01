# -*- coding: utf-8 -*-
"""Research-only independent mechanism screen for TRANSITION LONG.

Each family below is a standalone causal story.  Families are never OR-ed
together and returns are not added across mechanisms.  The only pooling is
BTC/ETH/SOL inside the same family so that a mechanism can be compared on the
common Transition sleeve.  This module cannot create candidates or bundles.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from tools import transition_episode_long_search as base
from tools.transition_long_mechanism_screen_v2 import _prepare

SYMBOLS = base.SYMBOLS
REGIME = "TRANSITION"
HORIZONS = (96, 144, 192, 288, 432, 720, 960, 1200, 1440)
WINDOWS = (6, 12, 24, 36)
BASE_COST = 20.0
STRESS_EXTRA = 40.0


def _stats(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    w, l = v[v > 0], v[v < 0]
    eq = np.cumsum(v)
    dd = np.maximum.accumulate(eq) - eq
    return {
        "trades": int(len(v)),
        "net_bps": float(v.sum()),
        "avg_bps": float(v.mean()),
        "pf": float(w.sum() / abs(l.sum())) if len(l) else None,
        "win_rate": float((v > 0).mean()),
        "max_dd_bps": float(dd.max()),
    }


def _families() -> dict[str, tuple[str, Callable[[pd.DataFrame], pd.Series]]]:
    def onset_bull(f: pd.DataFrame) -> pd.Series:
        # State-change hypothesis: early Transition becomes accepted in a
        # bullish direction; no range breakout is required.
        return (
            f["transition_age"].between(1, 3)
            & (f["return24"] >= 0.0)
            & (f["ema_gap"] >= 0.0)
            & (f["close"] > f["ema12"])
            & (f["peer_basket_return_24"] >= 0.0)
            & (f["relative_strength_24"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
        )

    def bear_to_bull_reclaim(f: pd.DataFrame) -> pd.Series:
        prior = (
            (f["return24"].shift(1) <= 0.0)
            & (f["ema_gap"].shift(1) <= 0.0)
            & (f["relative_strength_24"].shift(1) <= 0.0)
        )
        return (
            (f["transition_age"] <= 16)
            & prior
            & (f["close"].shift(1) <= f["ema24"].shift(1))
            & (f["close"] > f["ema24"])
            & (f["close_location"] >= 0.55)
            & (f["peer_basket_return_24"] > f["peer_basket_return_24"].shift(3))
            & (f["relative_strength_24"] > f["relative_strength_24"].shift(3))
            & (f["flow_delta"] >= 0.0)
        )

    def impulse_pullback_reclaim(f: pd.DataFrame) -> pd.Series:
        impulse = (f["close"].pct_change(6) >= 0.01).rolling(12, min_periods=1).max().shift(1) >= 1.0
        return (
            (f["transition_age"] >= 1)
            & impulse
            & (f["low"] <= f["ema24"])
            & (f["close"] > f["ema24"])
            & (f["close_location"] >= 0.55)
            & (f["flow_delta"] >= 0.0)
        )

    def vwap_rotation_reclaim(f: pd.DataFrame) -> pd.Series:
        vwap = f["quote_volume"].rolling(24, min_periods=12).sum() / f["volume"].rolling(24, min_periods=12).sum()
        return (
            (f["transition_age"] >= 1)
            & (f["close"].shift(1) <= vwap.shift(1))
            & (f["close"] > vwap)
            & (vwap.pct_change(6) >= 0.0)
            & (f["relative_strength_24"] > f["relative_strength_24"].shift(3))
            & (f["peer_basket_return_24"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
        )

    def oi_funding_reacceleration(f: pd.DataFrame) -> pd.Series:
        prior_flush = (
            (f["oi_pct_6"].shift(1) <= -0.01)
            & (f["funding_z_48"].shift(1) <= 0.0)
        )
        return (
            (f["transition_age"] >= 1)
            & prior_flush
            & (f["oi_pct_6"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
            & (f["close"] > f["ema12"])
            & (f["close_location"] >= 0.55)
        )

    def lower_sweep_absorption(f: pd.DataFrame) -> pd.Series:
        sweep = (
            (f["low"] < f["low48_prev"])
            & (f["close"] > f["low48_prev"])
            & (f["close_location"] >= 0.60)
        )
        sell_attack = f["agg_large_sell_quote_10k"] > f["sell_p90_10k_240"]
        return (
            (f["transition_age"] >= 1)
            & sweep
            & sell_attack
            & (f["large_delta_ratio_10k"] <= -0.03)
            & (f["flow_delta"] >= 0.0)
            & (f["oi_pct_6"] <= 0.0)
        )

    def compression_release(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["compression_ratio96"].shift(1) <= 0.80)
            & (f["range_ratio"] >= 1.0)
            & (f["close_location"] >= 0.60)
            & (f["close"] > f["high20_prev"])
            & (f["flow_delta"] >= 0.0)
        )

    def breadth_thrust(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["peer_basket_return_24"] >= 0.005)
            & (f["peer_basket_return_24"] > f["peer_basket_return_24"].shift(3))
            & (f["peer_count"] >= 1.0)
            & (f["relative_strength_24"] >= 0.0)
            & (f["close"] > f["ema24"])
            & (f["close_location"] >= 0.55)
        )

    def midrange_acceptance(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["close"].shift(1) <= f["mid48_prev"].shift(1))
            & (f["close"] > f["mid48_prev"])
            & (f["close_location"] >= 0.55)
            & (f["close"].pct_change(6) >= 0.0)
            & (f["flow_delta"] >= 0.0)
            & (f["peer_basket_return_24"] >= 0.0)
        )

    def body_volume_acceptance(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["close"] > f["open"])
            & ((f["close"] - f["open"]) >= 0.55 * f["range"])
            & (f["rvol20"] >= 1.0)
            & (f["close_location"] >= 0.65)
            & (f["close"] > f["high20_prev"])
            & (f["taker_buy_ratio"] >= 0.52)
        )

    def ema_reclaim_persistence(f: pd.DataFrame) -> pd.Series:
        """A trend-state reclaim, without demanding a local breakout."""
        cross = (f["close"].shift(1) <= f["ema24"].shift(1)) & (f["close"] > f["ema24"])
        return (
            (f["transition_age"] >= 1)
            & cross
            & (f["ema_slope6"] >= 0.0)
            & (f["return24"] >= -0.005)
            & (f["peer_basket_return_24"] >= 0.0)
            & (f["relative_strength_24"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
            & (f["close_location"] >= 0.55)
        )

    def trend_pullback_hold(f: pd.DataFrame) -> pd.Series:
        """An earlier impulse is held at EMA24; entry is on the hold, not the breakout."""
        prior_impulse = f["close"].pct_change(12).shift(1) >= 0.015
        return (
            (f["transition_age"] >= 1)
            & prior_impulse
            & (f["low"] <= f["ema24"])
            & (f["close"] > f["ema24"])
            & (f["close_location"] >= 0.55)
            & (f["flow_delta"] >= 0.0)
            & (f["oi_pct_6"] >= -0.005)
            & (f["relative_strength_24"] >= 0.0)
        )

    def vwap_hold_after_push(f: pd.DataFrame) -> pd.Series:
        vwap = f["quote_volume"].rolling(24, min_periods=12).sum() / f["volume"].rolling(24, min_periods=12).sum()
        held = (f["low"] <= vwap) & (f["close"] > vwap) & (f["close"].shift(1) > vwap.shift(1))
        return (
            (f["transition_age"] >= 1)
            & held
            & (vwap.pct_change(6) >= 0.0)
            & (f["relative_strength_24"] >= 0.0)
            & (f["peer_basket_return_24"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
            & (f["close_location"] >= 0.55)
        )

    def oi_flush_flow_recovery(f: pd.DataFrame) -> pd.Series:
        prior_flush = (
            (f["oi_pct_6"].shift(1) <= -0.01)
            & (f["funding_z_48"].shift(1) <= 0.0)
        )
        return (
            (f["transition_age"] >= 1)
            & prior_flush
            & (f["oi_pct_6"] > f["oi_pct_6"].shift(1))
            & (f["flow_delta"] >= 0.0)
            & (f["close"] > f["ema24"])
            & (f["close_location"] >= 0.55)
            & (f["close"].pct_change(6) >= 0.0)
        )

    def compression_midrange_release(f: pd.DataFrame) -> pd.Series:
        # Balance leaves compression and is accepted through the midpoint,
        # deliberately without a local-high breakout requirement.
        return (
            (f["transition_age"] >= 1)
            & (f["compression_ratio96"].shift(1) <= 0.85)
            & (f["close"].shift(1) <= f["mid48_prev"].shift(1))
            & (f["close"] > f["mid48_prev"])
            & (f["range_ratio"].between(0.75, 1.35))
            & (f["close_location"] >= 0.55)
            & (f["flow_delta"] >= 0.0)
            & (f["peer_basket_return_24"] >= 0.0)
        )

    def relative_strength_cross_acceptance(f: pd.DataFrame) -> pd.Series:
        cross = (f["relative_strength_24"].shift(1) < 0.0) & (f["relative_strength_24"] >= 0.0)
        return (
            (f["transition_age"] >= 1)
            & cross
            & (f["peer_basket_return_24"] >= 0.0)
            & (f["close"] > f["ema24"])
            & (f["ema_slope6"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
            & (f["close_location"] >= 0.55)
        )

    def two_bar_sponsorship(f: pd.DataFrame) -> pd.Series:
        positive_body = f["close"] > f["open"]
        return (
            (f["transition_age"] >= 1)
            & positive_body
            & positive_body.shift(1)
            & (f["taker_buy_ratio"] >= 0.50)
            & (f["taker_buy_ratio"].shift(1) >= 0.50)
            & (f["flow_delta"] >= 0.0)
            & (f["flow_delta"].shift(1) >= 0.0)
            & (f["oi_pct_6"] >= 0.0)
            & (f["close"] > f["ema12"])
            & (f["close_location"] >= 0.55)
        )

    def range_mid_reclaim(f: pd.DataFrame) -> pd.Series:
        cross = (f["close"].shift(1) <= f["mid48_prev"].shift(1)) & (f["close"] > f["mid48_prev"])
        return (
            (f["transition_age"] >= 1)
            & cross
            & (f["close"].pct_change(6) >= 0.0)
            & (f["ema_slope6"] >= 0.0)
            & (f["range_position48"] >= 0.45)
            & (f["flow_delta"] >= 0.0)
            & (f["close_location"] >= 0.55)
        )

    def two_stage_impulse_acceptance(f: pd.DataFrame) -> pd.Series:
        prior_impulse = f["close"].pct_change(6).shift(1) >= 0.01
        return (
            (f["transition_age"] >= 1)
            & prior_impulse
            & (f["close"] > f["open"])
            & ((f["close"] - f["open"]) >= 0.30 * f["range"])
            & (f["close"] > f["ema12"])
            & (f["close_location"] >= 0.60)
            & (f["flow_delta"] >= 0.0)
            & (f["oi_pct_6"] >= 0.0)
        )

    def sweep_then_ema_reclaim(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close"] > f["ema24"])
            & (f["close_location"] >= 0.60)
            & (f["flow_delta"] >= 0.0)
            & (f["oi_pct_6"] <= 0.0)
        )

    def lower_wick_absorption(f: pd.DataFrame) -> pd.Series:
        lower_wick = f["close"] - f["low"]
        sell_attack = f["agg_large_sell_quote_10k"] > f["sell_p90_10k_240"]
        return (
            (f["transition_age"] >= 1)
            & (lower_wick >= 0.40 * f["range"])
            & (f["close_location"] >= 0.65)
            & (f["rvol20"] >= 1.0)
            & sell_attack
            & (f["large_delta_ratio_10k"] <= -0.02)
            & (f["flow_delta"] >= 0.0)
        )

    def oi_price_sponsorship(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["close"] > f["ema24"])
            & (f["close"].pct_change(6) >= 0.0)
            & (f["oi_pct_6"] >= 0.005)
            & (f["flow_delta"] >= 0.0)
            & (f["funding_z_48"].between(-0.5, 0.5))
            & (f["close_location"] >= 0.55)
        )

    def flow_acceleration(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["flow_z48"] >= 0.0)
            & (f["flow_z48"] > f["flow_z48"].shift(3))
            & (f["flow_delta"] >= 0.0)
            & (f["close"] > f["ema24"])
            & (f["peer_basket_return_24"] >= 0.0)
            & (f["relative_strength_24"] >= 0.0)
        )

    def funding_neutral_continuation(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["funding_z_48"].between(-0.5, 0.5))
            & (f["close"] > f["ema24"])
            & (f["ema_slope6"] >= 0.0)
            & (f["close"].pct_change(6) >= 0.0)
            & (f["flow_delta"] >= 0.0)
            & (f["close_location"] >= 0.55)
        )

    def bullish_engulfing_acceptance(f: pd.DataFrame) -> pd.Series:
        previous_bear = f["close"].shift(1) < f["open"].shift(1)
        current_bull = f["close"] > f["open"]
        current_body = (f["close"] - f["open"]).abs()
        previous_body = (f["close"].shift(1) - f["open"].shift(1)).abs()
        return (
            (f["transition_age"] >= 1)
            & previous_bear
            & current_bull
            & (current_body >= previous_body)
            & (f["close"] > f["high"].shift(1))
            & (f["close_location"] >= 0.60)
            & (f["flow_delta"] >= 0.0)
        )

    def ema12_retest_hold(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["close"].shift(1) > f["ema12"].shift(1))
            & (f["low"] <= f["ema12"])
            & (f["close"] > f["ema12"])
            & (f["ema_slope6"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
            & (f["relative_strength_24"] >= 0.0)
            & (f["close_location"] >= 0.55)
        )

    def sweep_midrange_reclaim(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["low"] < f["low48_prev"])
            & (f["close"] > f["mid48_prev"])
            & (f["close_location"] >= 0.60)
            & (f["flow_delta"] >= 0.0)
            & (f["oi_pct_6"] <= 0.0)
            & (f["peer_basket_return_24"] >= 0.0)
        )

    def volume_dryup_reaccel(f: pd.DataFrame) -> pd.Series:
        return (
            (f["transition_age"] >= 1)
            & (f["rvol20"].shift(1) <= 0.80)
            & (f["rvol20"] >= 1.20)
            & (f["close"] > f["ema12"])
            & (f["close_location"] >= 0.60)
            & (f["flow_delta"] >= 0.0)
            & (f["peer_basket_return_24"] >= 0.0)
        )

    def close_location_followthrough(f: pd.DataFrame) -> pd.Series:
        positive = f["close"] > f["open"]
        return (
            (f["transition_age"] >= 1)
            & positive
            & positive.shift(1)
            & positive.shift(2)
            & (f["close_location"] >= 0.60)
            & (f["close_location"].shift(1) >= 0.60)
            & (f["close_location"].shift(2) >= 0.60)
            & (f["close"] > f["ema24"])
            & (f["flow_delta"] >= 0.0)
        )

    return {
        "onset_bull_acceptance": ("Early Transition state turns bullish without requiring a breakout.", onset_bull),
        "bear_to_bull_reclaim": ("A prior bearish state crosses back above EMA24 with improving peers and relative strength.", bear_to_bull_reclaim),
        "impulse_pullback_reclaim": ("A prior impulse is retested at EMA24 and reclaimed; continuation is the mechanism.", impulse_pullback_reclaim),
        "vwap_rotation_reclaim": ("Price is accepted back above rising 24h VWAP as relative strength improves.", vwap_rotation_reclaim),
        "oi_funding_reacceleration": ("An OI/funding flush is followed by renewed OI and positive flow.", oi_funding_reacceleration),
        "lower_sweep_absorption": ("Large aggressive selling sweeps the lower range and is absorbed/reclaimed.", lower_sweep_absorption),
        "compression_release": ("A compressed balance releases upward with volume and a strong close.", compression_release),
        "breadth_thrust": ("The peer basket accelerates and carries a coin above its medium trend.", breadth_thrust),
        "midrange_acceptance": ("Price accepts the prior 48h midpoint with constructive momentum.", midrange_acceptance),
        "body_volume_acceptance": ("A large positive body with abnormal volume is accepted above the local high.", body_volume_acceptance),
        "ema_reclaim_persistence": ("A trend-state EMA24 reclaim with peer, relative-strength and flow support, without requiring a breakout.", ema_reclaim_persistence),
        "trend_pullback_hold": ("An earlier impulse pulls back to EMA24 and holds with constructive participation.", trend_pullback_hold),
        "vwap_hold_after_push": ("Price holds a rising 24h VWAP after a push and retains cross-sectional support.", vwap_hold_after_push),
        "oi_flush_flow_recovery": ("An OI/funding flush is followed by OI and flow recovery above EMA24.", oi_flush_flow_recovery),
        "compression_midrange_release": ("Compression releases through the range midpoint without a local-high breakout.", compression_midrange_release),
        "relative_strength_cross_acceptance": ("Relative strength crosses from lagging to leading and is accepted above EMA24.", relative_strength_cross_acceptance),
        "two_bar_sponsorship": ("Two consecutive positive, flow/OI-sponsored candles establish acceptance above EMA12.", two_bar_sponsorship),
        "range_mid_reclaim": ("A midpoint reclaim with improving EMA slope and flow confirms balance acceptance.", range_mid_reclaim),
        "two_stage_impulse_acceptance": ("A prior impulse is accepted by a positive, flow/OI-supported follow-through candle without a local breakout requirement.", two_stage_impulse_acceptance),
        "sweep_then_ema_reclaim": ("A 20-bar lower sweep is reclaimed above EMA24 with constructive flow and falling/stable OI.", sweep_then_ema_reclaim),
        "lower_wick_absorption": ("Aggressive selling leaves a long lower wick, high close location and positive aggregate flow.", lower_wick_absorption),
        "oi_price_sponsorship": ("Price above EMA24 is sponsored by moderate OI growth, neutral funding and positive flow.", oi_price_sponsorship),
        "flow_acceleration": ("Positive flow z-score accelerates while price, peers and relative strength remain constructive.", flow_acceleration),
        "funding_neutral_continuation": ("Continuation occurs with neutral funding, rising EMA slope and positive short momentum.", funding_neutral_continuation),
        "bullish_engulfing_acceptance": ("A bullish engulfing candle is accepted above the prior high with positive flow.", bullish_engulfing_acceptance),
        "ema12_retest_hold": ("A prior EMA12 acceptance is retested and held with improving slope and relative strength.", ema12_retest_hold),
        "sweep_midrange_reclaim": ("A 48-bar lower sweep reclaims the range midpoint with positive flow and peer support.", sweep_midrange_reclaim),
        "volume_dryup_reaccel": ("A volume dry-up reaccelerates into a strong, peer-supported EMA12 acceptance.", volume_dryup_reaccel),
        "close_location_followthrough": ("Three consecutive high-close-location bullish candles establish follow-through above EMA24.", close_location_followthrough),
    }


def _positions(frame: pd.DataFrame, signal: pd.Series, window: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    values = signal.fillna(False).to_numpy(dtype=bool)
    out: list[int] = []
    for a, b in base._episodes(frame):
        a = max(a, int(frame.index.searchsorted(start, side="left")))
        b = min(b, int(frame.index.searchsorted(end, side="right")) - 1)
        stop = min(b, a + int(window) - 1)
        hits = np.flatnonzero(values[a : stop + 1])
        if len(hits):
            out.append(a + int(hits[0]))
    return out


def run(scope_days: int = 1800) -> dict[str, Any]:
    frames = base._load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prepare(f) for s, f in frames.items()}
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = end - pd.Timedelta(days=round(scope_days * 0.30))
    families = _families()
    rows: list[dict[str, Any]] = []
    for name, (description, fn) in families.items():
        signals = {s: fn(f) & f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index).eq(REGIME) for s, f in frames.items()}
        for window in WINDOWS:
            raw = {s: _positions(f, signals[s], window, start, end) for s, f in frames.items()}
            for horizon in HORIZONS:
                by_symbol: dict[str, Any] = {}
                all_values, all_times = [], []
                for s, f in frames.items():
                    pos = base._non_overlapping_positions(raw[s], horizon)
                    values, times = base._returns(f, pos, horizon, BASE_COST)
                    stress, _ = base._returns(f, pos, horizon, BASE_COST + STRESS_EXTRA)
                    train = values[times < split] if len(values) else values
                    hold = values[times >= split] if len(values) else values
                    recent = values[times >= end - pd.Timedelta(days=120)] if len(values) else values
                    by_symbol[s] = {
                        "full": _stats(values), "train": _stats(train), "holdout": _stats(hold),
                        "recent_120d": _stats(recent), "stress": _stats(stress),
                        "raw_entries": len(raw[s]), "eligible_entries": len(pos),
                    }
                    all_values.append(values); all_times.append(times)
                values = np.concatenate(all_values) if all_values else np.empty(0)
                times = all_times[0].append(all_times[1:]) if all_times else pd.DatetimeIndex([], tz="UTC")
                if len(times):
                    order = np.argsort(times.to_numpy()); values, times = values[order], times[order]
                train = values[times < split] if len(values) else values
                hold = values[times >= split] if len(values) else values
                recent = values[times >= end - pd.Timedelta(days=120)] if len(values) else values
                rows.append({
                    "mechanism": name, "description": description,
                    "entry_window_bars": window, "horizon_bars": horizon,
                    "full": _stats(values), "train": _stats(train), "holdout": _stats(hold),
                    "recent_120d": _stats(recent), "stress": _stats(values - STRESS_EXTRA if len(values) else values),
                    "by_symbol": by_symbol,
                    "selection_score_train": float(train.sum()) if len(train) else -1e12,
                })
    return {
        "schema_version": "transition_long_independent_mechanism_screen_v3",
        "report": "TRANSITION_LONG_INDEPENDENT_MECHANISM_SCREEN_V3",
        "research_only": True, "strategy_candidate_generation": False, "live_promotion": False,
        "regime": REGIME, "side_scope": "LONG_ONLY", "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat()},
        "mechanism_policy": "standalone predeclared families; one first hit per Transition episode and symbol; no cross-family OR/return stacking; train-only ranking",
        "costs": {"base_bps": BASE_COST, "stress_extra_bps": STRESS_EXTRA},
        "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True,
        "families": {name: desc for name, (desc, _) in families.items()},
        "rows": rows,
        "top_train": sorted(rows, key=lambda x: x["selection_score_train"], reverse=True)[:100],
        "top_full": sorted(rows, key=lambda x: x["full"]["net_bps"], reverse=True)[:100],
        "top_holdout": sorted(rows, key=lambda x: x["holdout"]["net_bps"], reverse=True)[:100],
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope-days", type=int, default=1800)
    p.add_argument("--save", default="analysis/reports/transition_long_independent_mechanism_screen_v3_1800d_20260902.json")
    args = p.parse_args()
    report = run(max(180, int(args.scope_days)))
    path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in report["top_train"][:30]:
        print(row["mechanism"], f"w{row['entry_window_bars']}", f"h{row['horizon_bars']}", "full", row["full"], "hold", row["holdout"], "recent", row["recent_120d"])


if __name__ == "__main__":
    main()
