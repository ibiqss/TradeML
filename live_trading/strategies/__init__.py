# -*- coding: utf-8 -*-
"""Live strategy adapters.

Research strategies are shadow-only by default. The primary safe strategy is
``no_trade``; it never returns an executable signal. This keeps live/paper
runtime alive while research signals are observed through SignalEngine shadow
mode and DecisionLedger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from analysis.strategy_factory.regime_contract import build_regime_table


def normalize_binance_symbol(symbol: str) -> str:
    """Local, dependency-free symbol normalization to avoid core import cycles."""

    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    if "/" in raw:
        base, rest = raw.split("/", 1)
        return f"{base}{rest.split(':', 1)[0]}"
    compact = raw.replace("/", "").replace("-", "").replace("_", "")
    if ":" in compact:
        left, right = compact.split(":", 1)
        return left if right and left.endswith(right) else f"{left}{right}"
    return compact


@dataclass
class StrategyDecision:
    signal: Optional[str] = None
    atr: Optional[float] = None
    confidence: float = 0.0
    reason: str = ""
    metadata: Optional[dict[str, Any]] = None


class NoTradeStrategy:
    name = "no_trade"

    def __init__(self, config):
        self.config = config

    def analyze(self, df: pd.DataFrame) -> StrategyDecision:
        return StrategyDecision(
            signal=None,
            atr=None,
            confidence=0.0,
            reason="no_trade_primary_safety",
            metadata={"execution_allowed": False},
        )


class LeveragedRotationShadowStrategy:
    """Shadow adapter for the frozen 2026 leveraged rotation engines.

    It emits LONG shadow decisions only when the live/enriched frame already
    contains the same context columns used by research. Missing context blocks
    the signal instead of inventing a proxy.
    """

    name = "leveraged_rotation_shadow"

    SOL_REQUIRED = {
        "spot_perp_flow_ready",
        "spot_perp_large_spread_z96",
        "close_location",
        "taker_buy_ratio",
        "atr",
    }
    ETH_REQUIRED = {
        "premium_z96",
        "premium_delta4",
        "close_location",
        "taker_buy_ratio",
        "ema21_reclaim",
        "atr",
    }
    BTC_REQUIRED = {
        "spot_perp_flow_ready",
        "perp_agg_delta_ratio",
        "spot_agg_delta_ratio",
        "premium_z96",
        "close_location",
        "mid20",
        "low20_prev",
        "atr",
    }

    def __init__(self, config):
        self.config = config
        self.last_block_reason = ""

    @staticmethod
    def _symbol_key(config) -> str:
        return normalize_binance_symbol(str(getattr(config, "symbol", "SOL/USDT"))).replace("USDT", "")

    @staticmethod
    def _has_columns(frame: pd.DataFrame, required: set[str]) -> tuple[bool, list[str]]:
        missing = sorted(col for col in required if col not in frame.columns)
        return not missing, missing

    @staticmethod
    def _safe_bool(value: Any) -> bool:
        try:
            if pd.isna(value):
                return False
        except Exception:
            pass
        return bool(value)

    @staticmethod
    def _atr(frame: pd.DataFrame, idx: int) -> Optional[float]:
        value = pd.to_numeric(frame["atr"], errors="coerce").iloc[idx]
        return float(value) if pd.notna(value) and float(value) > 0 else None

    def _sol_condition(self, frame: pd.DataFrame, idx: int) -> bool:
        row = frame.iloc[idx]
        return (
            self._safe_bool(row["spot_perp_flow_ready"])
            and float(row["spot_perp_large_spread_z96"]) >= 1.25
            and float(row["close_location"]) >= 0.50
            and float(row["taker_buy_ratio"]) >= 0.48
        )

    def _eth_ema21_condition(self, frame: pd.DataFrame, idx: int) -> bool:
        row = frame.iloc[idx]
        return (
            float(row["premium_z96"]) <= -0.75
            and self._safe_bool(row["ema21_reclaim"])
            and float(row["close_location"]) >= 0.55
            and float(row["taker_buy_ratio"]) >= 0.48
        )

    def _eth_discount_condition(self, frame: pd.DataFrame, idx: int) -> bool:
        row = frame.iloc[idx]
        return (
            float(row["premium_z96"]) <= -1.0
            and float(row["premium_delta4"]) > 0.0
            and float(row["close_location"]) >= 0.45
            and float(row["taker_buy_ratio"]) >= 0.48
        )

    def _btc_spot_flat_perp_panic_condition(self, frame: pd.DataFrame, idx: int) -> bool:
        row = frame.iloc[idx]
        return (
            self._safe_bool(row["spot_perp_flow_ready"])
            and float(row["perp_agg_delta_ratio"]) <= -0.10
            and float(row["spot_agg_delta_ratio"]) >= -0.02
            and float(row["premium_z96"]) <= 0.0
            and float(row["close_location"]) >= 0.50
        )

    def _decision(
        self,
        frame: pd.DataFrame,
        component: str,
        condition_idx: int,
        exit_bars: int,
        exit_model: str = "fixed",
        catastrophic_stop_pct: float | None = None,
    ) -> StrategyDecision:
        atr = self._atr(frame, len(frame) - 1)
        if atr is None:
            return StrategyDecision(
                signal=None,
                reason="shadow_block_atr_missing",
                metadata={"component": component, "execution_allowed": False},
            )
        metadata = {
            "strategy_family": "leveraged_rotation_2026",
            "component": component,
            "condition_index": int(condition_idx),
            "exit_model": exit_model,
            "exit_bars": int(exit_bars),
            "fee_bps_round_trip": 10.0,
            "slippage_bps_per_side": 5.0,
            "execution_stress_bps": 20.0,
            "shadow_only": True,
            "execution_allowed": False,
            "frozen_execution_contract": "live_risk_v1",
        }
        if exit_model == "mid20_stop_low20_or_fixed":
            target = pd.to_numeric(frame["mid20"], errors="coerce").iloc[-1]
            stop = pd.to_numeric(frame["low20_prev"], errors="coerce").iloc[-1]
            latest_close = float(frame["close"].iloc[-1])
            metadata["target_price"] = float(target) if pd.notna(target) and float(target) > latest_close else None
            metadata["stop_price"] = float(stop) if pd.notna(stop) and float(stop) < latest_close else None
        if catastrophic_stop_pct is not None:
            metadata["catastrophic_stop_pct"] = float(catastrophic_stop_pct)
        return StrategyDecision(
            signal="LONG",
            atr=atr,
            confidence=0.75,
            reason=f"shadow_{component}",
            metadata=metadata,
        )

    def analyze(self, df: pd.DataFrame) -> Optional[StrategyDecision]:
        if df is None or len(df) < 220:
            self.last_block_reason = "insufficient_bars"
            return StrategyDecision(signal=None, reason=self.last_block_reason, metadata={"execution_allowed": False})

        frame = df.copy()
        symbol = self._symbol_key(self.config)
        if symbol == "SOL":
            ok, missing = self._has_columns(frame, self.SOL_REQUIRED)
            if not ok:
                self.last_block_reason = "missing_research_context"
                return StrategyDecision(
                    signal=None,
                    reason=self.last_block_reason,
                    metadata={"missing_columns": missing, "execution_allowed": False},
                )
            idx = len(frame) - 1 - 8
            if idx >= 0 and self._sol_condition(frame, idx):
                return self._decision(
                    frame,
                    "spot_perp::spot_large_spread_extreme_long::d8::x48::fixed",
                    idx,
                    48,
                )
            self.last_block_reason = "shadow_signal_none"
            return StrategyDecision(signal=None, reason=self.last_block_reason, metadata={"execution_allowed": False})

        if symbol == "ETH":
            ok, missing = self._has_columns(frame, self.ETH_REQUIRED)
            if not ok:
                self.last_block_reason = "missing_research_context"
                return StrategyDecision(
                    signal=None,
                    reason=self.last_block_reason,
                    metadata={"missing_columns": missing, "execution_allowed": False},
                )
            idx_ema = len(frame) - 1 - 2
            if idx_ema >= 0 and self._eth_ema21_condition(frame, idx_ema):
                return self._decision(
                    frame,
                    "context::premium_discount_ema21_reclaim_long::d2::x8::fixed",
                    idx_ema,
                    8,
                )
            idx_discount = len(frame) - 1 - 6
            if idx_discount >= 0 and self._eth_discount_condition(frame, idx_discount):
                return self._decision(
                    frame,
                    "context::premium_discount_reclaim_long::d6::x32::fixed",
                    idx_discount,
                    32,
                    catastrophic_stop_pct=float(
                        getattr(self.config, "research_paper_catastrophic_stop_pct", 0.065)
                    ),
                )
            self.last_block_reason = "shadow_signal_none"
            return StrategyDecision(signal=None, reason=self.last_block_reason, metadata={"execution_allowed": False})

        if symbol == "BTC":
            ok, missing = self._has_columns(frame, self.BTC_REQUIRED)
            if not ok:
                self.last_block_reason = "missing_research_context"
                return StrategyDecision(
                    signal=None,
                    reason=self.last_block_reason,
                    metadata={"missing_columns": missing, "execution_allowed": False},
                )
            idx = len(frame) - 1 - 4
            if idx >= 0 and self._btc_spot_flat_perp_panic_condition(frame, idx):
                return self._decision(
                    frame,
                    "spot_perp::spot_flat_perp_panic_long::d4::x48::mid20_stop_low20_or_fixed",
                    idx,
                    48,
                    "mid20_stop_low20_or_fixed",
                )
            self.last_block_reason = "shadow_signal_none"
            return StrategyDecision(signal=None, reason=self.last_block_reason, metadata={"execution_allowed": False})

        self.last_block_reason = "symbol_not_in_rotation"
        return StrategyDecision(
            signal=None,
            reason=self.last_block_reason,
            metadata={"symbol": symbol, "execution_allowed": False},
        )


class RegimeShadowCandidateStrategy:
    """Frozen four-sleeve research adapter for shadow/paper observation.

    The adapter deliberately keeps the primary strategy out of this path: it
    only returns ``shadow_only=True`` decisions and refuses to make up missing
    OI/flow context.  The candidate ids and exact component ids mirror
    ``analysis/reports/shadow_paper_candidate_registry.json``.

    A single process may run the 1H sleeves and a separate 5M process may run
    the high-vol SHORT/LONG sleeves.  Candidates whose declared timeframe does not
    match the process are reported as blocked, never silently resampled.
    """

    name = "regime_shadow_candidates"

    SIDEWAYS_LONG = "sideways_long::strong_close_065::lowvol::d2::h12"
    SIDEWAYS_LONG_SELL_SWEEP = "sideways_long::sell_sweep_close_20::1h::h16"
    SIDEWAYS_LONG_SELL_SWEEP_CONFIRM = "sideways_long::sell_sweep_flow_confirm::1h::h16"
    # The candidate name keeps the research label (H16), while the runtime
    # component suffix is the immutable execution-profile horizon.  The
    # reviewed 10x exit repair uses a 12-bar profile, so the component must
    # carry h12 or the bundle validator will correctly reject it.
    SIDEWAYS_LONG_SELL_SWEEP_DELAY2 = "sideways_long::sell_sweep_delay2::1h::h12"
    SIDEWAYS_LONG_MTF = "sideways_long::absorption_mss_delta05::5m::w2::h12"
    HIGH_VOL_SHORT = "high_vol_short::downside_acceptance::d4::h16"
    HIGH_VOL_SHORT_SWEEP = "high_vol_short::sweep_flow_soft::5m::h576"
    HIGH_VOL_LONG = "high_vol_long::sweep_flip::5m::h96"
    HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM = "high_vol_long::sweep_flip_confirm::5m::h96"
    HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM = "high_vol_long::impulse_pullback_reclaim::5m::h120"
    SIDEWAYS_SHORT = "sideways_short::regime_filtered_upper_reversion::1h::portfolio"
    # The reviewed 10x exit repair uses a 24-bar profile for this H48 research
    # family; the component suffix follows the executable profile, not the
    # historical family label.
    SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM = "sideways_short::upper_failed_auction_flow_confirm::1h::h24"
    SIDEWAYS_SHORT_HIDDEN = "sideways_short::hidden_distribution::1h::h72"

    _TIMEFRAMES = {
        SIDEWAYS_LONG: "1h",
        SIDEWAYS_LONG_SELL_SWEEP: "1h",
        SIDEWAYS_LONG_SELL_SWEEP_CONFIRM: "1h",
        SIDEWAYS_LONG_SELL_SWEEP_DELAY2: "1h",
        SIDEWAYS_LONG_MTF: "5m",
        HIGH_VOL_SHORT: "1h",
        HIGH_VOL_SHORT_SWEEP: "5m",
        HIGH_VOL_LONG: "5m",
        HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM: "5m",
        HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM: "5m",
        SIDEWAYS_SHORT: "1h",
        SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM: "1h",
        SIDEWAYS_SHORT_HIDDEN: "1h",
    }

    def __init__(self, config):
        self.config = config
        self.last_block_reason = ""

    @staticmethod
    def _symbol_key(config) -> str:
        return normalize_binance_symbol(str(getattr(config, "symbol", "SOL/USDT"))).replace("USDT", "")

    @staticmethod
    def _num(row: pd.Series, name: str) -> float | None:
        try:
            value = pd.to_numeric(row.get(name), errors="coerce")
            return float(value) if pd.notna(value) and pd.api.types.is_number(value) else None
        except Exception:
            return None

    @staticmethod
    def _bool(row: pd.Series, name: str) -> bool:
        value = row.get(name)
        try:
            return bool(value) if pd.notna(value) else False
        except Exception:
            return False

    @staticmethod
    def _has(frame: pd.DataFrame, required: set[str]) -> tuple[bool, list[str]]:
        missing = sorted(column for column in required if column not in frame.columns)
        return not missing, missing

    def _blocked(self, reason: str, component: str | None = None, **extra) -> StrategyDecision:
        self.last_block_reason = reason
        metadata = {"execution_allowed": False, "shadow_only": True}
        if component:
            metadata["component"] = component
        metadata.update(extra)
        return StrategyDecision(signal=None, reason=f"shadow_block_{reason}", metadata=metadata)

    def _decision(
        self,
        frame: pd.DataFrame,
        *,
        signal: str,
        component: str,
        candidate_id: str,
        condition_index: int,
        exit_bars: int,
        timeframe: str,
        stop_atr_mult: float | None = None,
        target_rr: float | None = None,
        variant: str | None = None,
    ) -> StrategyDecision:
        selected_candidate = str(getattr(self.config, "live_candidate_id", "") or "").strip()
        if (
            str(getattr(self.config, "strategy_mode", "")).lower() == "regime_live_candidates"
            and selected_candidate
            and selected_candidate != "ALL_REGIME_CANDIDATES_2026_08_11"
            and selected_candidate != candidate_id
        ):
            return self._blocked(
                "live_candidate_not_selected",
                component,
                candidate_id=candidate_id,
                selected_candidate=selected_candidate,
            )
        row = frame.iloc[-1]
        atr = self._num(row, "atr")
        close = self._num(row, "close")
        if atr is None or atr <= 0 or close is None or close <= 0:
            return self._blocked("atr_or_close_missing", component)
        metadata: dict[str, Any] = {
            "strategy_family": "regime_shadow_candidate_registry_v1",
            "candidate_id": candidate_id,
            "component": component,
            "condition_index": int(condition_index),
            "timeframe": timeframe,
            "exit_model": "fixed",
            "exit_bars": int(exit_bars),
            "fee_bps_round_trip": 10.0,
            "slippage_bps_per_side": 5.0,
            "execution_stress_bps": 20.0,
            "shadow_only": True,
            "execution_allowed": False,
            # The registry explicitly forbids capital/leverage allocation.
            # ResearchPaperBroker uses this flag to record 1x fixed-notional
            # returns while keeping the existing risk-engine compatibility.
            "shadow_zero_leverage": True,
            "frozen_registry": "analysis/reports/shadow_paper_candidate_registry.json",
            # The bundle exit policy may derive protective levels from the
            # closed signal candle. Persist the inputs so replay and runtime
            # calculate the same levels without looking ahead.
            "signal_atr": float(atr),
            "signal_close": float(close),
        }
        # Structural exits use only the analyzed closed candle.  Persist the
        # causal reference levels in the decision so a restarted paper/live
        # runtime can recreate the exact stop without inspecting a mutable
        # dataframe or a future candle.
        for level in ("low", "prev_low", "low20_prev", "low48_prev", "low50_prev", "low96_prev"):
            value = self._num(row, level)
            if value is not None and value > 0:
                metadata[f"signal_{level}"] = float(value)
        # The paper broker uses this explicit marker to distinguish a valid
        # context-backed decision from a signal that merely happened to pass
        # the OHLCV predicates.  Older adapters only set it on a few 1H
        # branches, which made bundle-backed OI/flow signals get discarded
        # after the strategy had already produced them.  Derive it once at
        # the common decision boundary; never mark missing external context
        # as fresh.
        current = frame.iloc[-1]
        context_columns: list[str] = ["ohlcv"]
        context_fresh = bool(
            self._num(current, "atr") is not None
            and self._num(current, "close") is not None
        )
        component_text = str(component)
        if component_text.startswith("high_vol_"):
            context_columns.append("oi")
            context_fresh = context_fresh and self._bool(current, "open_interest_ready")
            if "short" in component_text or "long" in component_text:
                flow_name = "flow_delta" if "flow_delta" in frame.columns else "flow12"
                context_columns.append(flow_name)
                context_fresh = context_fresh and self._num(current, flow_name) is not None
        elif "upper_failed_auction_flow_confirm" in component_text:
            context_columns.append("flow_delta")
            context_fresh = context_fresh and self._num(current, "flow_delta") is not None
        elif "sell_sweep" in component_text:
            context_columns.append("aggtrade_flow")
            context_fresh = context_fresh and self._num(current, "agg_large_sell_quote_10k") is not None
        metadata["context_fresh"] = bool(context_fresh)
        metadata["context_columns"] = context_columns
        if variant:
            metadata["variant"] = variant
        if stop_atr_mult is not None:
            stop_price = float(
                close - float(stop_atr_mult) * atr if signal == "LONG" else close + float(stop_atr_mult) * atr
            )
            metadata["stop_price"] = stop_price
            metadata["exit_model"] = "atr_stop_or_fixed"
            if target_rr is not None:
                distance = abs(close - stop_price)
                metadata["target_rr"] = float(target_rr)
                metadata["target_price"] = float(
                    close + float(target_rr) * distance if signal == "LONG" else close - float(target_rr) * distance
                )
                metadata["exit_model"] = "atr_stop_target_or_fixed"
        return StrategyDecision(
            signal=signal,
            atr=atr,
            confidence=0.70,
            reason=f"shadow_{candidate_id}",
            metadata=metadata,
        )

    def _sideways_long(self, frame: pd.DataFrame) -> StrategyDecision:
        component = self.SIDEWAYS_LONG
        required = {
            "sideways_lowvol", "session", "agg_large_sell_quote_10k", "sell_p90_10k_240",
            "large_delta_ratio_10k", "low20_prev", "low50_prev", "prev_low", "close_location",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        # Final gauntlet contract: setup/flow on t-2; low-vol regime is still
        # valid on the actual entry candle t.  This is a closed-bar shift.
        idx = len(frame) - 1 - 2
        if idx < 0:
            return self._blocked("insufficient_delay_bars", component)
        setup = frame.iloc[idx]
        current = frame.iloc[-1]
        sell_pressure = (
            str(setup.get("session", "")) != "Asia"
            and self._num(setup, "agg_large_sell_quote_10k") is not None
            and self._num(setup, "sell_p90_10k_240") is not None
            and self._num(setup, "agg_large_sell_quote_10k") > self._num(setup, "sell_p90_10k_240")
            and (self._num(setup, "large_delta_ratio_10k") or 0.0) < -0.03
        )
        reclaim = any(
            self._num(setup, level) is not None
            and self._num(setup, "low") is not None
            and self._num(setup, "close") is not None
            and self._num(setup, "low") < self._num(setup, level)
            and self._num(setup, "close") > self._num(setup, level)
            for level in ("low20_prev", "low50_prev", "prev_low")
        )
        strong_close = (self._num(setup, "close_location") or 0.0) >= 0.65
        if sell_pressure and reclaim and strong_close and self._bool(current, "sideways_lowvol"):
            return self._decision(
                frame,
                signal="LONG",
                component=component,
                candidate_id="STRONG_CLOSE_065_SIDEWAYS_LOWVOL_D2_H12",
                condition_index=idx,
                exit_bars=12,
                timeframe="1h",
            )
        return self._blocked("signal_none", component)

    def _sideways_long_sell_sweep(self, frame: pd.DataFrame) -> StrategyDecision:
        """Contract-native lower failed-auction LONG used by the research bundle."""

        component = self.SIDEWAYS_LONG_SELL_SWEEP
        required = {
            "sideways_lowvol", "low20_prev", "low", "close", "close_location",
            "agg_large_sell_quote_10k", "sell_p90_10k_240", "atr",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        row = frame.iloc[-1]
        if (
            self._bool(row, "sideways_lowvol")
            and (self._num(row, "low") is not None)
            and (self._num(row, "low20_prev") is not None)
            and self._num(row, "low") < self._num(row, "low20_prev")
            and self._num(row, "close") > self._num(row, "low20_prev")
            and (self._num(row, "close_location") or 0.0) >= 0.55
            and self._num(row, "agg_large_sell_quote_10k") is not None
            and self._num(row, "sell_p90_10k_240") is not None
            and self._num(row, "agg_large_sell_quote_10k") > self._num(row, "sell_p90_10k_240")
        ):
            decision = self._decision(
                frame,
                signal="LONG",
                component=component,
                candidate_id="SIDEWAYS_LONG_SELL_SWEEP_CLOSE_20_H16",
                condition_index=len(frame) - 1,
                exit_bars=16,
                timeframe="1h",
                variant="lower_failed_auction_large_sell_reclaim",
            )
            if decision.metadata is not None:
                decision.metadata["context_fresh"] = True
                decision.metadata["context_columns"] = ["agg_large_sell_quote_10k", "sell_p90_10k_240"]
            return decision
        return self._blocked("signal_none", component)

    def _sideways_long_sell_sweep_confirm(self, frame: pd.DataFrame) -> StrategyDecision:
        """Lower-band exhaustion setup followed by a closed-bar confirmation.

        The sweep candle is deliberately setup-only.  Entry is exposed on the
        next closed candle after it holds above the prior lower-band level and
        closes stronger than the sweep.  This removes the old same-candle
        timing ambiguity while keeping all inputs causal.
        """

        component = self.SIDEWAYS_LONG_SELL_SWEEP_CONFIRM
        required = {
            "sideways_lowvol", "low20_prev", "low", "close", "close_location",
            "agg_large_sell_quote_10k", "sell_p90_10k_240", "atr",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        if len(frame) < 2:
            return self._blocked("insufficient_confirmation_bars", component)
        setup = frame.iloc[-2]
        current = frame.iloc[-1]
        setup_low = self._num(setup, "low")
        setup_band = self._num(setup, "low20_prev")
        setup_close = self._num(setup, "close")
        current_close = self._num(current, "close")
        current_low = self._num(current, "low")
        sell_volume = self._num(setup, "agg_large_sell_quote_10k")
        sell_p90 = self._num(setup, "sell_p90_10k_240")
        sweep = (
            self._bool(setup, "sideways_lowvol")
            and setup_low is not None and setup_band is not None and setup_close is not None
            and setup_low < setup_band and setup_close > setup_band
            and (self._num(setup, "close_location") or 0.0) >= 0.55
            and sell_volume is not None and sell_p90 is not None and sell_volume > sell_p90
        )
        confirm_band = self._num(current, "low20_prev")
        confirmed = (
            sweep
            and current_close is not None and setup_close is not None and current_close > setup_close
            and (self._num(current, "close_location") or 0.0) >= 0.55
            and current_low is not None and confirm_band is not None and current_low >= confirm_band
            and self._bool(current, "sideways_lowvol")
        )
        if not confirmed:
            return self._blocked("signal_none", component)
        decision = self._decision(
            frame,
            signal="LONG",
            component=component,
            candidate_id="SIDEWAYS_LONG_SELL_SWEEP_FLOW_CONFIRM_H16",
            condition_index=len(frame) - 1,
            exit_bars=16,
            timeframe="1h",
            variant="lower_failed_auction_next_reclaim_confirm",
        )
        if decision.metadata is not None:
            decision.metadata["context_fresh"] = True
            decision.metadata["context_columns"] = ["agg_large_sell_quote_10k", "sell_p90_10k_240"]
            decision.metadata["setup_candle_time"] = str(frame.index[-2])
        return decision

    def _sideways_long_sell_sweep_delay2(self, frame: pd.DataFrame) -> StrategyDecision:
        """Delayed execution version of the lower failed-auction setup."""

        component = self.SIDEWAYS_LONG_SELL_SWEEP_DELAY2
        required = {
            "sideways_lowvol", "low20_prev", "low", "close", "close_location",
            "agg_large_sell_quote_10k", "sell_p90_10k_240", "atr",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        if len(frame) < 3:
            return self._blocked("insufficient_delay_bars", component)
        setup = frame.iloc[-3]
        current = frame.iloc[-1]
        setup_low = self._num(setup, "low")
        setup_band = self._num(setup, "low20_prev")
        setup_close = self._num(setup, "close")
        setup_sell = self._num(setup, "agg_large_sell_quote_10k")
        setup_p90 = self._num(setup, "sell_p90_10k_240")
        if not (
            self._bool(setup, "sideways_lowvol")
            and setup_low is not None and setup_band is not None and setup_close is not None
            and setup_low < setup_band and setup_close > setup_band
            and (self._num(setup, "close_location") or 0.0) >= 0.55
            and setup_sell is not None and setup_p90 is not None and setup_sell > setup_p90
        ):
            return self._blocked("signal_none", component)
        decision = self._decision(
            frame,
            signal="LONG",
            component=component,
            candidate_id="SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16",
            condition_index=len(frame) - 1,
            # Component id remains H16 for registry compatibility.  The
            # immutable bundle profile (H12 repaired exit) overrides this
            # nominal metadata when the broker is bundle-backed.
            exit_bars=16,
            timeframe="1h",
            stop_atr_mult=2.0,
            target_rr=1.0,
            variant="lower_failed_auction_delayed_entry_2bars",
        )
        if decision.metadata is not None:
            decision.metadata["context_fresh"] = True
            decision.metadata["context_columns"] = ["agg_large_sell_quote_10k", "sell_p90_10k_240"]
            decision.metadata["setup_candle_time"] = str(frame.index[-3])
            decision.metadata["entry_delay_bars"] = 2
        return decision

    @staticmethod
    def _hourly_from_5m(frame: pd.DataFrame) -> pd.DataFrame:
        """Build the causal 1H setup frame from completed 5M runtime bars.

        The shadow process runs on 5M so the 1H absorption setup and the 5M
        MSS trigger can share one closed-candle stream.  The current partial
        hour is explicitly removed; all rolling features use only completed
        hourly rows.  Runtime flow columns are aggregated when available and
        remain missing otherwise, which makes the caller block safely.
        """

        if frame is None or frame.empty:
            return pd.DataFrame()
        out = frame.copy()
        out.index = pd.to_datetime(out.index)
        if getattr(out.index, "tz", None) is not None:
            out.index = out.index.tz_convert("UTC").tz_localize(None)
        out = out.sort_index()
        if not isinstance(out.index, pd.DatetimeIndex):
            return pd.DataFrame()
        # ``add_research_context`` keeps the runtime flow namespace explicit
        # (``perp_*``).  Normalize those names locally so the hourly source
        # contract is identical whether the frame came from the live stream
        # or from a pre-aggregated research file.
        flow_aliases = {
            "agg_trade_quote_volume": "perp_agg_trade_quote_volume",
            "agg_large_buy_quote_10k": "perp_agg_large_buy_quote_10k",
            "agg_large_sell_quote_10k": "perp_agg_large_sell_quote_10k",
            "agg_large_buy_quote_50k": "perp_agg_large_buy_quote_50k",
            "agg_large_sell_quote_50k": "perp_agg_large_sell_quote_50k",
            "agg_delta_quote_volume": "perp_agg_delta_quote_volume",
            "agg_large_delta_quote_10k": "agg_large_delta_quote_10k",
            "agg_large_delta_quote_50k": "agg_large_delta_quote_50k",
        }
        for target, source in flow_aliases.items():
            if target not in out.columns and source in out.columns:
                out[target] = out[source]
        if "agg_large_delta_quote_10k" not in out.columns and {
            "agg_large_buy_quote_10k", "agg_large_sell_quote_10k"
        }.issubset(out.columns):
            out["agg_large_delta_quote_10k"] = out["agg_large_buy_quote_10k"] - out["agg_large_sell_quote_10k"]
        if "agg_large_delta_quote_50k" not in out.columns and {
            "agg_large_buy_quote_50k", "agg_large_sell_quote_50k"
        }.issubset(out.columns):
            out["agg_large_delta_quote_50k"] = out["agg_large_buy_quote_50k"] - out["agg_large_sell_quote_50k"]
        for column in ("open", "high", "low", "close", "volume", "quote_volume"):
            if column in out.columns:
                out[column] = pd.to_numeric(out[column], errors="coerce")

        hourly = out.resample("1h", label="left", closed="left").agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                **({"quote_volume": "sum"} if "quote_volume" in out.columns else {}),
            }
        )
        # A 5M candle indexed at 14:55 closes at 15:00.  Only then is the
        # 14:00-15:00 hourly setup observable.
        last_5m = pd.Timestamp(out.index[-1])
        complete = hourly.index + pd.Timedelta(hours=1) <= last_5m + pd.Timedelta(minutes=5)
        hourly = hourly.loc[complete].dropna(subset=["open", "high", "low", "close"])
        if hourly.empty:
            return hourly

        flow_sum = (
            "agg_trade_quote_volume",
            "agg_large_buy_quote_10k",
            "agg_large_sell_quote_10k",
            "agg_large_delta_quote_10k",
            "agg_large_buy_quote_50k",
            "agg_large_sell_quote_50k",
            "agg_large_delta_quote_50k",
        )
        for column in flow_sum:
            if column in out.columns:
                hourly[column] = pd.to_numeric(out[column], errors="coerce").resample("1h").sum(min_count=1).reindex(hourly.index)

        if "delta_ratio" in out.columns:
            delta = pd.to_numeric(out["delta_ratio"], errors="coerce")
            volume = pd.to_numeric(out.get("volume"), errors="coerce")
            numerator = (delta * volume).resample("1h").sum(min_count=1).reindex(hourly.index)
            denominator = volume.resample("1h").sum(min_count=1).reindex(hourly.index)
            hourly["delta_ratio"] = (numerator / denominator.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)

        regime_table = build_regime_table(hourly, stable=True)
        for column in (
            "efficiency_96",
            "atr_14",
            "atr_pct_14",
            "atr_rank_240",
            "shock_ratio",
            "range_width96",
            "features_ready",
            "raw_regime_id",
            "regime_id",
            "regime_contract_version",
        ):
            hourly[column] = regime_table[column]
        hourly["atr14"] = hourly["atr_14"]
        hourly["low20_prev"] = hourly["low"].rolling(20, min_periods=20).min().shift(1)
        hourly["low50_prev"] = hourly["low"].rolling(50, min_periods=50).min().shift(1)
        hourly["high20_prev"] = hourly["high"].rolling(20, min_periods=20).max().shift(1)
        hourly["close_location"] = (
            (hourly["close"] - hourly["low"]) / (hourly["high"] - hourly["low"]).replace(0.0, np.nan)
        ).clip(0.0, 1.0)
        hourly["efficiency96"] = hourly["efficiency_96"]
        hourly["hour"] = hourly.index.hour
        hourly["session"] = np.select([hourly["hour"] < 8, hourly["hour"] < 16], ["Asia", "Europe"], default="US")
        hourly["_research_date"] = hourly.index.date
        previous_day = hourly.groupby("_research_date").agg(prev_low=("low", "min"), prev_high=("high", "max")).shift(1)
        hourly = hourly.join(previous_day, on="_research_date").drop(columns=["_research_date"])
        if "agg_trade_quote_volume" in hourly.columns:
            notional = hourly["agg_trade_quote_volume"].replace(0.0, np.nan)
            if "agg_large_delta_quote_10k" in hourly.columns:
                hourly["large_delta_ratio_10k"] = (
                    hourly["agg_large_delta_quote_10k"] / notional
                ).clip(-1.0, 1.0)
            if "agg_large_delta_quote_50k" in hourly.columns:
                hourly["large_delta_ratio_50k"] = (
                    hourly["agg_large_delta_quote_50k"] / notional
                ).clip(-1.0, 1.0)
            if "agg_large_sell_quote_10k" in hourly.columns:
                hourly["sell_p90_10k_240"] = hourly["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
        # Compatibility alias retained for existing adapters.  It now means
        # the canonical stable SIDEWAYS_LOWVOL state used by research.
        hourly["sideways_loose"] = hourly["regime_id"].eq("SIDEWAYS_LOWVOL")
        return hourly

    def _sideways_long_5m(self, frame: pd.DataFrame) -> StrategyDecision:
        """Shadow-only MTF execution for the repaired horizontal LONG sleeve."""

        component = self.SIDEWAYS_LONG_MTF
        allowed = getattr(self.config, "research_paper_components", None) or []
        if component not in {str(value) for value in allowed}:
            return self._blocked("component_not_enabled", component)
        required = {"open", "high", "low", "close", "volume", "delta_ratio"}
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_5m_trigger_context", component, missing_columns=missing)
        hourly = self._hourly_from_5m(frame)
        required_hourly = {
            "sideways_loose", "session", "agg_large_sell_quote_10k", "sell_p90_10k_240",
            "large_delta_ratio_10k", "low20_prev", "low50_prev", "prev_low", "close_location",
        }
        ok, missing = self._has(hourly, required_hourly)
        if not ok or len(hourly) < 120:
            return self._blocked(
                "hourly_setup_context_not_ready",
                component,
                missing_columns=missing,
                hourly_bars=int(len(hourly)),
            )

        source = (
            (hourly["session"] != "Asia")
            & (hourly["agg_large_sell_quote_10k"] > hourly["sell_p90_10k_240"])
            & (hourly["large_delta_ratio_10k"] < -0.03)
            & (
                ((hourly["low"] < hourly["low20_prev"]) & (hourly["close"] > hourly["low20_prev"]))
                | ((hourly["low"] < hourly["low50_prev"]) & (hourly["close"] > hourly["low50_prev"]))
                | ((hourly["low"] < hourly["prev_low"]) & (hourly["close"] > hourly["prev_low"]))
            )
            & (hourly["close_location"] >= 0.55)
            & hourly["sideways_loose"]
        ).fillna(False)

        close = pd.to_numeric(frame["close"], errors="coerce")
        high = pd.to_numeric(frame["high"], errors="coerce")
        delta = pd.to_numeric(frame["delta_ratio"], errors="coerce")
        mss = close > high.rolling(3, min_periods=3).max().shift(1)
        trigger = (mss & (delta >= 0.05)).fillna(False)
        current_time = pd.Timestamp(frame.index[-1])
        candidates: list[pd.Timestamp] = []
        for signal_time in hourly.index[source]:
            left = pd.Timestamp(signal_time) + pd.Timedelta(hours=1)
            right = left + pd.Timedelta(hours=2)
            view = trigger.loc[(trigger.index >= left) & (trigger.index < right)]
            hits = view.index[view]
            if len(hits):
                candidates.append(pd.Timestamp(hits[0]))
        # Match the research one-position-per-symbol rule and make the result
        # restart-safe by recomputing all historical candidates from the frame.
        chosen: list[pd.Timestamp] = []
        last_exit: pd.Timestamp | None = None
        horizon = pd.Timedelta(hours=12)
        for trigger_time in sorted(set(candidates)):
            entry_time = trigger_time + pd.Timedelta(minutes=5)
            if last_exit is not None and entry_time <= last_exit:
                continue
            chosen.append(trigger_time)
            last_exit = entry_time + horizon
        if current_time not in set(chosen):
            return self._blocked("signal_none", component)
        condition_index = int(frame.index.get_loc(current_time))
        return self._decision(
            frame,
            signal="LONG",
            component=component,
            candidate_id="SIDEWAYS_ABSORPTION_MSS_DELTA05_W2_H12",
            condition_index=condition_index,
            exit_bars=144,
            timeframe="5m",
            variant="1h_sideways_loose_absorption_to_5m_mss_delta05",
        )

    def _high_vol_short(self, frame: pd.DataFrame) -> StrategyDecision:
        component = self.HIGH_VOL_SHORT
        required = {
            "atr_rank_240", "ema55", "ema200", "close", "low20_prev", "close_location",
            "agg_large_sell_quote_10k", "large_delta_ratio_10k", "sell_p90_10k_240",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        idx = len(frame) - 1 - 4
        if idx < 0:
            return self._blocked("insufficient_delay_bars", component)
        row = frame.iloc[idx]
        rank = self._num(row, "atr_rank_240")
        low = self._num(row, "low20_prev")
        close = self._num(row, "close")
        sell_notional = self._num(row, "agg_large_sell_quote_10k")
        sell_p90 = self._num(row, "sell_p90_10k_240")
        sell_notional_50k = self._num(row, "agg_large_sell_quote_50k")
        sell_p95_50k = self._num(row, "sell_p95_50k_240")
        negative_delta = (self._num(row, "large_delta_ratio_10k") or 0.0) < -0.03
        negative_delta_50k = (self._num(row, "large_delta_ratio_50k") or 0.0) < -0.01
        accepted_setup = (
            rank is not None and 0.70 <= rank < 0.95
            and (self._num(row, "ema55") or 0.0) < (self._num(row, "ema200") or 0.0)
            and close is not None and close < (self._num(row, "ema55") or close)
            and low is not None and close > low
            and close > 0 and ((close - low) / close) <= 0.01
            and (self._num(row, "close_location") or 0.0) <= 0.55
        )
        aggressive_sell = (
            sell_notional is not None and sell_p90 is not None and sell_notional > sell_p90
        ) or (
            sell_notional_50k is not None and sell_p95_50k is not None and sell_notional_50k > sell_p95_50k
        ) or negative_delta or negative_delta_50k
        if accepted_setup and aggressive_sell:
            decision = self._decision(
                frame,
                signal="SHORT",
                component=component,
                candidate_id="HV_SHORT_DOWNSIDE_ACCEPTANCE_DELAY4_H16",
                condition_index=idx,
                exit_bars=16,
                timeframe="1h",
                stop_atr_mult=2.0,
            )
            return decision
        return self._blocked("signal_none", component)

    def _high_vol_short_sweep(self, frame: pd.DataFrame) -> StrategyDecision:
        """5M high-vol rejection alternative from the frozen rejection scan.

        This is a distinct mechanism from the 1H downside-acceptance sleeve:
        an up-shock and OI build-up sweep the prior 48-bar high, then the
        closed candle rejects back below that boundary on negative flow.  The
        next 5M open is the only executable timestamp.
        """
        component = self.HIGH_VOL_SHORT_SWEEP
        required = {
            "atr_rel288", "ret48", "high48_prev", "close", "high",
            "close_location", "oi48", "flow12", "open_interest_ready",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        row = frame.iloc[-1]
        if not self._bool(row, "open_interest_ready"):
            return self._blocked("open_interest_stale_or_missing", component)
        atr_rel = self._num(row, "atr_rel288")
        ret48 = self._num(row, "ret48")
        high48 = self._num(row, "high48_prev")
        close = self._num(row, "close")
        high = self._num(row, "high")
        location = self._num(row, "close_location")
        oi48 = self._num(row, "oi48")
        flow12 = self._num(row, "flow12")
        if (
            atr_rel is not None and atr_rel >= 1.20
            and ret48 is not None and ret48 >= 0.010
            and high48 is not None and high is not None and high >= high48
            and close is not None and close < high48
            and location is not None and location <= 0.40
            and oi48 is not None and oi48 >= 0.002
            and flow12 is not None and flow12 <= 0.0
        ):
            decision = self._decision(
                frame,
                signal="SHORT",
                component=component,
                candidate_id="HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576",
                condition_index=len(frame) - 1,
                exit_bars=576,
                timeframe="5m",
                stop_atr_mult=6.0,
            )
            if decision.metadata is not None:
                decision.metadata.update(
                    {
                        "exit_model": "atr_break_even_trailing_time",
                        "break_even_rr": 2.0,
                        "trailing_activation_rr": 3.0,
                        "trailing_atr_mult": 4.0,
                        "time_stop_bars": 576,
                    }
                )
            return decision
        return self._blocked("signal_none", component)

    def _high_vol_long(self, frame: pd.DataFrame) -> StrategyDecision:
        component = self.HIGH_VOL_LONG
        required = {
            "atr_rel288", "ret48", "low48_prev", "close_location", "flow12", "flow_flip_up",
            "oi48", "open_interest_ready", "close", "low", "high",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        row = frame.iloc[-1]
        if not self._bool(row, "open_interest_ready"):
            return self._blocked("open_interest_stale_or_missing", component)
        atr_rel = self._num(row, "atr_rel288")
        ret48 = self._num(row, "ret48")
        oi48 = self._num(row, "oi48")
        low48 = self._num(row, "low48_prev")
        low = self._num(row, "low")
        close = self._num(row, "close")
        flow12 = self._num(row, "flow12")
        if (
            atr_rel is not None and atr_rel >= 1.20
            and ret48 is not None and ret48 <= -0.015
            and oi48 is not None and oi48 <= -0.005
            and low48 is not None and low is not None and low <= low48
            and close is not None and close > low48
            and (self._num(row, "close_location") or 0.0) >= 0.60
            and flow12 is not None and flow12 >= 0.02
            and self._bool(row, "flow_flip_up")
        ):
            return self._decision(
                frame,
                signal="LONG",
                component=component,
                candidate_id="5M_LONG_SWEEP_FLIP_H96",
                condition_index=len(frame) - 1,
                exit_bars=96,
                timeframe="5m",
            )
        return self._blocked("signal_none", component)

    def _high_vol_long_sweep_flip_confirm(self, frame: pd.DataFrame) -> StrategyDecision:
        """Causal high-vol LONG sweep with next-candle flow persistence.

        Candle N is the capitulation/sweep setup.  Candle N+1 must be closed
        with non-negative aggressive flow before the strategy emits a signal;
        the shared execution contract then enters at the N+2 open.  Keeping
        the confirmation on a separate closed candle removes the old
        same-candle timing ambiguity without weakening the OI/flush filter.
        """
        component = self.HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM
        required = {
            "atr_rel288", "ret48", "low48_prev", "close_location", "flow12",
            "flow_flip_up", "oi48", "open_interest_ready", "close", "low", "high",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        if len(frame) < 2:
            return self._blocked("insufficient_confirmation_bars", component)
        setup = frame.iloc[-2]
        current = frame.iloc[-1]
        if not self._bool(setup, "open_interest_ready") or not self._bool(current, "open_interest_ready"):
            return self._blocked("open_interest_stale_or_missing", component)
        setup_atr_rel = self._num(setup, "atr_rel288")
        setup_ret48 = self._num(setup, "ret48")
        setup_oi48 = self._num(setup, "oi48")
        setup_low48 = self._num(setup, "low48_prev")
        setup_low = self._num(setup, "low")
        setup_close = self._num(setup, "close")
        setup_location = self._num(setup, "close_location")
        setup_flow = self._num(setup, "flow12")
        confirm_flow = self._num(current, "flow12")
        setup_valid = (
            setup_atr_rel is not None and setup_atr_rel >= 1.20
            and setup_ret48 is not None and setup_ret48 <= -0.015
            and setup_oi48 is not None and setup_oi48 <= -0.005
            and setup_low48 is not None and setup_low is not None and setup_low <= setup_low48
            and setup_close is not None and setup_close > setup_low48
            and setup_location is not None and setup_location >= 0.60
            and setup_flow is not None and setup_flow >= 0.02
            and self._bool(setup, "flow_flip_up")
        )
        if setup_valid and confirm_flow is not None and confirm_flow >= 0.0:
            return self._decision(
                frame,
                signal="LONG",
                component=component,
                candidate_id="HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96",
                condition_index=len(frame) - 1,
                exit_bars=96,
                timeframe="5m",
                variant="liquidation_sweep_next_bar_flow_persistence",
            )
        return self._blocked("signal_none", component)

    def _high_vol_long_impulse_pullback_reclaim(self, frame: pd.DataFrame) -> StrategyDecision:
        """Causal H120 impulse → pullback → reclaim adapter.

        Research emits the signal on the closed reclaim candle and the common
        execution contract enters at the following 5M open.  The runtime only
        evaluates a reclaim on the latest closed candle; it never searches a
        future bar or turns the old H96 sweep rule into a fallback.
        """

        component = self.HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM
        required = {
            "atr", "atr_rel288", "ret48", "high48_prev", "close_location",
            "flow12", "close", "low", "high", "open_interest_ready",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        if len(frame) < 52:
            return self._blocked("insufficient_impulse_lookback", component)
        current = frame.iloc[-1]
        if not self._bool(current, "open_interest_ready"):
            return self._blocked("open_interest_stale_or_missing", component)

        def finite(row: pd.Series, name: str) -> float | None:
            value = self._num(row, name)
            return value if value is not None and np.isfinite(value) else None

        trigger = len(frame) - 1
        close = finite(current, "close")
        low = finite(current, "low")
        flow = finite(current, "flow12")
        location = finite(current, "close_location")
        if close is None or low is None or flow is None or location is None:
            return self._blocked("signal_features_invalid", component)
        previous_highs = pd.to_numeric(frame["high"], errors="coerce").iloc[max(0, trigger - 3):trigger]
        reclaim_high = float(previous_highs.max()) if len(previous_highs) else float("nan")
        if not np.isfinite(reclaim_high) or close <= reclaim_high or flow < 0.02:
            return self._blocked("signal_none", component)

        # Search only the preceding 1..12 closed candles for the causal
        # impulse.  ``peak`` and ``level`` are frozen from that impulse candle,
        # matching the research event detector exactly.
        for impulse_index in range(max(0, trigger - 12), trigger):
            impulse = frame.iloc[impulse_index]
            atr_rel = finite(impulse, "atr_rel288")
            ret48 = finite(impulse, "ret48")
            level = finite(impulse, "high48_prev")
            impulse_close = finite(impulse, "close")
            impulse_location = finite(impulse, "close_location")
            impulse_flow = finite(impulse, "flow12")
            if any(value is None for value in (atr_rel, ret48, level, impulse_close, impulse_location, impulse_flow)):
                continue
            if not (
                atr_rel >= 1.20
                and ret48 >= 0.015
                and impulse_close > level
                and impulse_location >= 0.60
                and impulse_flow >= 0.0
            ):
                continue
            peak = impulse_close
            if not (low <= peak * 0.9975 and close >= level * 0.998 and close < peak):
                continue
            decision = self._decision(
                frame,
                signal="LONG",
                component=component,
                candidate_id="HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
                condition_index=trigger,
                exit_bars=120,
                timeframe="5m",
                stop_atr_mult=3.5,
                variant="impulse_pullback_reclaim_h120",
            )
            if decision.signal:
                decision.metadata.update(
                    {
                        "exit_model": "atr_break_even_trailing_time",
                        "break_even_rr": 1.5,
                        "trailing_activation_rr": 2.0,
                        "trailing_atr_mult": 1.5,
                        "time_stop_bars": 120,
                        "impulse_index": int(impulse_index),
                        "pullback_reclaim_index": int(trigger),
                    }
                )
            return decision
        return self._blocked("signal_none", component)

    def _sideways_short(self, frame: pd.DataFrame) -> StrategyDecision:
        component = self.SIDEWAYS_SHORT
        required = {"position20", "range_expansion", "close_location", "session", "mid20", "atr"}
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        symbol = self._symbol_key(self.config)
        # The frozen portfolio intentionally has only these three variant
        # rules.  BTC is not enabled in the selected candidate.
        variant = None
        delay = None
        if symbol == "SOL":
            variant, delay = "SOL_quiet_upper_reversion_short_delay1", 1
        elif symbol == "ETH":
            # ETH has two disjoint variants; preserve their original delays.
            variant, delay = "ETH_quiet_upper_reversion_short_delay4", 4
        else:
            return self._blocked("symbol_not_in_frozen_portfolio", component, symbol=symbol)
        idx = len(frame) - 1 - int(delay)
        if idx < 0:
            return self._blocked("insufficient_delay_bars", component)
        row = frame.iloc[idx]
        position20 = self._num(row, "position20")
        expansion = self._num(row, "range_expansion")
        close_location = self._num(row, "close_location")
        # SOL quiet upper reversion + close-location <= .66.
        quiet = (
            position20 is not None and position20 >= 0.70
            and expansion is not None and expansion <= 0.75
            and close_location is not None and close_location <= 0.55
        )
        sol_signal = symbol == "SOL" and quiet and close_location is not None and close_location <= 0.66
        eth_quiet = symbol == "ETH" and quiet and str(row.get("session", "")) != "Europe"
        # ETH's second selected variant is a weak-close upper-range rejection
        # at delay 7; evaluate it independently on the same closed frame.
        weak_idx = len(frame) - 1 - 7
        weak = False
        if symbol == "ETH" and weak_idx >= 0:
            w = frame.iloc[weak_idx]
            w_pos = self._num(w, "position20")
            w_dist = self._num(w, "dist_mid_atr")
            weak = (
                w_pos is not None and w_pos >= 0.70
                and w_dist is not None and w_dist >= 1.0
                and (self._num(w, "close_location") or 0.0) <= 0.35
            )
        if sol_signal or eth_quiet:
            return self._decision(
                frame,
                signal="SHORT",
                component=component,
                candidate_id="REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H",
                condition_index=idx,
                exit_bars=72,
                timeframe="1h",
                variant=variant,
            )
        if weak:
            return self._decision(
                frame,
                signal="SHORT",
                component=component,
                candidate_id="REGIME_FILTERED_UPPER_REVERSION_PORTFOLIO_1H",
                condition_index=weak_idx,
                exit_bars=72,
                timeframe="1h",
                variant="ETH_upper_range_weak_close_short_delay7",
            )
        return self._blocked("signal_none", component)

    def _sideways_short_upper_flow_confirm(self, frame: pd.DataFrame) -> StrategyDecision:
        """Upper failed-auction SHORT with next-candle flow confirmation.

        Research defines the setup on candle N-1 (48h high sweep, close back
        inside the range, upper statistical extension and non-negative flow),
        then emits the signal only on the next *closed* candle N when flow is
        still non-negative.  The next-open execution contract therefore stays
        causal and has no same-candle timing ambiguity.
        """

        component = self.SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM
        required = {
            "sideways_lowvol", "high48_prev", "high", "close", "close_location",
            "z48", "flow_delta", "atr",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        if len(frame) < 2:
            return self._blocked("insufficient_confirmation_bars", component)

        setup = frame.iloc[-2]
        current = frame.iloc[-1]
        setup_high = self._num(setup, "high48_prev")
        setup_high_print = self._num(setup, "high")
        setup_close = self._num(setup, "close")
        setup_location = self._num(setup, "close_location")
        setup_z = self._num(setup, "z48")
        setup_flow = self._num(setup, "flow_delta")
        current_flow = self._num(current, "flow_delta")
        setup_ok = (
            self._bool(setup, "sideways_lowvol")
            and setup_high is not None
            and setup_high_print is not None
            and setup_high_print > setup_high
            and setup_close is not None
            and setup_close < setup_high
            and setup_location is not None
            and setup_location <= 0.40
            and setup_z is not None
            and setup_z >= 0.50
            and setup_flow is not None
            and setup_flow >= 0.0
        )
        if setup_ok and current_flow is not None and current_flow >= 0.0:
            decision = self._decision(
                frame,
                signal="SHORT",
                component=component,
                candidate_id="SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48",
                condition_index=len(frame) - 1,
                # Component id remains H48; the active bundle carries the
                # repaired H24 horizon and overrides this nominal value.
                exit_bars=48,
                timeframe="1h",
                stop_atr_mult=2.0,
                target_rr=None,
                variant="upper_failed_auction_next_flow_confirm",
            )
            # ResearchPaperBroker uses this explicit flag for bundles that
            # declare aggtrade context.  It is true only after both the setup
            # and confirmation bars carried completed-bar flow values.
            if decision.metadata is not None:
                decision.metadata["context_fresh"] = True
                decision.metadata["context_columns"] = ["flow_delta"]
                decision.metadata.update(
                    {
                        "exit_model": "atr_break_even_trailing_time",
                        "break_even_rr": 1.5,
                        "trailing_activation_rr": 2.0,
                        "trailing_atr_mult": 2.0,
                        "time_stop_bars": 24,
                    }
                )
            return decision
        return self._blocked("signal_none", component)

    def _sideways_short_hidden(self, frame: pd.DataFrame) -> StrategyDecision:
        """Alternative sideways SHORT: hidden distribution at the upper band.

        A green-looking upper-range candle is not treated as bullish when
        large-trade delta is strongly negative and taker buying is weak.  The
        setup is deliberately separate from the quiet-reversion portfolio so
        its recent failure cannot contaminate that candidate's evidence.
        """
        component = self.SIDEWAYS_SHORT_HIDDEN
        required = {
            "sideways_lowvol", "position20", "close", "open", "close_location",
            "large_delta_ratio_50k", "taker_buy_ratio", "session",
        }
        ok, missing = self._has(frame, required)
        if not ok:
            return self._blocked("missing_research_context", component, missing_columns=missing)
        row = frame.iloc[-1]
        if (
            self._bool(row, "sideways_lowvol")
            and (self._num(row, "position20") or 0.0) > 0.60
            and (self._num(row, "close_location") or 0.0) >= 0.50
            and (self._num(row, "large_delta_ratio_50k") or 0.0) <= -0.10
            and (self._num(row, "taker_buy_ratio") or 1.0) <= 0.48
        ):
            return self._decision(
                frame,
                signal="SHORT",
                component=component,
                candidate_id="SIDEWAYS_SHORT_HIDDEN_DISTRIBUTION_H72",
                condition_index=len(frame) - 1,
                exit_bars=72,
                timeframe="1h",
                stop_atr_mult=8.0,
                variant="upper_hidden_distribution_large_sell",
            )
        return self._blocked("signal_none", component)

    def analyze_candidates(self, df: pd.DataFrame) -> dict[str, StrategyDecision]:
        """Evaluate every selected sleeve on the same closed candle.

        The four-sleeve runtime intentionally shares symbols and, on 5M,
        shares one worker.  Returning a mapping prevents the old first-match
        dispatch from hiding HIGH_VOL_SHORT whenever HIGH_VOL_LONG was also
        enabled.  ``analyze`` below remains the single-decision compatibility
        API used by the normal signal path.
        """

        if df is None or len(df) < 220:
            return {}
        frame = df.copy()
        timeframe = str(getattr(self.config, "timeframe", "1h")).lower().strip()
        selected = {
            str(value)
            for value in (getattr(self.config, "research_paper_components", None) or [])
        }
        if timeframe == "5m":
            methods = (
                (self._sideways_long_5m, self.SIDEWAYS_LONG_MTF),
                (self._high_vol_short_sweep, self.HIGH_VOL_SHORT_SWEEP),
                (self._high_vol_long, self.HIGH_VOL_LONG),
                (self._high_vol_long_sweep_flip_confirm, self.HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM),
                (self._high_vol_long_impulse_pullback_reclaim, self.HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM),
            )
        elif timeframe == "1h":
            if getattr(self.config, "live_candidate_id", "") == "STRONG_CLOSE_065_SIDEWAYS_LOWVOL_D2_H12":
                methods = ((self._sideways_long, self.SIDEWAYS_LONG),)
            else:
                methods = (
                    (self._sideways_long_sell_sweep, self.SIDEWAYS_LONG_SELL_SWEEP),
                    (self._sideways_long_sell_sweep_confirm, self.SIDEWAYS_LONG_SELL_SWEEP_CONFIRM),
                    (self._sideways_long_sell_sweep_delay2, self.SIDEWAYS_LONG_SELL_SWEEP_DELAY2),
                    (self._high_vol_short, self.HIGH_VOL_SHORT),
                    (self._sideways_short, self.SIDEWAYS_SHORT),
                    (self._sideways_short_upper_flow_confirm, self.SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM),
                    (self._sideways_short_hidden, self.SIDEWAYS_SHORT_HIDDEN),
                )
        else:
            return {}
        if selected:
            methods = tuple(item for item in methods if item[1] in selected)
        return {component: method(frame) for method, component in methods}

    def analyze(self, df: pd.DataFrame) -> StrategyDecision:
        if df is None or len(df) < 220:
            return self._blocked("insufficient_bars")
        timeframe = str(getattr(self.config, "timeframe", "1h")).lower().strip()
        decisions = self.analyze_candidates(df)
        if not decisions:
            return self._blocked("unsupported_timeframe" if timeframe not in {"1h", "5m"} else "no_matching_sleeve", timeframe=timeframe)
        for decision in decisions.values():
            if decision.signal in {"LONG", "SHORT"}:
                return decision
        # Preserve the previous compatibility behavior: when no candidate
        # signals, expose the final selected block reason to the ledger.
        return next(reversed(decisions.values()))


class LiveRiskCandidateStrategy(LeveragedRotationShadowStrategy):
    """Explicitly gated execution adapter for the frozen paper candidate.

    It shares the signal definition with the shadow adapter but changes neither
    entry timing nor exit parameters. The router only constructs this strategy
    after an operator explicitly enables ``research_live_execution_enabled``.
    """

    name = "live_risk_candidate_v1"

    def analyze(self, df: pd.DataFrame) -> StrategyDecision:
        decision = super().analyze(df)
        if decision.signal is None:
            return decision
        metadata = dict(decision.metadata or {})
        metadata.update(
            {
                "shadow_only": False,
                "execution_allowed": True,
                "frozen_execution_contract": "live_risk_v1",
            }
        )
        return StrategyDecision(
            signal=decision.signal,
            atr=decision.atr,
            confidence=decision.confidence,
            reason=decision.reason.replace("shadow_", "live_risk_", 1),
            metadata=metadata,
        )


class RegimeLiveCandidateStrategy(RegimeShadowCandidateStrategy):
    """Execution adapter for one explicitly approved regime sleeve.

    The signal logic is inherited byte-for-byte from the shadow registry.  The
    only changes are the explicit execution contract and a conservative ATR
    stop.  A fixed-horizon sleeve intentionally has no exchange TP; ExitEngine
    closes it at the contract horizon while the protective stop remains live on
    the exchange.
    """

    name = "regime_live_candidates"

    def analyze(self, df: pd.DataFrame) -> StrategyDecision:
        decision = super().analyze(df)
        if decision.signal is None:
            return decision
        metadata = dict(decision.metadata or {})
        metadata.update(
            {
                "shadow_only": False,
                "execution_allowed": True,
                "frozen_execution_contract": "regime_candidate_v1",
                "stop_atr_mult": 2.5,
                "frozen_has_take_profit": False,
            }
        )
        return StrategyDecision(
            signal=decision.signal,
            atr=decision.atr,
            confidence=decision.confidence,
            reason=decision.reason.replace("shadow_", "regime_live_", 1),
            metadata=metadata,
        )


def build_strategy(mode: str, config):
    normalized = str(mode or "no_trade").strip().lower()
    if normalized == "declarative_shadow":
        from .declarative import DeclarativeShadowStrategy
        return DeclarativeShadowStrategy(config)
    if normalized == "three_reference_shadow":
        if str(getattr(config, "strategy_mode", "no_trade")).lower() != "no_trade":
            raise RuntimeError("three-reference inference requires no_trade primary")
        from .three_reference import ThreeReferenceShadowStrategy
        return ThreeReferenceShadowStrategy(config)
    if normalized in {"no_trade", "none", "disabled"}:
        return NoTradeStrategy(config)
    if normalized == "leveraged_rotation_shadow":
        if str(getattr(config, "strategy_mode", "")).lower() == "leveraged_rotation_shadow":
            raise RuntimeError(
                "leveraged_rotation_shadow is shadow-only. Use strategy.mode=no_trade "
                "and strategy.ml_shadow_strategy=leveraged_rotation_shadow."
            )
        return LeveragedRotationShadowStrategy(config)
    if normalized in {"regime_shadow_candidates", "shadow_paper_candidates"}:
        if str(getattr(config, "strategy_mode", "no_trade")).lower() in {
            "regime_shadow_candidates",
            "shadow_paper_candidates",
        }:
            raise RuntimeError(
                "regime_shadow_candidates is shadow-only. Keep strategy.mode=no_trade "
                "and set strategy.ml_shadow_strategy=regime_shadow_candidates."
            )
        return RegimeShadowCandidateStrategy(config)
    if normalized == "live_risk_candidate_v1":
        if not bool(getattr(config, "research_live_execution_enabled", False)):
            raise RuntimeError(
                "live_risk_candidate_v1 requires explicit research_live_execution_enabled=true."
            )
        return LiveRiskCandidateStrategy(config)
    if normalized == "regime_live_candidates":
        if not bool(getattr(config, "research_live_execution_enabled", False)):
            raise RuntimeError(
                "regime_live_candidates requires explicit research_live_execution_enabled=true."
            )
        if not str(getattr(config, "live_candidate_id", "") or "").strip():
            raise RuntimeError(
                "regime_live_candidates requires an explicit live_candidate_id."
            )
        return RegimeLiveCandidateStrategy(config)
    raise RuntimeError(f"Unknown live strategy mode: {mode}")
