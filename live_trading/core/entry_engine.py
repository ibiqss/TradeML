# -*- coding: utf-8 -*-
"""
Entry engine: pre-entry checks and trade execution.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import replace as _replace
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from .config import BotConfig, logger, trade_logger
from .models import Signal, TradeSetup
from .risk_engine import RiskEngine
from .order_executor import OrderExecutor
from .position import PositionManager, TradeHistoryManager
from .data_fetcher import DataFetcher
from .market_context import context_gate_allows
from .liquidation_guard import (
    evaluate_liquidation_buffer_with_brackets,
    fetch_binance_leverage_brackets,
)


class EntryEngine:
    """Execute trade entries with production safety checks.

    Handles spread validation, funding rate check, position sizing,
    market order placement, and SL/TP order placement.
    """

    def __init__(
        self,
        config: BotConfig,
        exchange,
        order_executor: OrderExecutor,
        risk_engine: RiskEngine,
        position_manager: PositionManager,
        data_fetcher: DataFetcher,
        trade_history: Optional[TradeHistoryManager] = None,
        notify_fn=None,
        event_callback=None,
    ):
        self.config = config
        self.exchange = exchange
        self.order_executor = order_executor
        self.risk_engine = risk_engine
        self.position_manager = position_manager
        self.data_fetcher = data_fetcher
        self.trade_history = trade_history
        self._notify = notify_fn or (lambda msg, **kwargs: None)
        self._event_callback = event_callback
        self._is_entering = False

    @staticmethod
    def _inc_stat(stats: dict, key: str) -> None:
        try:
            stats[key] = int(stats.get(key, 0)) + 1
        except Exception:
            pass

    def _emit_event(self, event_type: str, payload: dict) -> None:
        if self._event_callback is None:
            return
        self._event_callback(event_type, payload)

    @staticmethod
    def _validate_setup(setup: TradeSetup) -> str | None:
        """Return an entry-block reason for malformed or non-finite setups."""
        if setup.signal not in {Signal.LONG, Signal.SHORT}:
            return "invalid_signal"
        numeric = {
            "entry_price": setup.entry_price,
            "stop_loss": setup.stop_loss,
            "atr": setup.atr,
            "confidence": setup.confidence,
        }
        try:
            values = {key: float(value) for key, value in numeric.items()}
        except (TypeError, ValueError):
            return "invalid_numeric"
        if any(not math.isfinite(value) for value in values.values()):
            return "non_finite_numeric"
        if values["entry_price"] <= 0 or values["stop_loss"] <= 0 or values["atr"] <= 0:
            return "non_positive_price_or_atr"
        if not 0.0 <= values["confidence"] <= 1.0:
            return "confidence_out_of_range"
        if setup.signal == Signal.LONG and values["stop_loss"] >= values["entry_price"]:
            return "invalid_long_stop"
        if setup.signal == Signal.SHORT and values["stop_loss"] <= values["entry_price"]:
            return "invalid_short_stop"

        meta = setup.metadata or {}
        frozen_contract = bool(meta.get("frozen_execution_contract"))
        requires_target = not frozen_contract or meta.get("frozen_has_take_profit") is True
        if requires_target:
            try:
                take_profit = float(setup.take_profit)
            except (TypeError, ValueError):
                return "invalid_take_profit"
            if not math.isfinite(take_profit) or take_profit <= 0:
                return "invalid_take_profit"
            if setup.signal == Signal.LONG and take_profit <= values["entry_price"]:
                return "invalid_long_target"
            if setup.signal == Signal.SHORT and take_profit >= values["entry_price"]:
                return "invalid_short_target"
        return None

    async def execute_entry(
        self, setup: TradeSetup, candle_time, balance: float, stats: dict
    ) -> float:
        """Execute trade entry. Returns updated balance (unchanged if entry skipped).

        Args:
            setup: Signal with entry price, SL, TP, ATR
            candle_time: Current candle timestamp
            balance: Current account balance
            stats: Bot stats dict (mutated on success)

        Returns:
            Updated balance value
        """
        if self._is_entering:
            logger.warning("Entry already in progress, skipping (duplicate protection)")
            self._emit_event(
                "entry_skip",
                {"symbol": self.config.symbol, "reason": "duplicate_in_progress"},
            )
            return balance
        self._is_entering = True

        try:
            setup_error = self._validate_setup(setup)
            if setup_error:
                logger.error("Invalid trade setup blocked: %s", setup_error)
                self._inc_stat(stats, "block_invalid_setup")
                self._emit_event(
                    "entry_blocked",
                    {
                        "symbol": self.config.symbol,
                        "reason": "invalid_setup",
                        "detail": setup_error,
                    },
                )
                return balance
            # Pre-entry checks
            spread_ok = await self.check_spread()
            if not spread_ok:
                self._inc_stat(stats, "block_spread")
                self._emit_event(
                    "entry_blocked", {"symbol": self.config.symbol, "reason": "spread"}
                )
                return balance

            side = "buy" if setup.signal == Signal.LONG else "sell"
            funding_ok = await self.check_funding_rate(side)
            if not funding_ok:
                self._inc_stat(stats, "block_funding")
                self._emit_event(
                    "entry_blocked", {"symbol": self.config.symbol, "reason": "funding"}
                )
                return balance

            # Loss streak protection (backtest parity)
            if not self._check_loss_streak():
                logger.warning("LOSS STREAK — entry blocked")
                self._inc_stat(stats, "block_loss_streak")
                self._emit_event(
                    "entry_blocked",
                    {"symbol": self.config.symbol, "reason": "loss_streak"},
                )
                return balance

            # RSI extreme guard — use combo thresholds if available
            meta = setup.metadata or {}
            if meta.get("combo_filter_rsi_guard") is not None:
                rsi_guard_active = bool(meta.get("combo_filter_rsi_guard"))
            else:
                rsi_guard_active = bool(self.config.filter_rsi_guard)
            if rsi_guard_active:
                rsi_ob = (
                    float(meta["combo_filter_rsi_ob"])
                    if meta.get("combo_filter_rsi_ob") is not None
                    else self.config.filter_rsi_ob
                )
                rsi_os = (
                    float(meta["combo_filter_rsi_os"])
                    if meta.get("combo_filter_rsi_os") is not None
                    else self.config.filter_rsi_os
                )
                rsi_blocked = self._check_rsi_guard(
                    setup.signal, rsi_ob=rsi_ob, rsi_os=rsi_os
                )
                if rsi_blocked:
                    self._inc_stat(stats, "block_rsi_guard")
                    self._emit_event(
                        "entry_blocked",
                        {"symbol": self.config.symbol, "reason": "rsi_guard"},
                    )
                    return balance

            # Combo entry quality filters (backtest-live parity)
            filter_blocked = self._check_combo_entry_filters(setup)
            if filter_blocked:
                self._inc_stat(stats, "block_combo_filter")
                self._emit_event(
                    "entry_blocked",
                    {"symbol": self.config.symbol, "reason": "combo_filter"},
                )
                return balance

            context_blocked, context_reason = self._check_market_context_gate(setup)
            if context_blocked:
                self._inc_stat(stats, "block_market_context")
                self._emit_event(
                    "entry_blocked",
                    {
                        "symbol": self.config.symbol,
                        "reason": "market_context",
                        "detail": context_reason,
                    },
                )
                return balance

            meta = setup.metadata or {}
            frozen_contract = bool(meta.get("frozen_execution_contract"))
            size, notional = self.risk_engine.calculate_position_size(
                balance,
                setup.entry_price,
                setup.stop_loss,
                symbol=self.config.symbol,
                leverage_cap=float(self.config.leverage),
                wallet_utilization=float(
                    getattr(self.config, "research_paper_wallet_utilization", 0.85)
                ) if frozen_contract else 0.85,
                risk_cost_buffer_pct=float(
                    getattr(self.config, "research_paper_risk_cost_buffer_pct", 0.004)
                ) if frozen_contract else 0.0,
                risk_budget_pct=(
                    float(
                        getattr(self.config, "research_paper_risk_budget_pct", None)
                        if getattr(self.config, "research_paper_risk_budget_pct", None) is not None
                        else self.config.risk_per_trade
                    )
                    if frozen_contract
                    else None
                ),
                side=str(getattr(setup.signal, "value", setup.signal)).upper(),
            )

            if size == 0:
                logger.warning("Position size is 0, skipping")
                self._emit_event(
                    "entry_blocked",
                    {"symbol": self.config.symbol, "reason": "size_zero"},
                )
                return balance

            # Enforce Binance min_notional ($5)
            min_notional = self.config.min_notional
            if notional < min_notional:
                old_size = size
                size = round(
                    min_notional / setup.entry_price, self.config.size_precision
                )
                # Extra safety: make sure bumped notional is truly >= min
                if size * setup.entry_price < min_notional:
                    size = round(
                        (min_notional * 1.02) / setup.entry_price,
                        self.config.size_precision,
                    )
                notional = size * setup.entry_price
                logger.info(
                    f"Size bumped for min_notional: {old_size} → {size} (${notional:.2f})"
                )

            if frozen_contract:
                min_equity = float(getattr(self.config, "research_live_min_equity_usdt", 130.0))
                if not self.config.dry_run and float(balance) < min_equity:
                    self._inc_stat(stats, "block_min_live_equity")
                    self._emit_event(
                        "entry_blocked",
                        {
                            "symbol": self.config.symbol,
                            "reason": "minimum_live_equity",
                            "balance": float(balance),
                            "required": min_equity,
                        },
                    )
                    return balance
                risk_distance = (
                    abs(setup.entry_price - setup.stop_loss) / setup.entry_price
                    + float(getattr(self.config, "research_paper_risk_cost_buffer_pct", 0.004))
                )
                planned_loss_pct = (notional * risk_distance / max(float(balance), 1e-9)) * 100.0
                budget_pct = float(self.config.risk_per_trade) * 100.0
                if planned_loss_pct > budget_pct * 1.05:
                    self._inc_stat(stats, "block_risk_budget")
                    self._emit_event(
                        "entry_blocked",
                        {
                            "symbol": self.config.symbol,
                            "reason": "risk_budget_after_min_notional",
                            "planned_loss_pct": planned_loss_pct,
                            "budget_pct": budget_pct,
                        },
                    )
                    return balance

            close_side = "sell" if side == "buy" else "buy"

            # Portfolio exposure guardrails (phase-5)
            exposure_ok, exposure_msg = self.risk_engine.can_open_exposure(
                self.config.symbol,
                side,
                notional,
                balance,
            )
            if not exposure_ok:
                logger.warning(f"Portfolio risk blocked: {exposure_msg}")
                self._inc_stat(stats, "block_exposure")
                self._emit_event(
                    "entry_blocked",
                    {
                        "symbol": self.config.symbol,
                        "reason": "exposure",
                        "message": exposure_msg,
                    },
                )
                return balance

            # A frozen candidate may only reach a real exchange after an exact
            # Binance maintenance-bracket check. The old approximation was a
            # warning; a live risk contract needs a hard entry gate.
            if frozen_contract and not self.config.dry_run:
                try:
                    brackets = await fetch_binance_leverage_brackets(
                        self.exchange, self.config.symbol
                    )
                    expected_adverse_bps = (
                        abs(setup.entry_price - setup.stop_loss) / setup.entry_price
                        + float(getattr(self.config, "research_paper_risk_cost_buffer_pct", 0.004))
                    ) * 10000.0
                    liquidation = evaluate_liquidation_buffer_with_brackets(
                        leverage=float(self.config.leverage),
                        expected_adverse_bps=expected_adverse_bps,
                        min_buffer_pct=float(
                            getattr(self.config, "research_live_min_liquidation_buffer_pct", 50.0)
                        ),
                        position_notional=notional,
                        brackets=brackets,
                        require_exact_for_live=True,
                    )
                except Exception as exc:
                    logger.error("Frozen candidate liquidation guard failed: %s", exc)
                    liquidation = None
                if liquidation is None or not liquidation.allowed:
                    detail = liquidation.as_dict() if liquidation is not None else {"reason": "bracket_lookup_failed"}
                    self._inc_stat(stats, "block_liquidation_buffer")
                    self._emit_event(
                        "entry_blocked",
                        {"symbol": self.config.symbol, "reason": "liquidation_buffer", "detail": detail},
                    )
                    return balance

            logger.info(
                f"Executing {side.upper()} | Size: {size} | Notional: ${notional:.2f} | "
                f"Confidence: {setup.confidence:.2f}"
            )

            # Market order
            order = await self.order_executor.place_market_order(
                side, size, setup.entry_price
            )
            if not order:
                self._emit_event(
                    "entry_failed",
                    {"symbol": self.config.symbol, "reason": "market_order_failed"},
                )
                return balance

            if bool(order.get("unverified_fill")) and not self.config.dry_run:
                logger.critical(
                    "Market order accepted without a verified fill; issuing reduce-only emergency close"
                )
                close_order = await self.order_executor.close_position_market(
                    close_side, size, expected_price=0.0
                )
                self._emit_event(
                    "entry_failed",
                    {
                        "symbol": self.config.symbol,
                        "reason": "unverified_fill_emergency_close",
                        "close_succeeded": bool(close_order),
                    },
                )
                return balance

            fill_price = self.order_executor.get_fill_price(order, setup.entry_price)
            if fill_price <= 0:
                if not self.config.dry_run:
                    logger.critical("Fill price missing/zero in live mode; entry blocked")
                    return balance
                fill_price = setup.entry_price
                logger.warning(f"Fill price missing/zero from exchange, using setup price: {fill_price}")

            if bool(order.get("partial_fill")) and not self.config.dry_run:
                if bool(order.get("partial_fill_unresolved")):
                    self._emit_event(
                        "safety_halt",
                        {
                            "symbol": self.config.symbol,
                            "reason": "partial_fill_remainder_cancel_failed",
                            "order_id": order.get("id"),
                        },
                    )
                    raise RuntimeError("SAFETY_HALT: partial fill remainder could not be cancelled")
                filled_size = float(order.get("filled_amount", 0.0) or 0.0)
                if filled_size <= 0:
                    logger.critical("Partial-fill flag has no positive filled amount")
                    return balance
                logger.warning(
                    "Using actual partial fill size %.8f instead of requested %.8f",
                    filled_size,
                    size,
                )
                size = filled_size
                notional = size * fill_price

            # Recalculate legacy ATR exits from actual fill. Frozen candidate exits
            # retain their validated structural/catastrophic contract instead.
            atr = setup.atr
            if frozen_contract:
                if meta.get("stop_price") is not None:
                    sl = float(meta["stop_price"])
                elif meta.get("catastrophic_stop_pct") is not None:
                    distance = float(meta["catastrophic_stop_pct"])
                    sl = fill_price * (1.0 - distance if side == "buy" else 1.0 + distance)
                else:
                    self._emit_event(
                        "entry_failed", {"symbol": self.config.symbol, "reason": "frozen_stop_missing"}
                    )
                    return balance
                if (side == "buy" and sl >= fill_price) or (side == "sell" and sl <= fill_price):
                    self._emit_event(
                        "entry_failed", {"symbol": self.config.symbol, "reason": "frozen_stop_invalid_after_fill"}
                    )
                    return balance
                actual_risk_distance = (
                    abs(fill_price - sl) / fill_price
                    + float(getattr(self.config, "research_paper_risk_cost_buffer_pct", 0.004))
                )
                actual_loss_pct = (notional * actual_risk_distance / max(float(balance), 1e-9)) * 100.0
                budget_pct = float(self.config.risk_per_trade) * 100.0
                if actual_loss_pct > budget_pct * 1.10:
                    logger.error(
                        "Frozen candidate fill exceeded risk budget: %.3f%% > %.3f%%; emergency closing.",
                        actual_loss_pct,
                        budget_pct,
                    )
                    await self.order_executor.close_position_market(
                        close_side, size, expected_price=fill_price
                    )
                    self._emit_event(
                        "entry_failed",
                        {
                            "symbol": self.config.symbol,
                            "reason": "risk_budget_exceeded_after_fill",
                            "actual_loss_pct": actual_loss_pct,
                            "budget_pct": budget_pct,
                        },
                    )
                    return balance
                tp = float(meta["target_price"]) if bool(meta.get("frozen_has_take_profit")) else (
                    fill_price * (10.0 if side == "buy" else 0.1)
                )
                if bool(meta.get("frozen_has_take_profit")) and (
                    (side == "buy" and tp <= fill_price) or (side == "sell" and tp >= fill_price)
                ):
                    await self.order_executor.close_position_market(
                        close_side, size, expected_price=fill_price
                    )
                    self._emit_event(
                        "entry_failed",
                        {"symbol": self.config.symbol, "reason": "frozen_target_invalid_after_fill"},
                    )
                    return balance
            else:
                sl_mult = float(meta.get("combo_sl_atr", self.config.sl_atr_mult))
                tp_mult = float(meta.get("combo_tp_atr", self.config.tp_atr_mult))
                if side == "buy":
                    sl = fill_price - (atr * sl_mult)
                    tp = fill_price + (atr * tp_mult)
                else:
                    sl = fill_price + (atr * sl_mult)
                    tp = fill_price - (atr * tp_mult)

            # Place SL/TP in parallel (reduces latency from ~1.2s to ~0.6s)
            sl_task = self.order_executor.place_sl_order(close_side, size, sl)
            if frozen_contract and not bool(meta.get("frozen_has_take_profit")):
                sl_id = await sl_task
                tp_id = None
            else:
                tp_task = self.order_executor.place_tp_order(close_side, size, tp)
                sl_id, tp_id = await asyncio.gather(
                    sl_task, tp_task, return_exceptions=True
                )
            # Handle gather exceptions: if either returned an exception, treat as None
            if isinstance(sl_id, BaseException):
                logger.error(f"SL order raised exception: {sl_id}")
                sl_id = None
            if isinstance(tp_id, BaseException):
                logger.warning(f"TP order raised exception: {tp_id}")
                tp_id = None

            if not sl_id:
                logger.error(
                    "CRITICAL: SL order failed after retries, closing position"
                )
                if tp_id:
                    await self.order_executor.cancel_order(tp_id)
                close_order = await self.order_executor.close_position_market(
                    close_side, size, expected_price=fill_price
                )
                if not close_order:
                    logger.critical(
                        "EMERGENCY: Position open WITHOUT SL and close also failed!"
                    )
                    if self._notify:
                        self._notify(
                            "🚨 EMERGENCY: Unprotected position!\n"
                            "SL placement failed AND emergency close failed.\n"
                            "MANUAL INTERVENTION REQUIRED!",
                            critical=True,
                        )
                    self._emit_event(
                        "safety_halt",
                        {
                            "symbol": self.config.symbol,
                            "reason": "stop_loss_and_emergency_close_failed",
                            "order_id": order.get("id"),
                        },
                    )
                    raise RuntimeError("SAFETY_HALT: position remains unprotected")
                self._emit_event(
                    "entry_failed",
                    {"symbol": self.config.symbol, "reason": "sl_protection_failed"},
                )
                return balance

            if not tp_id:
                logger.warning(
                    "TP order failed — position protected by SL only. "
                    "Trailing stop will manage upside."
                )

            # Entry volume for volume-exit detection
            df = self.data_fetcher.candles
            if df is not None and "volume" in df.columns and len(df) >= 20:
                avg_volume = df["volume"].iloc[-20:].mean()
            else:
                avg_volume = 0.0

            # Record position (with entry_atr for trailing stop parity)
            self.position_manager.open_position(
                side,
                fill_price,
                size,
                sl,
                tp,
                candle_time,
                entry_volume=avg_volume,
                execution_contract=meta.get("frozen_execution_contract") if frozen_contract else None,
                frozen_has_take_profit=bool(meta.get("frozen_has_take_profit")) if frozen_contract else False,
            )
            self.position_manager.set_order_ids(sl_id, tp_id)
            # Store entry ATR + combo overrides in position (immutable update)
            if self.position_manager.position:
                meta = setup.metadata or {}
                trail_act = meta.get("combo_trail_activation")
                trail_step = meta.get("combo_trail_step")
                combo_max = meta.get("combo_max_bars")
                combo_cd = meta.get("combo_cooldown")
                combo_partial_pct = meta.get("combo_partial_close_pct")
                combo_partial_sz = meta.get("combo_partial_size")
                combo_stale_profit = meta.get("combo_stale_min_profit")
                combo_stale_bars = meta.get("combo_stale_timeout_bars")
                combo_retrace_trig = meta.get("combo_retrace_trigger")
                combo_retrace_exit = meta.get("combo_retrace_exit_pct")
                updated = _replace(
                    self.position_manager.position,
                    entry_atr=atr,
                    combo_trail_activation=float(trail_act)
                    if trail_act is not None
                    else None,
                    combo_trail_step=float(trail_step)
                    if trail_step is not None
                    else None,
                    combo_max_bars=int(combo_max) if combo_max is not None else None,
                    combo_cooldown=int(combo_cd) if combo_cd is not None else None,
                    combo_partial_close_pct=float(combo_partial_pct)
                    if combo_partial_pct is not None
                    else None,
                    combo_partial_size=float(combo_partial_sz)
                    if combo_partial_sz is not None
                    else None,
                    combo_stale_min_profit=float(combo_stale_profit)
                    if combo_stale_profit is not None
                    else None,
                    combo_stale_timeout_bars=int(combo_stale_bars)
                    if combo_stale_bars is not None
                    else None,
                    combo_retrace_trigger=float(combo_retrace_trig)
                    if combo_retrace_trig is not None
                    else None,
                    combo_retrace_exit_pct=float(combo_retrace_exit)
                    if combo_retrace_exit is not None
                    else None,
                    # Entry filter overrides
                    combo_filter_wick_rejection=bool(
                        meta.get("combo_filter_wick_rejection")
                    )
                    if meta.get("combo_filter_wick_rejection") is not None
                    else None,
                    combo_filter_wick_min_pct=float(
                        meta.get("combo_filter_wick_min_pct")
                    )
                    if meta.get("combo_filter_wick_min_pct") is not None
                    else None,
                    combo_filter_atr_regime=bool(meta.get("combo_filter_atr_regime"))
                    if meta.get("combo_filter_atr_regime") is not None
                    else None,
                    combo_filter_atr_min_ratio=float(
                        meta.get("combo_filter_atr_min_ratio")
                    )
                    if meta.get("combo_filter_atr_min_ratio") is not None
                    else None,
                    combo_filter_atr_max_ratio=float(
                        meta.get("combo_filter_atr_max_ratio")
                    )
                    if meta.get("combo_filter_atr_max_ratio") is not None
                    else None,
                    combo_filter_volume_confirm=bool(
                        meta.get("combo_filter_volume_confirm")
                    )
                    if meta.get("combo_filter_volume_confirm") is not None
                    else None,
                    combo_filter_volume_min_ratio=float(
                        meta.get("combo_filter_volume_min_ratio")
                    )
                    if meta.get("combo_filter_volume_min_ratio") is not None
                    else None,
                    combo_filter_body_quality=bool(
                        meta.get("combo_filter_body_quality")
                    )
                    if meta.get("combo_filter_body_quality") is not None
                    else None,
                    combo_filter_body_min_ratio=float(
                        meta.get("combo_filter_body_min_ratio")
                    )
                    if meta.get("combo_filter_body_min_ratio") is not None
                    else None,
                    combo_filter_body_max_ratio=float(
                        meta.get("combo_filter_body_max_ratio")
                    )
                    if meta.get("combo_filter_body_max_ratio") is not None
                    else None,
                    combo_filter_rsi_guard=bool(meta.get("combo_filter_rsi_guard"))
                    if meta.get("combo_filter_rsi_guard") is not None
                    else None,
                    combo_filter_rsi_ob=float(meta.get("combo_filter_rsi_ob"))
                    if meta.get("combo_filter_rsi_ob") is not None
                    else None,
                    combo_filter_rsi_os=float(meta.get("combo_filter_rsi_os"))
                    if meta.get("combo_filter_rsi_os") is not None
                    else None,
                    # Exit overrides
                    combo_exit_vol_dryup=bool(meta.get("combo_exit_vol_dryup"))
                    if meta.get("combo_exit_vol_dryup") is not None
                    else None,
                    combo_exit_vol_dryup_ratio=float(
                        meta.get("combo_exit_vol_dryup_ratio")
                    )
                    if meta.get("combo_exit_vol_dryup_ratio") is not None
                    else None,
                    combo_exit_vol_dryup_lookback=int(
                        meta.get("combo_exit_vol_dryup_lookback")
                    )
                    if meta.get("combo_exit_vol_dryup_lookback") is not None
                    else None,
                    combo_exit_mom_fade=bool(meta.get("combo_exit_mom_fade"))
                    if meta.get("combo_exit_mom_fade") is not None
                    else None,
                    combo_exit_mom_fade_threshold=float(
                        meta.get("combo_exit_mom_fade_threshold")
                    )
                    if meta.get("combo_exit_mom_fade_threshold") is not None
                    else None,
                    combo_exit_mom_fade_min_bars=int(
                        meta.get("combo_exit_mom_fade_min_bars")
                    )
                    if meta.get("combo_exit_mom_fade_min_bars") is not None
                    else None,
                )
                self.position_manager.update_position(updated)

            self.risk_engine.register_open_exposure(self.config.symbol, side, notional)

            # Trade counter updates on CLOSE, not on entry.

            # Liquidation awareness
            liq_distance_pct = 100.0 / self.config.leverage
            if side == "buy":
                liq_price = fill_price * (1 - liq_distance_pct / 100)
            else:
                liq_price = fill_price * (1 + liq_distance_pct / 100)
            sl_to_liq_pct = abs(sl - liq_price) / fill_price * 100

            if sl_to_liq_pct < 2.0:
                logger.warning(
                    f"SL is only {sl_to_liq_pct:.1f}% from liquidation! Liq: ${liq_price:.2f}"
                )

            # Notify (critical=True so entries are also retried)
            mode_tag = "[DRY-RUN] " if self.config.dry_run else ""
            self._notify(
                f"<b>{mode_tag}ENTRY {side.upper()}</b>\n"
                f"Price: {fill_price:.2f}\n"
                f"SL: {sl:.2f}\n"
                f"TP: {tp:.2f}\n"
                f"Size: {size}\n"
                f"Liq: ~${liq_price:.2f} ({liq_distance_pct:.0f}% away)",
                critical=True,
            )
            trade_logger.info(
                f"OPEN | {side.upper()} | {fill_price} | {size} | SL:{sl:.2f} | TP:{tp:.2f} | Liq:{liq_price:.2f}"
            )
            self._emit_event(
                "entry_executed",
                {
                    "symbol": self.config.symbol,
                    "side": side,
                    "expected_entry_price": setup.entry_price,
                    "actual_entry_price": fill_price,
                    "entry_delta_bps": round(
                        ((fill_price - setup.entry_price) / setup.entry_price) * 10000
                        if setup.entry_price
                        else 0.0,
                        4,
                    ),
                    "fill_price": fill_price,
                    "size": size,
                    "notional": notional,
                    "sl": sl,
                    "tp": tp,
                    "sl_order_id": sl_id,
                    "tp_order_id": tp_id,
                    "dry_run": bool(self.config.dry_run),
                    "reason": setup.reason,
                    "confidence": setup.confidence,
                    "slippage_pct": float(order.get("slippage_pct", 0.0) or 0.0),
                },
            )

            return balance
        finally:
            self._is_entering = False

    # =========================================================================
    # PRE-ENTRY CHECKS
    # =========================================================================
    async def check_spread(self) -> bool:
        """Check bid-ask spread before entry. Returns True if acceptable."""
        try:
            import inspect

            ticker = self.exchange.fetch_ticker(self.config.symbol)
            if inspect.isawaitable(ticker):
                ticker = await ticker

            bid = float(ticker.get("bid"))
            ask = float(ticker.get("ask"))
            max_spread = float(self.config.max_spread_pct)
            if (
                not math.isfinite(bid)
                or not math.isfinite(ask)
                or not math.isfinite(max_spread)
                or bid <= 0
                or ask <= 0
                or ask < bid
                or max_spread < 0
            ):
                logger.warning("Spread check received invalid bid/ask/config values")
                return False
            spread_pct = (ask - bid) / bid
            if spread_pct > max_spread:
                logger.warning(
                    f"SPREAD TOO WIDE: {spread_pct * 100:.4f}% — skipping entry"
                )
                return False
            logger.debug(f"Spread OK: {spread_pct * 100:.4f}%")
            return True
        except Exception as e:
            logger.warning(f"Spread check failed: {e} — blocking entry (fail-safe)")
            return False

    async def check_funding_rate(self, side: str) -> bool:
        """Check funding rate before entry. Skip if against our direction."""
        try:
            import inspect

            funding = self.exchange.fetch_funding_rate(self.config.symbol)
            if inspect.isawaitable(funding):
                funding = await funding

            rate = funding.get("fundingRate")
            if rate is None:
                logger.warning("Funding rate missing — blocking entry")
                return False
            rate = float(rate)
            max_rate = float(self.config.max_funding_rate)
            if not math.isfinite(rate) or not math.isfinite(max_rate) or max_rate < 0:
                logger.warning("Funding check received invalid rate/config values")
                return False

            is_paying = (side == "buy" and rate > 0) or (side == "sell" and rate < 0)
            abs_rate = abs(rate)

            if is_paying and abs_rate > max_rate:
                logger.warning(
                    f"FUNDING RATE: {rate * 100:.4f}% — {side.upper()} would pay — skipping"
                )
                return False

            logger.debug(
                f"Funding OK: {rate * 100:.4f}% ({'paying' if is_paying else 'receiving'})"
            )
            return True
        except Exception as e:
            logger.warning(f"Funding check failed: {e} — blocking entry (fail-safe)")
            return False

    def _check_loss_streak(self) -> bool:
        """RiskEngine owns loss-streak pauses; keep entry checks consistent."""
        pause_until = getattr(self.risk_engine, "pause_until", None)
        if pause_until is None:
            return True

        now = datetime.now(timezone.utc)
        if pause_until.tzinfo is None:
            pause_until = pause_until.replace(tzinfo=timezone.utc)
        if now >= pause_until:
            return True

        remaining = pause_until - now
        logger.info(
            "Loss streak pause active: %sh %sm remaining",
            remaining.seconds // 3600,
            (remaining.seconds % 3600) // 60,
        )
        return False

    def _check_rsi_guard(
        self,
        signal,
        rsi_ob: float = 75.0,
        rsi_os: float = 25.0,
    ) -> bool:
        """Block entry if RSI is at extreme level opposing the signal.

        Args:
            signal: Signal.LONG or Signal.SHORT
            rsi_ob: Overbought threshold (combo or config)
            rsi_os: Oversold threshold (combo or config)

        Returns True if entry should be BLOCKED.
        """
        try:
            df = self.data_fetcher.get_candle_df(min_bars=20, closed_only=True)
            if df is None or len(df) < 20:
                return False

            close = df["close"]
            delta = close.diff()
            gain = delta.where(delta > 0, 0.0)
            loss_vals = -delta.where(delta < 0, 0.0)
            avg_gain = gain.rolling(14, min_periods=1).mean()
            avg_loss = loss_vals.rolling(14, min_periods=1).mean()

            avg_loss_last = float(avg_loss.iloc[-1] or 0.0)
            rs = avg_gain.iloc[-1] / (avg_loss_last if avg_loss_last > 0 else np.inf)
            rsi = 100 - (100 / (1 + rs))

            from .models import Signal

            if signal == Signal.LONG and rsi > rsi_ob:
                logger.info(f"RSI GUARD blocked LONG | RSI: {rsi:.1f} > OB: {rsi_ob}")
                return True
            if signal == Signal.SHORT and rsi < rsi_os:
                logger.info(f"RSI GUARD blocked SHORT | RSI: {rsi:.1f} < OS: {rsi_os}")
                return True
        except Exception as e:
            logger.debug(f"RSI guard check failed: {e}")

        return False

    def _check_combo_entry_filters(self, setup) -> bool:
        """Check combo-specific entry quality filters (backtest parity).

        Mirrors OptimizedBacktest filter logic:
        - filter_wick_rejection: reject candles with small wick ratio
        - filter_atr_regime: reject when ATR is abnormally low/high
        - filter_volume_confirm: reject when volume is below average
        - filter_body_quality: reject when body ratio is outside range

        Returns True if entry should be BLOCKED.
        """
        meta = setup.metadata or {}

        try:
            df = self.data_fetcher.get_candle_df(min_bars=50, closed_only=True)
            if df is None or len(df) < 20:
                return False

            last = df.iloc[-1]
            h, l, o, c = last["high"], last["low"], last["open"], last["close"]
            candle_range = h - l

            if candle_range <= 0:
                return False

            # --- Wick Rejection Filter ---
            wick_active = meta.get("combo_filter_wick_rejection")
            if wick_active:
                min_pct = float(meta.get("combo_filter_wick_min_pct", 0.15))
                if c >= o:  # Bullish candle
                    upper_wick = h - c
                    lower_wick = o - l
                else:  # Bearish candle
                    upper_wick = h - o
                    lower_wick = c - l

                from .models import Signal

                if setup.signal == Signal.LONG:
                    wick_ratio = lower_wick / candle_range
                else:
                    wick_ratio = upper_wick / candle_range

                if wick_ratio < min_pct:
                    logger.info(
                        f"WICK FILTER blocked | ratio={wick_ratio:.3f} < {min_pct}"
                    )
                    return True

            # --- ATR Regime Filter ---
            atr_active = meta.get("combo_filter_atr_regime")
            if atr_active:
                from strategy.indicators import calc_atr

                atr_series = calc_atr(df["high"], df["low"], df["close"], 14)
                if len(atr_series) >= 20:
                    current_atr = atr_series.iloc[-1]
                    avg_atr = atr_series.iloc[-50:].mean()
                    if avg_atr > 0:
                        ratio = current_atr / avg_atr
                        min_r = float(meta.get("combo_filter_atr_min_ratio", 0.5))
                        max_r = float(meta.get("combo_filter_atr_max_ratio", 2.5))
                        if ratio < min_r or ratio > max_r:
                            logger.info(
                                f"ATR REGIME FILTER blocked | ratio={ratio:.2f} "
                                f"(range: {min_r}-{max_r})"
                            )
                            return True

            # --- Volume Confirm Filter ---
            vol_active = meta.get("combo_filter_volume_confirm")
            if vol_active and "volume" in df.columns:
                min_ratio = float(meta.get("combo_filter_volume_min_ratio", 0.8))
                curr_vol = df["volume"].iloc[-1]
                avg_vol = df["volume"].iloc[-20:].mean()
                candle_bullish = c > o
                if setup.signal == Signal.LONG and not candle_bullish:
                    logger.info("VOLUME FILTER blocked | candle color opposes LONG")
                    return True
                if setup.signal == Signal.SHORT and candle_bullish:
                    logger.info("VOLUME FILTER blocked | candle color opposes SHORT")
                    return True
                if avg_vol > 0 and curr_vol < avg_vol * min_ratio:
                    logger.info(
                        f"VOLUME FILTER blocked | vol={curr_vol:.0f} < "
                        f"{min_ratio:.0%} × avg={avg_vol:.0f}"
                    )
                    return True

            # --- Body Quality Filter ---
            body_active = meta.get("combo_filter_body_quality")
            if body_active:
                from strategy.indicators import calc_atr

                body = abs(c - o)
                body_ratio = body / candle_range if candle_range > 0 else 0
                min_br = float(meta.get("combo_filter_body_min_ratio", 0.15))
                max_br = float(meta.get("combo_filter_body_max_ratio", 0.85))
                if body_ratio < min_br:
                    logger.info(
                        f"BODY FILTER blocked | ratio={body_ratio:.3f} "
                        f"(range: {min_br}-{max_br})"
                    )
                    return True
                atr_val = calc_atr(df["high"], df["low"], df["close"], 14).iloc[-1]
                if (
                    body_ratio > max_br
                    and pd.notna(atr_val)
                    and candle_range > atr_val * 1.5
                ):
                    logger.info(
                        f"BODY FILTER blocked | ratio={body_ratio:.3f} "
                        f"(range: {min_br}-{max_br})"
                    )
                    return True

        except Exception as e:
            logger.debug(f"Combo entry filter check failed: {e}")

        return False

    def _check_market_context_gate(self, setup) -> tuple[bool, str]:
        """Block entries when real-time orderflow/depth disagrees with signal."""
        if not bool(getattr(self.config, "market_context_gate_enabled", False)):
            return False, "disabled"

        side = "LONG" if setup.signal == Signal.LONG else "SHORT"
        snapshot = self.data_fetcher.get_market_context()
        allowed, reason = context_gate_allows(
            snapshot,
            side,
            max_age_seconds=float(self.config.market_context_max_age_seconds),
            max_spread_bps=float(self.config.market_context_max_spread_bps),
            min_abs_imbalance=float(self.config.market_context_min_imbalance),
            require_delta_agreement=bool(self.config.market_context_require_delta),
            require_vwap_agreement=bool(self.config.market_context_require_vwap),
        )
        if not allowed:
            logger.info(
                f"MARKET CONTEXT blocked | side={side} | reason={reason} | "
                f"ctx={snapshot.as_dict()}"
            )
            return True, reason
        return False, "ok"
