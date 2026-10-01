# -*- coding: utf-8 -*-
"""
Exit engine: position monitoring, exit condition checks, PnL calculation.
Uses immutable Position — all updates via dataclasses.replace().
"""

from __future__ import annotations

import asyncio
import math
import time as _time

from dataclasses import replace as _replace
from datetime import datetime, timezone

from .config import BotConfig, logger, trade_logger
from .models import Position
from .signal_engine import SignalEngine
from .risk_engine import RiskEngine
from .order_executor import OrderExecutor
from .position import PositionManager, TradeResult, TradeHistoryManager
from .data_fetcher import DataFetcher
from strategy.indicators import calc_atr


class ExitEngine:
    """Monitor open positions and handle all exit conditions.

    Responsible for:
    - Position status checking (exchange sync)
    - 5 exit condition handlers (stale, max_time, retrace, partial, trailing, reversal)
    - Dry-run SL/TP simulation
    - Exchange-side close detection
    - Standardized PnL calculation
    - Trade history recording
    - Exit notification building
    """

    def __init__(
        self,
        config: BotConfig,
        exchange,
        order_executor: OrderExecutor,
        risk_engine: RiskEngine,
        position_manager: PositionManager,
        data_fetcher: DataFetcher,
        signal_engine: SignalEngine,
        trade_history: TradeHistoryManager,
        notify_fn=None,
        sync_balance_fn=None,
        event_callback=None,
    ):
        self.config = config
        self.exchange = exchange
        self.order_executor = order_executor
        self.risk_engine = risk_engine
        self.position_manager = position_manager
        self.data_fetcher = data_fetcher
        self.signal_engine = signal_engine
        self.trade_history = trade_history
        self._notify = notify_fn or (lambda msg, **kwargs: None)
        self._event_callback = event_callback
        if sync_balance_fn is None:

            async def _noop_sync_balance():
                return None

            self._sync_balance = _noop_sync_balance
        else:
            self._sync_balance = sync_balance_fn

        # Mutable state shared with bot
        self.balance = 0.0
        self.stats = {"trades": 0, "wins": 0, "losses": 0, "total_pnl": 0.0}

        # SL health check throttle (avoid API rate limit)
        self._last_sl_check_time: float = 0.0
        self._sl_check_interval: float = 30.0  # seconds between checks

    def _emit_event(self, event_type: str, payload: dict) -> None:
        if self._event_callback is None:
            return
        self._event_callback(event_type, payload)

    # =========================================================================
    # HELPERS
    # =========================================================================
    def _update_pos(self, pos: Position, **kwargs) -> Position:
        """Create updated Position copy and persist to position manager."""
        new_pos = _replace(pos, **kwargs)
        self.position_manager.update_position(new_pos)
        return new_pos

    async def _get_exchange_position_size(self, fallback: float) -> float:
        """Fetch ACTUAL position size from exchange. Returns fallback if unavailable.

        CRITICAL: Always close with exchange's real size, not internal pos.size.
        pos.size can drift from reality after partial closes, restarts, or sync issues.
        """
        if self.config.dry_run:
            return fallback
        try:
            positions = await self.exchange.fetch_positions([self.config.symbol])
            for p in positions:
                contracts = abs(float(p.get("contracts", 0)))
                if not math.isfinite(contracts):
                    raise RuntimeError("exchange position size is non-finite")
                if contracts > 0:
                    if contracts != fallback:
                        logger.info(
                            f"Exchange size differs: exchange={contracts} vs internal={fallback}"
                        )
                    return contracts
            logger.info("Exchange reports no open contracts for %s", self.config.symbol)
            return 0.0
        except Exception as e:
            logger.warning(f"Could not fetch exchange position size: {e}")
            if not self.config.dry_run:
                self._emit_event("safety_halt", {"symbol": self.config.symbol, "reason": "exchange_position_sync_failed", "error": str(e)})
                raise RuntimeError("SAFETY_HALT: exchange position size unavailable") from e
        return fallback

    async def _estimate_exchange_exit_price(self, pos: Position) -> float:
        """Estimate close price from recent exchange trades.

        Prefer fills tied to this position's SL/TP order ids. Otherwise use recent
        opposite-side trades after entry time as a fallback.
        """
        fallback_price = self.data_fetcher.get_last_price()
        try:
            recent_trades = await self.exchange.fetch_my_trades(
                self.config.symbol,
                limit=20,
            )
        except Exception as e:
            logger.warning(f"Could not fetch accurate exit price: {e}")
            if not self.config.dry_run:
                self._emit_event(
                    "safety_halt",
                    {"symbol": self.config.symbol, "reason": "exit_fill_unavailable", "error": str(e)},
                )
                raise RuntimeError("NON_COMPARABLE: exchange exit fill unavailable") from e
            return fallback_price

        if not recent_trades:
            if not self.config.dry_run:
                self._emit_event(
                    "safety_halt",
                    {"symbol": self.config.symbol, "reason": "exit_fill_unavailable"},
                )
                raise RuntimeError("NON_COMPARABLE: exchange returned no exit fills")
            return fallback_price

        close_side = "sell" if pos.side == "buy" else "buy"
        entry_ms = int(pos.entry_time.timestamp() * 1000)
        tracked_order_ids = {
            str(x) for x in (pos.sl_order_id, pos.tp_order_id) if x is not None
        }

        def _trade_matches(trade: dict) -> bool:
            if str(trade.get("side", "")).lower() != close_side:
                return False
            ts = int(trade.get("timestamp", 0) or 0)
            if ts and ts + 1000 < entry_ms:
                return False
            return True

        matches = [t for t in recent_trades if _trade_matches(t)]
        if tracked_order_ids:
            id_matches = [
                t
                for t in matches
                if str(t.get("order") or t.get("orderId") or "") in tracked_order_ids
            ]
            if id_matches:
                matches = id_matches

        if not matches:
            if not self.config.dry_run:
                self._emit_event(
                    "safety_halt",
                    {"symbol": self.config.symbol, "reason": "exit_fill_unmatched"},
                )
                raise RuntimeError("NON_COMPARABLE: no matching exchange exit fill")
            return fallback_price

        valid_fills: list[tuple[float, float]] = []
        for trade in matches:
            try:
                amount = float(trade.get("amount", 0) or 0)
                price = float(trade.get("price", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(amount) and math.isfinite(price) and amount > 0 and price > 0:
                valid_fills.append((price, amount))
        qty = sum(amount for _, amount in valid_fills)
        if qty > 0:
            return sum(price * amount for price, amount in valid_fills) / qty
        if not self.config.dry_run:
            self._emit_event(
                "safety_halt",
                {"symbol": self.config.symbol, "reason": "exit_fill_invalid"},
            )
            raise RuntimeError("NON_COMPARABLE: exchange exit fills invalid")
        return fallback_price

    async def _close_position_market(
        self,
        pos: Position,
        exit_type: str,
        fallback_price: float,
        cancel_orders: bool = True,
        size_override: float | None = None,
    ) -> bool:
        """Reduce-only market close that never opens a reverse position."""
        close_side = "sell" if pos.side == "buy" else "buy"
        close_size = (
            float(size_override)
            if size_override is not None
            else await self._get_exchange_position_size(pos.size)
        )

        if not math.isfinite(close_size):
            raise RuntimeError("SAFETY_HALT: close position size is non-finite")
        if close_size <= 0:
            logger.warning(
                "Close skipped market order because exchange is already flat | %s",
                exit_type,
            )
            await self.close_position_with_pnl(
                pos,
                fallback_price,
                exit_type,
                cancel_orders=cancel_orders,
                expected_exit_price=fallback_price,
            )
            return True

        order = await self.order_executor.close_position_market(
            close_side,
            close_size,
            expected_price=fallback_price,
        )
        if not order:
            return False
        if bool(order.get("unverified_fill")) and not self.config.dry_run:
            self._emit_event(
                "safety_halt",
                {
                    "symbol": self.config.symbol,
                    "reason": "exit_fill_unverified",
                    "order_id": order.get("id"),
                },
            )
            logger.critical("Exit order accepted but fill is unverified; preserving local position")
            return False

        exit_price = self.order_executor.get_fill_price(order, fallback_price)
        if close_size != pos.size:
            pos = _replace(pos, size=close_size)
        await self.close_position_with_pnl(
            pos,
            exit_price,
            exit_type,
            cancel_orders=cancel_orders,
            expected_exit_price=fallback_price,
        )
        return True

    # =========================================================================
    # POSITION STATUS DISPATCHER
    # =========================================================================
    async def check_position_status(self):
        """Check position status and delegate to specific exit handlers."""
        try:
            if self.config.dry_run:
                is_open = self.position_manager.has_position()
            else:
                positions = await self.exchange.fetch_positions([self.config.symbol])
                contract_sizes = [abs(float(p["contracts"])) for p in positions]
                if any(not math.isfinite(size) for size in contract_sizes):
                    raise RuntimeError("exchange position size is non-finite")
                is_open = any(size > 0 for size in contract_sizes)

            logger.debug(
                f"Position check: exchange_open={is_open}, internal={self.position_manager.has_position()}"
            )

            # SL order health check — EVERY cycle (live mode only)
            if not self.config.dry_run and self.position_manager.has_position():
                await self._verify_sl_order_alive()

            # Active position management
            if is_open and self.position_manager.has_position():
                pos = self.position_manager.position
                if pos is None:
                    return
                curr_price = self.data_fetcher.get_last_price()
                _, pnl_pct = self.calculate_trade_pnl(pos, curr_price)

                pos = self._update_position_tracking(pos, curr_price, pnl_pct)

                # Check exit conditions (backtest priority order)
                exited = await self._run_exit_checks(pos, curr_price, pnl_pct)
                if exited:
                    return

                # Non-exit management actions
                await self._run_management_actions(pos, curr_price, pnl_pct)

            # Dry-run SL/TP simulation
            if self.config.dry_run and self.position_manager.has_position():
                await self._check_dry_sl_tp()

            # Exchange closed our position
            if not is_open and self.position_manager.has_position():
                await self._handle_exchange_closed()

        except Exception as e:
            logger.error(f"Position check error: {e}", exc_info=True)
            # CRITICAL: notify on position check failure — do NOT swallow silently
            if self.position_manager.has_position():
                self._notify(
                    "🚨 <b>CRITICAL: Position check error</b>\n"
                    f"Error: {e}\n"
                    "Position may be unmonitored!",
                    critical=True,
                )
            if not self.config.dry_run:
                self._emit_event("safety_halt", {"symbol": self.config.symbol, "reason": "position_check_failed", "error": str(e)})
                raise RuntimeError("SAFETY_HALT: position check failed") from e

    async def _run_exit_checks(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> bool:
        """Run exit checks (async because some trigger order placement)."""
        if pos.execution_contract:
            # Frozen research contract is stop/target-or-fixed-time only. Generic
            # stale, retrace, reversal, partial, and momentum exits would create
            # a strategy that was never validated.
            return await self._check_max_time_exit(pos, curr_price, pnl_pct)
        if await self._check_stale_exit(pos, pnl_pct):
            return True
        if await self._check_max_time_exit(pos, curr_price, pnl_pct):
            return True
        if await self._check_retrace_exit(pos, curr_price, pnl_pct):
            return True
        if await self._check_signal_reversal(pos, curr_price, pnl_pct):
            return True
        if await self._check_vol_dryup_exit(pos, curr_price, pnl_pct):
            return True
        if await self._check_mom_fade_exit(pos, curr_price, pnl_pct):
            return True
        if await self._check_partial_close(pos, curr_price, pnl_pct):
            return True
        return False

    async def _run_management_actions(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> None:
        """Run management actions (async because trailing updates SL orders)."""
        if pos.execution_contract:
            return
        # Trailing stop is the only management action (breakeven removed)
        await self._check_trailing_stop(pos, curr_price, pnl_pct)

    # =========================================================================
    # SL ORDER HEALTH CHECK
    # =========================================================================
    async def _verify_sl_order_alive(self) -> None:
        """Verify SL order still exists on exchange. Emergency close if missing.

        This is the MOST CRITICAL safety check. If the SL order disappears
        (exchange cancel, trailing update failure, timeout), the position is
        completely unprotected and can cause catastrophic losses.

        Rate-limited to every 30 seconds to avoid API rate limit issues.

        Action chain:
        1. Check if SL order ID exists in open orders
        2. If missing → place new SL at current stop_loss price
        3. If new SL also fails → EMERGENCY market close + CRITICAL alert
        """
        # Rate limit: don't check more than once per interval
        now = _time.monotonic()
        if now - self._last_sl_check_time < self._sl_check_interval:
            return
        self._last_sl_check_time = now

        pos = self.position_manager.position
        if pos is None:
            return

        sl_order_id = pos.sl_order_id
        if not sl_order_id:
            # No SL order ID recorded — this should never happen but handle it
            logger.error("CRITICAL: Position has no SL order ID!")
            await self._emergency_replace_sl(pos)
            return

        try:
            open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
            # Compare as strings — ccxt may return int or str IDs
            sl_id_str = str(sl_order_id)
            sl_exists = any(str(o["id"]) == sl_id_str for o in open_orders)

            if sl_exists:
                return  # SL is alive, all good

            real_size = await self._get_exchange_position_size(pos.size)
            if real_size <= 0:
                logger.warning(
                    "SL missing but exchange is already flat; reconciling closed position"
                )
                await self._handle_exchange_closed()
                return

            # SL order is MISSING from exchange!
            logger.error(
                f"CRITICAL: SL order {sl_order_id} NOT FOUND in open orders! "
                f"Position is UNPROTECTED!"
            )
            await self._emergency_replace_sl(pos, real_size=real_size)
            # Push next check far out to let new SL propagate
            self._last_sl_check_time = _time.monotonic() + 60

        except Exception as e:
            logger.error(f"SL health check failed: {e}")
            # Don't take emergency action on API errors — could be transient
            # But do notify so we know about it
            self._notify(
                f"⚠️ <b>SL health check failed</b>\nError: {e}\nWill retry next cycle.",
                critical=True,
            )
            self._emit_event("safety_halt", {"symbol": self.config.symbol, "reason": "sl_health_check_failed", "error": str(e)})
            raise RuntimeError("SAFETY_HALT: SL health check failed") from e

    async def _emergency_replace_sl(
        self, pos: Position, real_size: float | None = None
    ) -> None:
        """Attempt to replace missing SL. Emergency market close if that fails too."""
        close_side = "sell" if pos.side == "buy" else "buy"

        # Get real size from exchange, not internal pos.size
        if real_size is None:
            real_size = await self._get_exchange_position_size(pos.size)

        if real_size <= 0:
            await self.close_position_with_pnl(
                pos,
                await self._estimate_exchange_exit_price(pos),
                "EMERGENCY_SL_MISSING",
                cancel_orders=False,
            )
            return

        # Attempt 1: Place new SL at current stop_loss price
        new_sl_id = await self.order_executor.place_sl_order(
            close_side, real_size, pos.stop_loss
        )

        if new_sl_id:
            logger.warning(
                f"Emergency SL replacement successful: {new_sl_id} "
                f"@ ${pos.stop_loss:.2f}"
            )
            self._update_pos(pos, sl_order_id=new_sl_id)
            # NOTE: No Telegram notification — SL replacement is logged only.
            # Only CATASTROPHIC failures (can't place SL AND can't close) notify.
            return

        # Attempt 2: SL placement failed — EMERGENCY MARKET CLOSE
        logger.critical(
            "EMERGENCY: SL replacement FAILED! Closing position via market order!"
        )

        close_order = await self.order_executor.close_position_market(
            close_side,
            real_size,
            expected_price=self.data_fetcher.get_last_price(),
        )

        if close_order and not bool(close_order.get("unverified_fill")):
            exit_price = self.order_executor.get_fill_price(
                close_order,
                self.data_fetcher.get_last_price(),
            )
            self._notify(
                "🚨 <b>EMERGENCY CLOSE</b>\n"
                "SL order missing AND replacement failed!\n"
                f"Market close @ ${exit_price:.2f}\n"
                "Manual review required!",
                critical=True,
            )
            # Cancel TP if exists
            if pos.tp_order_id:
                try:
                    await self.order_executor.cancel_order(pos.tp_order_id)
                except Exception:
                    pass
            await self.close_position_with_pnl(
                pos, exit_price, "EMERGENCY_SL_MISSING", cancel_orders=False
            )
        else:
            # Absolute worst case: can't close position at all
            logger.critical(
                "CATASTROPHIC: Position UNPROTECTED — "
                "SL missing + replacement failed + market close failed!"
            )
            self._notify(
                "🚨🚨🚨 <b>CATASTROPHIC</b>\n"
                "Position completely unprotected!\n"
                "SL missing + replace failed + close failed!\n"
                "MANUAL INTERVENTION REQUIRED IMMEDIATELY!",
                critical=True,
            )
            self._emit_event("safety_halt", {"symbol": self.config.symbol, "reason": "unprotected_position_emergency_close_failed"})
            raise RuntimeError("SAFETY_HALT: unprotected position could not be closed")

    # =========================================================================
    # TRACKING
    # =========================================================================
    def _update_position_tracking(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> Position:
        """Update bar count, highest PnL, and highest/lowest price tracking.

        Returns updated (new) Position instance.
        """
        updates = {}

        if pos.highest_price == 0.0:
            updates["highest_price"] = pos.entry_price

        curr_candle_time = self.data_fetcher.get_last_candle_time()
        if pos.last_bar_time != curr_candle_time:
            updates["bars_in_trade"] = pos.bars_in_trade + 1
            updates["last_bar_time"] = curr_candle_time
            logger.debug(f"Bar {pos.bars_in_trade + 1} | PnL: {pnl_pct * 100:+.1f}%")

        updates["highest_pnl"] = max(pos.highest_pnl, pnl_pct)

        # Use high/low for peak tracking (matches backtest wick behavior)
        current_highest = updates.get("highest_price", pos.highest_price)
        df = self.data_fetcher.candles
        if df is not None and len(df) > 0:
            last_candle = df.iloc[-1]
            if pos.side == "buy":
                updates["highest_price"] = max(
                    current_highest, float(last_candle["high"])
                )
            else:
                updates["highest_price"] = min(
                    current_highest if current_highest > 0 else float("inf"),
                    float(last_candle["low"]),
                )
        else:
            if pos.side == "buy":
                updates["highest_price"] = max(current_highest, curr_price)
            else:
                updates["highest_price"] = min(
                    current_highest if current_highest > 0 else float("inf"), curr_price
                )

        return self._update_pos(pos, **updates)

    # =========================================================================
    # EXIT CONDITION HANDLERS
    # =========================================================================
    async def _check_stale_exit(self, pos: Position, pnl_pct: float) -> bool:
        """Exit if trade going nowhere after N bars."""
        timeout_bars = (
            pos.combo_stale_timeout_bars
            if pos.combo_stale_timeout_bars is not None
            else self.config.stale_timeout_bars
        )
        min_profit = (
            pos.combo_stale_min_profit
            if pos.combo_stale_min_profit is not None
            else self.config.stale_min_profit
        )
        if pos.bars_in_trade >= timeout_bars:
            if pos.highest_pnl < min_profit:
                close_size = await self._get_exchange_position_size(pos.size)
                logger.warning(
                    f"STALE EXIT | Bar {pos.bars_in_trade}/{timeout_bars} | Best PnL: {pos.highest_pnl * 100:.1f}% < {min_profit * 100:.1f}% | Size: {close_size}"
                )
                return await self._close_position_market(
                    pos,
                    "STALE",
                    self.data_fetcher.get_last_price(),
                    size_override=close_size,
                )
        return False

    async def _check_max_time_exit(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> bool:
        """Exit if position open too long (max bars)."""
        # Use combo override if available, else config default
        max_bars = (
            pos.combo_max_bars
            if pos.combo_max_bars is not None
            else self.config.max_bars_in_trade
        )
        if pos.bars_in_trade >= max_bars:
            close_size = await self._get_exchange_position_size(pos.size)
            logger.warning(
                f"MAX_TIME EXIT | Bar {pos.bars_in_trade}/{max_bars} | Size: {close_size}"
            )
            return await self._close_position_market(
                pos,
                "MAX_TIME",
                curr_price,
                size_override=close_size,
            )
        return False

    async def _check_retrace_exit(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> bool:
        """Exit if made profit but gave too much back."""
        retrace_trigger = (
            pos.combo_retrace_trigger
            if pos.combo_retrace_trigger is not None
            else self.config.retrace_trigger_pct
        )
        retrace_exit_pct = (
            pos.combo_retrace_exit_pct
            if pos.combo_retrace_exit_pct is not None
            else self.config.retrace_exit_pct
        )
        if pos.highest_pnl * 100 >= retrace_trigger:
            if pos.side == "buy":
                retrace_pct = (pos.highest_price - curr_price) / pos.highest_price * 100
            else:
                retrace_pct = (curr_price - pos.highest_price) / pos.highest_price * 100

            if retrace_pct >= retrace_exit_pct:
                close_size = await self._get_exchange_position_size(pos.size)
                logger.warning(
                    f"RETRACE EXIT | Peak: {pos.highest_pnl * 100:.1f}% | Retrace: {retrace_pct:.1f}% | Size: {close_size}"
                )
                return await self._close_position_market(
                    pos,
                    "RETRACE",
                    curr_price,
                    size_override=close_size,
                )
        return False

    async def _check_partial_close(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> bool:
        """Close position at partial close target (100% = full close at target)."""
        # Use combo override if available — config default was wrong scale (2.2% vs needed 8%)
        partial_pct = (
            pos.combo_partial_close_pct
            if pos.combo_partial_close_pct is not None
            else self.config.partial_close_pct
        )
        partial_sz = (
            pos.combo_partial_size
            if pos.combo_partial_size is not None
            else self.config.partial_size
        )
        if pnl_pct * 100 >= partial_pct and not pos.partial_close_done:
            close_side = "sell" if pos.side == "buy" else "buy"
            partial_amount = pos.size * partial_sz
            partial_notional = partial_amount * curr_price

            if partial_notional < self.config.min_notional:
                logger.debug(
                    f"Partial close skipped: ${partial_notional:.2f} < ${self.config.min_notional}"
                )
                self._update_pos(pos, partial_close_done=True)
                return False

            order = await self.order_executor.close_position_market(
                close_side,
                partial_amount,
                expected_price=curr_price,
            )
            if order:
                if bool(order.get("unverified_fill")) and not self.config.dry_run:
                    self._emit_event(
                        "safety_halt",
                        {
                            "symbol": self.config.symbol,
                            "reason": "partial_exit_fill_unverified",
                            "order_id": order.get("id"),
                        },
                    )
                    logger.critical(
                        "Partial exit fill is unverified; preserving prior size and protection state"
                    )
                    return False
                exit_price = self.order_executor.get_fill_price(order, curr_price)

                if partial_sz >= 1.0:
                    await self.close_position_with_pnl(pos, exit_price, "PARTIAL_FULL")
                    return True
                else:
                    remaining_size = pos.size * (1.0 - partial_sz)
                    old_sl_id, old_tp_id = pos.sl_order_id, pos.tp_order_id

                    # PLACE-BEFORE-CANCEL: new SL/TP first, then cancel old
                    # Position is NEVER without SL protection
                    new_sl_id = await self.order_executor.place_sl_order(
                        close_side, remaining_size, pos.stop_loss
                    )
                    new_tp_id = await self.order_executor.place_tp_order(
                        close_side, remaining_size, pos.take_profit
                    )

                    if new_sl_id:
                        # New SL confirmed — now safe to cancel old orders
                        if old_sl_id:
                            await self.order_executor.cancel_order(old_sl_id)
                        if old_tp_id:
                            await self.order_executor.cancel_order(old_tp_id)
                    else:
                        # New SL failed — keep old SL alive, cancel new TP if placed
                        logger.error(
                            "CRITICAL: New SL failed after partial close — "
                            "keeping old SL for remaining position!"
                        )
                        if new_tp_id:
                            await self.order_executor.cancel_order(new_tp_id)
                        # Don't cancel old orders — they protect the position
                        new_sl_id = old_sl_id
                        new_tp_id = old_tp_id
                        self._notify(
                            "⚠️ <b>Partial close SL failed!</b>\n"
                            f"Remaining {remaining_size} units using OLD SL.\n"
                            "Old SL size may be oversized but position is protected.",
                            critical=True,
                        )

                    update_kwargs = {
                        "partial_close_done": True,
                        "size": remaining_size,
                        "sl_order_id": new_sl_id,
                        "tp_order_id": new_tp_id,
                    }

                    self._update_pos(pos, **update_kwargs)
                    self.risk_engine.register_close_exposure(
                        self.config.symbol,
                        pos.side,
                        partial_amount * pos.entry_price,
                        decrement_position=False,
                    )

                    self._notify(
                        f"PARTIAL CLOSE <b>{partial_sz * 100:.0f}%</b>\n"
                        f"@ +{pnl_pct * 100:.1f}% profit\n"
                        f"Trailing on {(1 - partial_sz) * 100:.0f}%"
                    )
        return False

    async def _check_trailing_stop(
        self, pos: Position, curr_price: float, pnl_pct: float
    ):
        """Update trailing stop when profitable. Uses combo ATR params for backtest parity."""
        if not self.config.enable_trailing_stop:
            return

        # Use entry ATR for trail distance (matches backtest exactly)
        entry_atr = pos.entry_atr
        if entry_atr <= 0:
            # Fallback: compute current ATR if entry_atr not available
            df = self.data_fetcher.candles
            if df is None or len(df) <= 50:
                return
            atr_series = calc_atr(df["high"], df["low"], df["close"], 14)
            entry_atr = atr_series.iloc[-1]

        # Combo-specific trailing (ATR-based, matches backtest)
        if pos.combo_trail_activation is not None and pos.combo_trail_step is not None:
            # ATR-based activation: activate when price moved > trail_activation * ATR
            price_move = abs(curr_price - pos.entry_price)
            activation_distance = entry_atr * pos.combo_trail_activation

            if price_move < activation_distance:
                return  # Not activated yet

            # Trail distance = trail_step * ATR (single flat step, like backtest)
            trail_distance = entry_atr * pos.combo_trail_step
        else:
            # Legacy config-based trailing (percentage activation + tiered mult)
            if pnl_pct <= self.config.trailing_start_pct:
                return

            pnl_pct_100 = pnl_pct * 100
            if pnl_pct_100 >= 5.0:
                trail_mult = self.config.trail_mult_high
            elif pnl_pct_100 >= 3.0:
                trail_mult = self.config.trail_mult_mid
            else:
                trail_mult = self.config.trail_mult_low

            trail_distance = entry_atr * trail_mult

        if pos.side == "buy":
            trailing_sl = curr_price - trail_distance
            should_update = trailing_sl > pos.stop_loss
        else:
            trailing_sl = curr_price + trail_distance
            should_update = trailing_sl < pos.stop_loss

        if should_update:
            logger.info(
                f"TRAILING | ${pos.stop_loss:.2f} -> ${trailing_sl:.2f} | PnL: {pnl_pct * 100:+.1f}%"
            )
            close_side = "sell" if pos.side == "buy" else "buy"
            old_sl_id = pos.sl_order_id

            # Place-before-cancel: new SL first, then cancel old
            # This ensures position is NEVER without SL protection
            # Get real exchange size for SL (must match actual position)
            real_size = await self._get_exchange_position_size(pos.size)
            new_sl_id = await self.order_executor.place_sl_order(
                close_side, real_size, trailing_sl
            )
            if new_sl_id:
                # Only cancel old after new is confirmed
                if old_sl_id:
                    await self.order_executor.cancel_order(old_sl_id)
                self._update_pos(pos, sl_order_id=new_sl_id, stop_loss=trailing_sl)
                trade_logger.info(f"TRAILING_UPDATE | New SL: ${trailing_sl:.2f}")
            else:
                logger.error("Trailing SL failed, keeping existing SL intact")

    async def _check_signal_reversal(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> bool:
        """Exit if an opposing signal is detected while in position.

        E.g., SHORT signal while LONG → close LONG and allow new SHORT entry.
        Only triggers after 3+ bars to avoid premature exits.
        """
        if not self.config.signal_reversal_exit:
            return False

        # Don't check too early — give the trade at least a few bars
        if pos.bars_in_trade < 3:
            return False

        try:
            analysis_df = self.data_fetcher.get_analysis_candles(
                min_bars=150,
                closed_only=True,
            )
            setup = self.signal_engine.analyze(analysis_df)
            if not setup:
                return False

            from .models import Signal

            # Check for opposing signal
            is_long = pos.side == "buy"
            is_short_signal = setup.signal == Signal.SHORT
            is_long_signal = setup.signal == Signal.LONG

            if (is_long and is_short_signal) or (not is_long and is_long_signal):
                reversal_type = "SHORT" if is_short_signal else "LONG"

                # Get ACTUAL size from exchange (don't trust internal pos.size)
                close_size = await self._get_exchange_position_size(pos.size)

                logger.warning(
                    f"SIGNAL REVERSAL | {pos.side.upper()} -> {reversal_type} | "
                    f"Bar {pos.bars_in_trade} | PnL: {pnl_pct * 100:+.1f}% | "
                    f"Size: {close_size} (exchange)"
                )
                return await self._close_position_market(
                    pos,
                    "REVERSAL",
                    curr_price,
                    size_override=close_size,
                )
        except Exception as e:
            logger.debug(f"Signal reversal check failed: {e}")

        return False

    # =========================================================================
    # EXIT ENHANCEMENTS (from Optuna optimizer)
    # =========================================================================
    async def _check_vol_dryup_exit(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> bool:
        """Exit if volume dries up while in profit (momentum dying)."""
        # Combo override → config fallback
        vol_active = (
            pos.combo_exit_vol_dryup
            if pos.combo_exit_vol_dryup is not None
            else self.config.exit_vol_dryup
        )
        if not vol_active:
            return False
        if pnl_pct <= 0:
            return False  # Only exit profitable positions

        try:
            df = self.data_fetcher.get_candle_df(min_bars=25, closed_only=True)
            if df is None or len(df) < 25:
                return False

            vol = df["volume"]
            lookback = (
                pos.combo_exit_vol_dryup_lookback
                if pos.combo_exit_vol_dryup_lookback is not None
                else 5
            )
            vol_ratio = (
                pos.combo_exit_vol_dryup_ratio
                if pos.combo_exit_vol_dryup_ratio is not None
                else self.config.exit_vol_dryup_ratio
            )
            recent_vol = vol.iloc[-lookback:].mean()
            avg_vol = vol.iloc[-20:].mean()

            if avg_vol > 0 and recent_vol < avg_vol * vol_ratio:
                logger.warning(
                    f"VOL_DRYUP EXIT | Recent vol: {recent_vol:.0f} < "
                    f"{vol_ratio:.0%} × Avg: {avg_vol:.0f}"
                )
                close_size = await self._get_exchange_position_size(pos.size)
                return await self._close_position_market(
                    pos,
                    "VOL_DRYUP",
                    curr_price,
                    size_override=close_size,
                )
        except Exception as e:
            logger.debug(f"Vol dryup check failed: {e}")

        return False

    async def _check_mom_fade_exit(
        self, pos: Position, curr_price: float, pnl_pct: float
    ) -> bool:
        """Exit if price stalls for too long (momentum fade)."""
        # Combo override → config fallback
        fade_active = (
            pos.combo_exit_mom_fade
            if pos.combo_exit_mom_fade is not None
            else self.config.exit_mom_fade
        )
        if not fade_active:
            return False
        min_bars = (
            pos.combo_exit_mom_fade_min_bars
            if pos.combo_exit_mom_fade_min_bars is not None
            else self.config.exit_mom_fade_min_bars
        )
        if pos.bars_in_trade < min_bars:
            return False

        try:
            df = self.data_fetcher.get_candle_df(min_bars=6, closed_only=True)
            if df is None or len(df) < 6:
                return False

            lookback = min(5, pos.bars_in_trade)
            price_ago = df["close"].iloc[-lookback - 1]
            if price_ago > 0:
                price_change = abs(curr_price - price_ago) / price_ago
                threshold = (
                    pos.combo_exit_mom_fade_threshold
                    if pos.combo_exit_mom_fade_threshold is not None
                    else self.config.exit_mom_fade_threshold
                )
                if price_change < threshold:
                    logger.warning(
                        f"MOM_FADE EXIT | Price change: {price_change:.4f} < "
                        f"threshold: {threshold}"
                    )
                    close_size = await self._get_exchange_position_size(pos.size)
                    return await self._close_position_market(
                        pos,
                        "MOM_FADE",
                        curr_price,
                        size_override=close_size,
                    )
        except Exception as e:
            logger.debug(f"Mom fade check failed: {e}")

        return False

    # =========================================================================
    # DRY-RUN & EXCHANGE CLOSE
    # =========================================================================
    async def _check_dry_sl_tp(self):
        """Dry-run: simulate SL/TP fills using candle high/low (wick simulation)."""
        pos = self.position_manager.position
        if pos is None:
            return

        df = self.data_fetcher.candles

        if df is not None and len(df) > 0:
            last_candle = df.iloc[-1]
            candle_high = float(last_candle["high"])
            candle_low = float(last_candle["low"])
        else:
            curr_price = self.data_fetcher.get_last_price()
            candle_high = curr_price
            candle_low = curr_price

        hit_sl = False
        hit_tp = False

        if pos.side == "buy":
            hit_sl = candle_low <= pos.stop_loss
            hit_tp = (not pos.execution_contract or pos.frozen_has_take_profit) and candle_high >= pos.take_profit
        else:
            hit_sl = candle_high >= pos.stop_loss
            hit_tp = (not pos.execution_contract or pos.frozen_has_take_profit) and candle_low <= pos.take_profit

        # SL takes priority when both hit (conservative)
        if hit_sl:
            await self.close_position_with_pnl(
                pos, pos.stop_loss, "DRY_SL", cancel_orders=False
            )
        elif hit_tp:
            await self.close_position_with_pnl(
                pos, pos.take_profit, "DRY_TP", cancel_orders=False
            )

    async def _handle_exchange_closed(self):
        """Handle position closed by exchange (SL/TP hit on Binance)."""
        pos = self.position_manager.position
        if pos is None:
            return

        # Cancel remaining orders — each independently (one may already be
        # filled), then reconcile the exchange order book before recording the
        # local trade as closed.
        cancel_errors: list[str] = []
        for order_id, label in [(pos.sl_order_id, "SL"), (pos.tp_order_id, "TP")]:
            if order_id:
                try:
                    await self.order_executor.cancel_order(order_id)
                except Exception as e:
                    cancel_errors.append(f"{label}: {e}")

        if cancel_errors and not self.config.dry_run:
            try:
                remaining = await self.exchange.fetch_open_orders(self.config.symbol)
            except Exception as exc:
                self._emit_event(
                    "safety_halt",
                    {
                        "symbol": self.config.symbol,
                        "reason": "exchange_close_order_reconciliation_failed",
                        "errors": cancel_errors,
                        "error": str(exc),
                    },
                )
                raise RuntimeError("SAFETY_HALT: exchange-close order reconciliation failed") from exc
            if remaining:
                self._emit_event(
                    "safety_halt",
                    {
                        "symbol": self.config.symbol,
                        "reason": "exchange_close_orders_remaining",
                        "errors": cancel_errors,
                        "open_order_count": len(remaining),
                    },
                )
                raise RuntimeError("SAFETY_HALT: orders remain after exchange close")

        await self._sync_balance()

        exit_price = await self._estimate_exchange_exit_price(pos)

        await self.close_position_with_pnl(
            pos, exit_price, "SL/TP", cancel_orders=False
        )

    # =========================================================================
    # PNL & CLOSE
    # =========================================================================
    def calculate_trade_pnl(self, pos: Position, exit_price: float) -> tuple:
        """Standardized PnL calculation including estimated commission.

        Returns (pnl_usdt, pnl_pct) where pnl_usdt includes estimated
        commission deduction for Binance accuracy.
        """
        numeric_values = {
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "size": pos.size,
            "leverage": self.config.leverage,
            "commission_rate": self.config.commission_rate,
        }
        parsed: dict[str, float] = {}
        for name, value in numeric_values.items():
            try:
                parsed[name] = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(f"invalid PnL input: {name}") from exc
            if not math.isfinite(parsed[name]):
                raise RuntimeError(f"invalid PnL input: {name}")
        if (
            parsed["entry_price"] <= 0
            or parsed["exit_price"] <= 0
            or parsed["size"] <= 0
            or parsed["leverage"] <= 0
            or parsed["commission_rate"] < 0
        ):
            raise RuntimeError("invalid non-positive PnL input")
        exit_price = parsed["exit_price"]

        if pos.side == "buy":
            price_change_pct = (exit_price - pos.entry_price) / pos.entry_price
        else:
            price_change_pct = (pos.entry_price - exit_price) / pos.entry_price

        notional = pos.size * pos.entry_price
        gross_pnl = notional * price_change_pct

        # Commission: taker fee on entry + exit (market/stop-market orders)
        # Binance futures taker = 0.04% (0.0004), can be lower with BNB discount
        taker_fee = self.config.commission_rate  # default 0.0004
        entry_commission = notional * taker_fee
        exit_commission = pos.size * exit_price * taker_fee
        total_commission = entry_commission + exit_commission

        pnl_usdt = gross_pnl - total_commission
        pnl_pct = pnl_usdt / (notional / self.config.leverage)  # % of margin

        return pnl_usdt, pnl_pct

    async def close_position_with_pnl(
        self,
        pos: Position,
        exit_price: float,
        exit_type: str,
        cancel_orders: bool = True,
        expected_exit_price: float | None = None,
    ) -> tuple:
        """Unified exit handler: cancel orders, calc PnL, update stats, record trade, notify."""
        # Cancel SL/TP orders
        cancel_errors: list[str] = []
        if cancel_orders:
            if pos.sl_order_id:
                try:
                    await self.order_executor.cancel_order(pos.sl_order_id)
                except Exception as e:
                    cancel_errors.append(f"SL cancel failed: {e}")
            if pos.tp_order_id:
                try:
                    await self.order_executor.cancel_order(pos.tp_order_id)
                except Exception as e:
                    cancel_errors.append(f"TP cancel failed: {e}")
            try:
                await self.order_executor.cancel_all_open_orders()
            except Exception as e:
                cancel_errors.append(f"cancel_all_open_orders failed: {e}")

            if cancel_errors and not self.config.dry_run:
                # A cancel error is benign only if a fresh exchange query
                # proves that no order remains for this symbol.  Otherwise a
                # closed local position could leave untracked exposure.
                try:
                    remaining = await self.exchange.fetch_open_orders(self.config.symbol)
                except Exception as exc:
                    self._emit_event(
                        "safety_halt",
                        {
                            "symbol": self.config.symbol,
                            "reason": "exit_order_cancel_reconciliation_failed",
                            "errors": cancel_errors,
                            "error": str(exc),
                        },
                    )
                    raise RuntimeError("SAFETY_HALT: exit order cancellation unresolved") from exc
                if remaining:
                    self._emit_event(
                        "safety_halt",
                        {
                            "symbol": self.config.symbol,
                            "reason": "exit_orders_remaining_after_cancel",
                            "errors": cancel_errors,
                            "open_order_count": len(remaining),
                        },
                    )
                    raise RuntimeError("SAFETY_HALT: open orders remain after exit")

        pnl_usdt, pnl_pct = self.calculate_trade_pnl(pos, exit_price)
        self.balance += pnl_usdt

        # Sync real balance from exchange for verification
        balance_before = self.balance
        try:
            synced_balance = await self._sync_balance()
            real_balance = (
                float(synced_balance) if synced_balance is not None else self.balance
            )
            self.balance = real_balance
            real_pnl = real_balance - (
                balance_before - pnl_usdt
            )  # real_balance - pre_trade_balance
            pnl_diff = real_pnl - pnl_usdt
            if abs(pnl_diff) > 0.01:
                logger.info(
                    f"PnL verification: calculated=${pnl_usdt:+.4f} vs exchange=${real_pnl:+.4f} "
                    f"(diff=${pnl_diff:+.4f})"
                )
        except Exception as e:
            real_balance = self.balance
            real_pnl = pnl_usdt
            logger.debug(f"Post-trade balance sync failed: {e}")
            if not self.config.dry_run:
                self._emit_event(
                    "safety_halt",
                    {
                        "symbol": self.config.symbol,
                        "reason": "post_close_balance_sync_failed",
                        "error": str(e),
                    },
                )
                raise RuntimeError("SAFETY_HALT: post-close balance reconciliation failed") from e

        # Update stats
        if pnl_usdt > 0:
            self.stats["wins"] += 1
        else:
            self.stats["losses"] += 1
        self.stats["total_pnl"] += pnl_usdt
        self.stats["trades"] += 1

        self.risk_engine.record_pnl(pnl_usdt)
        # Apply combo cooldown: if combo_cooldown_bars is set, reset bars_since_loss
        # to negative value so cooldown_bars bars must pass before next trade
        if pos.combo_cooldown is not None and pos.combo_cooldown > 0:
            self.risk_engine.bars_since_loss = -pos.combo_cooldown
        self.risk_engine.register_close_exposure(
            self.config.symbol,
            pos.side,
            pos.size * pos.entry_price,
            decrement_position=True,
        )
        # Update ATH with real exchange balance
        self.risk_engine.update_highest_balance(real_balance)

        entry_time_aware = (
            pos.entry_time.replace(tzinfo=timezone.utc)
            if pos.entry_time.tzinfo is None
            else pos.entry_time
        )
        duration_minutes = (
            datetime.now(timezone.utc) - entry_time_aware
        ).total_seconds() / 60

        sl_distance = abs(pos.entry_price - pos.stop_loss)
        rr_ratio = (
            abs(exit_price - pos.entry_price) / sl_distance if sl_distance > 0 else 0.0
        )

        trade_result = TradeResult(
            trade_id=self.trade_history.next_trade_id,
            side=pos.side,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size=pos.size,
            pnl_usdt=round(pnl_usdt, 4),
            pnl_pct=round(pnl_pct * 100, 2),
            exit_type=exit_type,
            duration_bars=pos.bars_in_trade,
            duration_minutes=round(duration_minutes, 1),
            entry_time=pos.entry_time.isoformat(),
            exit_time=datetime.now(timezone.utc).isoformat(),
            rr_ratio=round(rr_ratio, 2),
            leverage=self.config.leverage,
            balance_after=round(real_balance, 2),
        )
        self.trade_history.record_trade(trade_result)
        expected_exit = (
            float(expected_exit_price)
            if expected_exit_price is not None
            else float(exit_price)
        )
        exit_delta_bps = 0.0
        if expected_exit > 0:
            exit_delta_bps = (
                (float(exit_price) - expected_exit) / expected_exit
            ) * 10000.0
        self._emit_event(
            "exit_closed",
            {
                "symbol": self.config.symbol,
                "side": pos.side,
                "exit_type": exit_type,
                "entry_price": pos.entry_price,
                "expected_exit_price": expected_exit,
                "actual_exit_price": exit_price,
                "exit_delta_bps": round(exit_delta_bps, 4),
                "exit_price": exit_price,
                "size": pos.size,
                "pnl_usdt": round(pnl_usdt, 4),
                "pnl_pct": round(pnl_pct * 100, 2),
                "duration_bars": pos.bars_in_trade,
                "trade_id": trade_result.trade_id,
                "cancel_errors": cancel_errors,
            },
        )

        # 1. Console Log (visible in tmux)
        emoji = "✅" if pnl_usdt > 0 else "❌"
        logger.info(
            f"{emoji} TRADE CLOSED | {pos.side.upper()} | {exit_type} | "
            f"PnL: ${pnl_usdt:+.2f} ({pnl_pct * 100:+.1f}%) | "
            f"${pos.entry_price:.2f} -> ${exit_price:.2f} | "
            f"Balance: ${real_balance:.2f}"
        )

        # 2. Telegram Notification (robust)
        try:
            msg = self._build_exit_message(
                pos,
                exit_price,
                exit_type,
                pnl_usdt,
                pnl_pct,
                rr_ratio,
                duration_minutes,
            )
            # Append real balance info
            msg += f"\n💰 Balance: ${real_balance:.2f}"
            self._notify(msg, critical=True)
        except Exception as e:
            logger.error(f"Failed to send exit notification: {e}")

        # 3. File Log (detailed)
        trade_logger.info(
            f"{exit_type} | {pos.side.upper()} | "
            f"Entry ${pos.entry_price:.2f} -> Exit ${exit_price:.2f} | "
            f"PnL: {pnl_usdt:+.4f} ({pnl_pct * 100:+.1f}%) | "
            f"Bars: {pos.bars_in_trade} | R:R {rr_ratio:.1f} | "
            f"Bal: ${real_balance:.2f}"
        )

        self.position_manager.close_position()

        if cancel_errors:
            logger.warning(
                "Close completed with cancel warnings: %s",
                " | ".join(cancel_errors),
            )

        return pnl_usdt, pnl_pct

    def _build_exit_message(
        self,
        pos: Position,
        exit_price: float,
        exit_type: str,
        pnl_usdt: float,
        pnl_pct: float,
        rr_ratio: float,
        duration_minutes: float,
    ) -> str:
        """Build enhanced Telegram exit message with duration, R:R, daily stats."""
        win = pnl_usdt > 0
        emoji = "✅ WIN" if win else "❌ LOSS"
        mode_tag = "[DRY] " if self.config.dry_run else ""
        side_arrow = "📈 LONG" if pos.side == "buy" else "📉 SHORT"

        if duration_minutes < 60:
            duration_str = f"{duration_minutes:.0f} min"
        else:
            hours = int(duration_minutes // 60)
            mins = int(duration_minutes % 60)
            duration_str = f"{hours}h {mins}m"

        today = self.trade_history.get_today_stats()
        today_line = f"{today['wins']}W/{today['losses']}L | ${today['total_pnl']:+.2f}"

        pnl_emoji = "💰" if win else "💸"

        msg = (
            f"{emoji} <b>{mode_tag}{side_arrow} EXIT ({exit_type})</b>\n"
            f"{'─' * 24}\n"
            f"📊 Entry: ${pos.entry_price:.2f} → Exit: ${exit_price:.2f}\n"
            f"⏱ Duration: {pos.bars_in_trade} bars ({duration_str})\n"
            f"{pnl_emoji} PnL: {pnl_usdt:+.4f} USDT ({pnl_pct * 100:+.1f}%)\n"
            f"⚖️ R:R: {rr_ratio:.1f}:1\n"
            f"{'─' * 24}\n"
            f"📅 Today: {today_line}\n"
            f"💼 Balance: ${self.balance:.2f}"
        )
        return msg
