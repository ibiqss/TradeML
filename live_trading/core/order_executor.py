# -*- coding: utf-8 -*-
"""
Order executor: market, SL, TP orders with Binance + dry-run support.
Includes fill verification and slippage logging.
All methods are async for native ccxt.pro integration.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from .config import BotConfig, logger


class OrderExecutor:
    """Execute orders on Binance (supports dry-run mode).

    Features:
    - Market orders with 3x retry + exponential backoff
    - SL/TP orders with 2x retry
    - Fill verification + slippage logging
    - Non-retryable error classification (fail fast on bad params)
    - Native async (ccxt.pro) — no thread pool overhead
    """

    FILL_CHECK_DELAY = 0.5  # seconds to wait before checking fill
    MARKET_ORDER_RETRIES = 3
    SL_TP_RETRIES = 2

    # Errors that should NOT be retried (bad request, not transient)
    _NON_RETRYABLE = (
        "insufficient",
        "MIN_NOTIONAL",
        "INVALID",
        "precision",
        "ReduceOnly",
        "margin is insufficient",
        "Account has insufficient balance",
    )

    def __init__(self, exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self._dry_run_counter = 0

    def _next_dry_id(self) -> str:
        """Generate unique dry-run order ID."""
        import time as _time
        self._dry_run_counter += 1
        return f"DRY_{int(_time.time())}_{self._dry_run_counter}"

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        """Return True if the error is transient and worth retrying."""
        msg = str(error).lower()
        for keyword in OrderExecutor._NON_RETRYABLE:
            if keyword.lower() in msg:
                return False
        return True

    async def place_market_order(
        self, side: str, size: float, expected_price: float = 0.0
    ) -> Optional[dict]:
        """Place market order with retry + fill verification.

        Args:
            side: 'buy' or 'sell'
            size: order size
            expected_price: expected fill price for slippage calculation

        Returns:
            Order dict with 'id', 'average', 'status', and 'slippage_pct' keys.
        """
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            try:
                ticker = await self.exchange.fetch_ticker(self.config.symbol)
                price = ticker.get("last", 0)
            except Exception:
                price = 0
            logger.info(
                f"[DRY-RUN] Market {side.upper()} | Size: {size} | ~Price: {price:.2f}"
            )
            return {
                "id": fake_id,
                "average": price,
                "status": "closed",
                "dry_run": True,
                "slippage_pct": 0.0,
            }

        last_error: Optional[Exception] = None
        for attempt in range(self.MARKET_ORDER_RETRIES):
            try:
                logger.debug(
                    f"Market {side.upper()} attempt {attempt + 1}/{self.MARKET_ORDER_RETRIES} "
                    f"| Size: {size}"
                )
                order = await self.exchange.create_market_order(
                    symbol=self.config.symbol,
                    side=side,
                    amount=size,
                )

                # Verify fill price
                fill_price = await self._verify_fill(order, expected_price)
                order["verified_price"] = fill_price

                logger.info(f"Market order filled: {order['id']}")
                return order

            except Exception as e:
                last_error = e
                if not self._is_retryable(e):
                    logger.error(f"Market order non-retryable error: {e}")
                    break

                if attempt < self.MARKET_ORDER_RETRIES - 1:
                    wait = 0.5 * (2**attempt)  # 0.5s, 1s, 2s
                    logger.warning(
                        f"Market order attempt {attempt + 1} failed, "
                        f"retrying in {wait}s: {e}"
                    )
                    await asyncio.sleep(wait)

        logger.error(
            f"Market order FAILED after {self.MARKET_ORDER_RETRIES} attempts: {last_error}"
        )
        logger.error(f"Side={side}, Size={size}, Symbol={self.config.symbol}")
        return None

    async def _verify_fill(self, order: dict, expected_price: float) -> float:
        """Check actual fill price and log slippage.

        Returns verified fill price.
        """
        order_id = order.get("id")
        fill_price = float(order.get("average", 0) or 0)

        # If average is not in the response, try to fetch the order
        if fill_price <= 0 and order_id:
            try:
                await asyncio.sleep(self.FILL_CHECK_DELAY)
                fetched = await self.exchange.fetch_order(order_id, self.config.symbol)
                fill_price = float(fetched.get("average", 0) or 0)

                if fetched.get("status") != "closed":
                    logger.warning(
                        f"Order {order_id} status: {fetched.get('status')} "
                        f"(expected closed)"
                    )
            except Exception as e:
                logger.warning(f"Fill verification failed: {e}")

        # Calculate and log slippage
        if expected_price > 0 and fill_price > 0:
            slippage_pct = (
                abs(fill_price - expected_price) / expected_price * 100
            )
            order["slippage_pct"] = slippage_pct

            if slippage_pct > 0.05:  # > 5 bps
                logger.warning(
                    f"SLIPPAGE: {slippage_pct:.3f}% | "
                    f"Expected: {expected_price:.4f} | Fill: {fill_price:.4f}"
                )
            else:
                logger.debug(
                    f"Fill verified: {fill_price:.4f} "
                    f"(slippage: {slippage_pct:.3f}%)"
                )
        else:
            order["slippage_pct"] = 0.0

        return fill_price

    async def place_sl_order(
        self, close_side: str, size: float, stop_price: float
    ) -> Optional[str]:
        """Place stop-loss order with retry + verification."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(
                f"[DRY-RUN] SL {close_side.upper()} | Size: {size} "
                f"| Stop: ${stop_price:.2f}"
            )
            return fake_id

        last_error: Optional[Exception] = None
        for attempt in range(self.SL_TP_RETRIES):
            try:
                order = await self.exchange.create_order(
                    symbol=self.config.symbol,
                    type="STOP_MARKET",
                    side=close_side,
                    amount=size,
                    params={"stopPrice": stop_price, "reduceOnly": True},
                )
                order_id = order["id"]

                await asyncio.sleep(0.3)
                open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
                exists = any(str(o["id"]) == str(order_id) for o in open_orders)

                if exists:
                    logger.debug(
                        f"SL order placed + verified: {order_id} "
                        f"@ ${stop_price:.2f}"
                    )
                else:
                    logger.warning(
                        f"SL order {order_id} not found in open orders "
                        f"(may have filled)"
                    )
                return order_id

            except Exception as e:
                last_error = e
                if not self._is_retryable(e):
                    logger.error(f"SL order non-retryable error: {e}")
                    break

                if attempt < self.SL_TP_RETRIES - 1:
                    wait = 0.5 * (2**attempt)
                    logger.warning(
                        f"SL order attempt {attempt + 1} failed, "
                        f"retrying in {wait}s: {e}"
                    )
                    await asyncio.sleep(wait)

        logger.error(f"SL order FAILED after retries: {last_error}")
        return None

    async def place_tp_order(
        self, close_side: str, size: float, stop_price: float
    ) -> Optional[str]:
        """Place take-profit order with retry (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(
                f"[DRY-RUN] TP {close_side.upper()} | Size: {size} "
                f"| Stop: ${stop_price:.2f}"
            )
            return fake_id

        last_error: Optional[Exception] = None
        for attempt in range(self.SL_TP_RETRIES):
            try:
                order = await self.exchange.create_order(
                    symbol=self.config.symbol,
                    type="TAKE_PROFIT_MARKET",
                    side=close_side,
                    amount=size,
                    params={"stopPrice": stop_price, "reduceOnly": True},
                )
                order_id = order["id"]

                await asyncio.sleep(0.3)
                open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
                exists = any(str(o["id"]) == str(order_id) for o in open_orders)

                if exists:
                    logger.debug(
                        f"TP order placed + verified: {order_id} "
                        f"@ ${stop_price:.2f}"
                    )
                else:
                    logger.warning(
                        f"TP order {order_id} not found in open orders"
                    )
                return order_id

            except Exception as e:
                last_error = e
                if not self._is_retryable(e):
                    logger.warning(f"TP order non-retryable error: {e}")
                    break

                if attempt < self.SL_TP_RETRIES - 1:
                    wait = 0.5 * (2**attempt)
                    logger.warning(
                        f"TP order attempt {attempt + 1} failed, "
                        f"retrying in {wait}s: {e}"
                    )
                    await asyncio.sleep(wait)

        logger.warning(f"TP order failed after retries: {last_error}")
        return None

    async def cancel_order(self, order_id: str, retries: int = 3) -> bool:
        """Cancel order by ID with retry and verification (skip in dry-run)."""
        if self.config.dry_run:
            logger.info(f"[DRY-RUN] Cancel order: {order_id}")
            return True

        for attempt in range(retries):
            try:
                await self.exchange.cancel_order(order_id, self.config.symbol)
                await asyncio.sleep(0.3)

                open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
                still_exists = any(str(o['id']) == str(order_id) for o in open_orders)

                if not still_exists:
                    logger.debug(f"Order cancelled + verified: {order_id}")
                    return True
                else:
                    logger.warning(f"Order {order_id} still open after cancel, retrying...")

            except Exception as e:
                error_msg = str(e)
                if 'Unknown order' in error_msg or 'UNKNOWN_ORDER' in error_msg:
                    logger.debug(f"Order already closed: {order_id}")
                    return True

                if attempt < retries - 1:
                    wait_time = 0.5 * (2 ** attempt)
                    logger.warning(f"Cancel attempt {attempt+1} failed, retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.warning(f"Cancel failed after {retries} attempts for {order_id}: {e}")
                    return False
        return False

    async def cancel_all_open_orders(self) -> int:
        """Cancel ALL open orders for the symbol. Nuclear cleanup after position close."""
        if self.config.dry_run:
            logger.info("[DRY-RUN] Cancel all open orders")
            return 0

        try:
            open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
            if not open_orders:
                return 0

            cancelled = 0
            for order in open_orders:
                try:
                    await self.exchange.cancel_order(order["id"], self.config.symbol)
                    cancelled += 1
                    logger.info(f"Cancelled stale order: {order['id']} ({order.get('type', '?')} {order.get('side', '?')})")
                except Exception as e:
                    if "Unknown order" in str(e) or "UNKNOWN_ORDER" in str(e):
                        cancelled += 1  # Already gone
                    else:
                        logger.warning(f"Failed to cancel order {order['id']}: {e}")

            if cancelled > 0:
                logger.info(f"Cleaned up {cancelled} stale orders")
            return cancelled

        except Exception as e:
            logger.error(f"cancel_all_open_orders failed: {e}")
            return 0
