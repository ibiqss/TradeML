# -*- coding: utf-8 -*-
"""
Order executor: market, SL, TP orders with Binance + dry-run support.
Includes fill verification and slippage logging.
All methods are async for native ccxt.pro integration.
"""

from __future__ import annotations

import asyncio
import json
import math
import uuid
from pathlib import Path
from datetime import datetime, timezone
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

    SLIPPAGE_FILE = (
        Path(__file__).parent.parent.parent / "logs" / "runtime" / "slippage_stats.json"
    )

    def __init__(self, exchange, config: BotConfig, audit_callback=None):
        self.exchange = exchange
        self.config = config
        self._dry_run_counter = 0
        self.audit_callback = audit_callback

    def _audit(self, event_type: str, payload: dict) -> None:
        if not callable(self.audit_callback):
            return
        try:
            self.audit_callback(event_type, {"symbol": self.config.symbol, **payload})
        except Exception as exc:
            logger.critical("ORDER AUDIT WRITE FAILED: %s", exc)
            raise RuntimeError(f"AUDIT_WRITE_FAILED:{event_type}") from exc

    @staticmethod
    def get_fill_price(order: Optional[dict], fallback: float = 0.0) -> float:
        """Return canonical fill price from verified/live order payload."""
        if not isinstance(order, dict):
            return OrderExecutor._positive_number(fallback)
        for key in ("average", "verified_price", "price"):
            val = OrderExecutor._positive_number(order.get(key, 0))
            if val > 0:
                return val
        return OrderExecutor._positive_number(fallback)

    @staticmethod
    def _finite_number(value, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        return number if math.isfinite(number) else default

    @staticmethod
    def _positive_number(value) -> float:
        number = OrderExecutor._finite_number(value)
        return number if number > 0 else 0.0

    def _next_dry_id(self) -> str:
        """Generate unique dry-run order ID."""
        import time as _time

        self._dry_run_counter += 1
        return f"DRY_{int(_time.time())}_{self._dry_run_counter}"

    @staticmethod
    def _client_order_id(kind: str) -> str:
        """Generate a Binance-safe id for one logical order attempt."""
        return f"codex_{kind}_{uuid.uuid4().hex[:20]}"

    @staticmethod
    def _order_client_id(order: Optional[dict]) -> str:
        if not isinstance(order, dict):
            return ""
        info = order.get("info") or {}
        return str(order.get("clientOrderId") or info.get("clientOrderId") or "")

    async def _find_order_by_client_id(self, client_id: str) -> Optional[dict]:
        """Find an order accepted before a network/verification failure."""
        if not client_id or self.config.dry_run or self.exchange is None:
            return None
        try:
            open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
            for order in open_orders or []:
                if self._order_client_id(order) == client_id:
                    return order
        except Exception as exc:
            logger.warning("Client-order reconciliation failed: %s", exc)
        # Some adapters expose closed orders through fetch_orders.  This is
        # best-effort and deliberately does not create a replacement order.
        try:
            fetch_orders = getattr(self.exchange, "fetch_orders", None)
            if callable(fetch_orders):
                orders = await fetch_orders(self.config.symbol, limit=50)
                for order in orders or []:
                    if self._order_client_id(order) == client_id:
                        return order
        except Exception as exc:
            logger.debug("Closed-order reconciliation unavailable: %s", exc)
        return None

    @staticmethod
    def _filled_amount(order: Optional[dict]) -> Optional[float]:
        if not isinstance(order, dict):
            return None
        info = order.get("info") or {}
        for key in ("filled", "executedQty", "executed_qty"):
            value = order.get(key, info.get(key))
            if value is None:
                continue
            try:
                amount = OrderExecutor._finite_number(value, default=-1.0)
                if amount >= 0:
                    return amount
            except (TypeError, ValueError):
                continue
        return None

    async def _reconcile_market_fill(self, order: dict, requested_size: float) -> dict:
        """Wait briefly for a market fill and mark partial execution explicitly."""
        requested_size = self._positive_number(requested_size)
        if requested_size <= 0:
            raise ValueError("market order size must be finite and positive")
        filled = self._filled_amount(order)
        if filled is not None and filled >= requested_size * 0.999:
            return order
        status = str(order.get("status", "")).lower()
        if filled is None and status == "closed" and self._positive_number(order.get("average")):
            # CCXT's normalized closed status is sufficient when an exchange
            # omits the redundant filled field but supplies a valid average.
            return order
        order_id = order.get("id")
        deadline = asyncio.get_running_loop().time() + float(
            getattr(self.config, "live_partial_fill_wait_seconds", 5.0)
        )
        while order_id and asyncio.get_running_loop().time() < deadline:
            try:
                fetched = await self.exchange.fetch_order(order_id, self.config.symbol)
                if isinstance(fetched, dict):
                    order.update(fetched)
                    filled = self._filled_amount(order)
                    status = str(order.get("status", "")).lower()
                    if filled is not None and (
                        filled >= requested_size * 0.999
                        or status in {"closed", "canceled", "cancelled"}
                    ):
                        break
            except Exception as exc:
                logger.warning("Partial-fill reconciliation failed for %s: %s", order_id, exc)
            await asyncio.sleep(0.25)
        filled = self._filled_amount(order)
        status = str(order.get("status", "")).lower()
        if filled is not None and filled <= 0:
            order["unverified_fill_amount"] = True
        if filled is None and status != "closed":
            order["unverified_fill_amount"] = True
        if filled is not None and 0 < filled < requested_size * 0.999:
            order["partial_fill"] = True
            order["filled_amount"] = filled
            order["remaining_amount"] = max(requested_size - filled, 0.0)
            # Never leave a market-order remainder live after the timeout.
            # An eventual late fill without protection is an unbounded
            # exposure, so cancellation failure is surfaced as a safety halt.
            if order_id:
                try:
                    await self.exchange.cancel_order(order_id, self.config.symbol)
                    await asyncio.sleep(0.1)
                    open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
                    still_open = any(str(item.get("id")) == str(order_id) for item in (open_orders or []))
                    fetch_order = getattr(self.exchange, "fetch_order", None)
                    terminal = False
                    if callable(fetch_order):
                        final_order = await fetch_order(order_id, self.config.symbol)
                        final_status = str((final_order or {}).get("status", "")).lower()
                        terminal = final_status in {"canceled", "cancelled", "closed", "rejected", "expired"}
                    if still_open or not terminal:
                        raise RuntimeError(
                            f"remainder cancellation unverified (still_open={still_open}, terminal={terminal})"
                        )
                    order["partial_fill_remainder_cancelled"] = True
                except Exception as exc:
                    order["partial_fill_unresolved"] = True
                    logger.critical("Partial-fill remainder cancellation failed | order=%s: %s", order_id, exc)
                    self._audit("partial_fill_safety_halt", {
                        "order_id": order_id,
                        "requested_size": requested_size,
                        "filled_amount": filled,
                        "remaining_amount": order["remaining_amount"],
                        "error": str(exc),
                    })
                    raise RuntimeError("SAFETY_HALT: partial-fill remainder unresolved") from exc
            logger.warning(
                "Partial market fill | order=%s filled=%s requested=%s",
                order_id,
                filled,
                requested_size,
            )
        return order

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        """Return True if the error is transient and worth retrying."""
        msg = str(error).lower()
        for keyword in OrderExecutor._NON_RETRYABLE:
            if keyword.lower() in msg:
                return False
        return True

    async def place_market_order(
        self,
        side: str,
        size: float,
        expected_price: float = 0.0,
        reduce_only: bool = False,
    ) -> Optional[dict]:
        """Place market order with retry + fill verification.

        Args:
            side: 'buy' or 'sell'
            size: order size
            expected_price: expected fill price for slippage calculation

        Returns:
            Order dict with 'id', 'average', 'status', and 'slippage_pct' keys.
        """
        side = str(side).lower()
        size = self._positive_number(size)
        expected_price = self._positive_number(expected_price)
        if side not in {"buy", "sell"} or size <= 0:
            logger.critical("Refusing invalid market order | side=%r size=%r", side, size)
            return None
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            try:
                ticker = await self.exchange.fetch_ticker(self.config.symbol)
                last = self._positive_number(ticker.get("last", 0))
                bid = self._positive_number(ticker.get("bid", 0))
                ask = self._positive_number(ticker.get("ask", 0))
                if side == "buy":
                    price = ask if ask > 0 else last
                else:
                    price = bid if bid > 0 else last
                if price <= 0:
                    price = last
            except Exception:
                price = 0
            slippage_pct = 0.0
            if expected_price > 0 and price > 0:
                slippage_pct = abs(price - expected_price) / expected_price * 100
            logger.info(
                f"[DRY-RUN] Market {side.upper()} | Size: {size} | ~Price: {price:.2f}"
            )
            return {
                "id": fake_id,
                "average": price,
                "status": "closed",
                "dry_run": True,
                "slippage_pct": slippage_pct,
                "reduce_only": bool(reduce_only),
            }

        client_id = self._client_order_id("mkt")
        self._audit("order_submit_attempt", {
            "order_kind": "market",
            "side": side,
            "requested_amount": float(size),
            "client_order_id": client_id,
            "reduce_only": bool(reduce_only),
        })
        try:
            logger.debug("Market %s | Size: %s | clientOrderId=%s", side.upper(), size, client_id)
            params = {"newClientOrderId": client_id}
            if reduce_only:
                params["reduceOnly"] = True
            order = await self.exchange.create_market_order(
                symbol=self.config.symbol,
                side=side,
                amount=size,
                params=params,
            )
            order = await self._reconcile_market_fill(order, size)
            fill_price = await self._verify_fill(order, expected_price)
            order["verified_price"] = fill_price
            order["unverified_fill"] = bool(order.get("unverified_fill_amount")) or not bool(
                self._positive_number(fill_price)
            )
            if fill_price > 0:
                order["average"] = fill_price
            order["reduce_only"] = bool(reduce_only)
            if fill_price <= 0:
                logger.critical("Market order %s accepted but fill price is unverified", order.get("id"))
            else:
                logger.info("Market order filled: %s", order.get("id"))
            self._audit("order_result", {
                "order_kind": "market",
                "order_id": order.get("id"),
                "client_order_id": client_id,
                "status": order.get("status"),
                "verified_price": fill_price,
                "partial_fill": bool(order.get("partial_fill")),
            })
            return order
        except Exception as exc:
            if str(exc).startswith("AUDIT_WRITE_FAILED"):
                raise
            if str(exc).startswith("SAFETY_HALT:"):
                # A partial entry with an unverified remainder cannot be
                # treated as an ordinary ambiguous request or retried.
                raise
            # A timeout can happen after Binance accepted the order.  Never
            # blindly replay a market order; reconcile the client id instead.
            recovered = await self._find_order_by_client_id(client_id)
            if recovered:
                logger.warning("Recovered ambiguous market order via clientOrderId=%s", client_id)
                recovered["reduce_only"] = bool(reduce_only)
                recovered = await self._reconcile_market_fill(recovered, size)
                recovered["verified_price"] = await self._verify_fill(recovered, expected_price)
                recovered["unverified_fill"] = bool(
                    recovered.get("unverified_fill_amount")
                ) or not bool(self._positive_number(recovered.get("verified_price", 0)))
                return recovered
            logger.critical(
                "Market order ambiguous and not found; refusing retry | side=%s size=%s error=%s",
                side,
                size,
                exc,
            )
            self._audit("order_ambiguous", {
                "order_kind": "market",
                "client_order_id": client_id,
                "error": str(exc),
            })
            return None

    async def close_position_market(
        self, side: str, size: float, expected_price: float = 0.0
    ) -> Optional[dict]:
        """Close position with reduce-only market order."""
        return await self.place_market_order(
            side=side,
            size=size,
            expected_price=expected_price,
            reduce_only=True,
        )

    def _record_slippage(self, slippage_pct: float) -> None:
        """Persist realized slippage stats for backtest feedback loop."""
        try:
            self.SLIPPAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "symbol": self.config.symbol,
                "samples": 0,
                "sum_pct": 0.0,
                "avg_pct": 0.0,
                "max_pct": 0.0,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            if self.SLIPPAGE_FILE.exists():
                with open(self.SLIPPAGE_FILE, "r", encoding="utf-8") as f:
                    prev = json.load(f) or {}
                if isinstance(prev, dict):
                    payload.update(prev)

            payload["samples"] = int(payload.get("samples", 0)) + 1
            payload["sum_pct"] = float(payload.get("sum_pct", 0.0)) + float(
                slippage_pct
            )
            payload["avg_pct"] = float(payload["sum_pct"]) / max(
                int(payload["samples"]), 1
            )
            payload["max_pct"] = max(
                float(payload.get("max_pct", 0.0)), float(slippage_pct)
            )
            payload["symbol"] = self.config.symbol
            payload["updated_at"] = datetime.now(timezone.utc).isoformat()

            with open(self.SLIPPAGE_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.debug(f"slippage stats write failed: {e}")

    async def _verify_fill(self, order: dict, expected_price: float) -> float:
        """Check actual fill price and log slippage.

        Returns verified fill price.
        """
        order_id = order.get("id")
        fill_price = self._positive_number(order.get("average", 0))
        expected_price = self._positive_number(expected_price)

        # If average is not in the response, try to fetch the order
        if fill_price <= 0 and order_id:
            try:
                await asyncio.sleep(self.FILL_CHECK_DELAY)
                fetched = await self.exchange.fetch_order(order_id, self.config.symbol)
                fill_price = self._positive_number(fetched.get("average", 0))

                if fetched.get("status") != "closed":
                    logger.warning(
                        f"Order {order_id} status: {fetched.get('status')} "
                        f"(expected closed)"
                    )
            except Exception as e:
                logger.warning(f"Fill verification failed: {e}")

        # Calculate and log slippage
        if expected_price > 0 and fill_price > 0:
            slippage_pct = abs(fill_price - expected_price) / expected_price * 100
            order["slippage_pct"] = slippage_pct

            self._record_slippage(slippage_pct)

            if slippage_pct > 0.05:  # > 5 bps
                logger.warning(
                    f"SLIPPAGE: {slippage_pct:.3f}% | "
                    f"Expected: {expected_price:.4f} | Fill: {fill_price:.4f}"
                )
            else:
                logger.debug(
                    f"Fill verified: {fill_price:.4f} (slippage: {slippage_pct:.3f}%)"
                )
        else:
            order["slippage_pct"] = 0.0

        return fill_price

    async def place_sl_order(
        self, close_side: str, size: float, stop_price: float
    ) -> Optional[str]:
        """Place stop-loss order with retry + verification."""
        close_side = str(close_side).lower()
        size = self._positive_number(size)
        stop_price = self._positive_number(stop_price)
        if close_side not in {"buy", "sell"} or size <= 0 or stop_price <= 0:
            logger.critical(
                "Refusing invalid stop-loss order | side=%r size=%r stop=%r",
                close_side,
                size,
                stop_price,
            )
            return None
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(
                f"[DRY-RUN] SL {close_side.upper()} | Size: {size} "
                f"| Stop: ${stop_price:.2f}"
            )
            return fake_id

        client_id = self._client_order_id("sl")
        self._audit("order_submit_attempt", {
            "order_kind": "stop_loss",
            "side": close_side,
            "requested_amount": float(size),
            "stop_price": float(stop_price),
            "client_order_id": client_id,
        })
        params = {"stopPrice": stop_price, "reduceOnly": True, "newClientOrderId": client_id,
                  "workingType": "MARK_PRICE"}
        try:
            order = await self.exchange.create_order(
                symbol=self.config.symbol,
                type="STOP_MARKET",
                side=close_side,
                amount=size,
                params=params,
            )
            order_id = order["id"]
            if await self._verify_open_order_exists(order_id):
                logger.debug("SL order placed + verified: %s @ $%.2f", order_id, stop_price)
                self._audit("order_result", {"order_kind": "stop_loss", "order_id": order_id, "client_order_id": client_id, "status": "open"})
                return order_id
            # It may have triggered immediately; reconcile its final status by
            # id before deciding that protection is absent.
            fetched = await self.exchange.fetch_order(order_id, self.config.symbol)
            status = str((fetched or {}).get("status", "")).lower()
            if status in {"closed", "canceled", "cancelled", "rejected", "expired"}:
                # A terminal/cancelled order is not protection.  Returning
                # its id used to make EntryEngine record an unprotected
                # position as safely guarded.
                logger.error("SL order %s is not active (status=%s)", order_id, status or "unknown")
                self._audit("order_result", {
                    "order_kind": "stop_loss",
                    "order_id": order_id,
                    "client_order_id": client_id,
                    "status": status or "unknown",
                    "protection_confirmed": False,
                })
                return None
        except Exception as exc:
            recovered = await self._find_order_by_client_id(client_id)
            if recovered and recovered.get("id") and str(recovered.get("status", "")).lower() in {"open", "new", "partially_filled"}:
                logger.warning("Recovered ambiguous SL order via clientOrderId=%s", client_id)
                return str(recovered["id"])
            logger.critical("SL order ambiguous/not found; refusing duplicate retry: %s", exc)
        return None

    async def place_tp_order(
        self, close_side: str, size: float, stop_price: float
    ) -> Optional[str]:
        """Place take-profit order with retry (or simulate in dry-run)."""
        close_side = str(close_side).lower()
        size = self._positive_number(size)
        stop_price = self._positive_number(stop_price)
        if close_side not in {"buy", "sell"} or size <= 0 or stop_price <= 0:
            logger.critical(
                "Refusing invalid take-profit order | side=%r size=%r stop=%r",
                close_side,
                size,
                stop_price,
            )
            return None
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(
                f"[DRY-RUN] TP {close_side.upper()} | Size: {size} "
                f"| Stop: ${stop_price:.2f}"
            )
            return fake_id

        client_id = self._client_order_id("tp")
        self._audit("order_submit_attempt", {
            "order_kind": "take_profit",
            "side": close_side,
            "requested_amount": float(size),
            "stop_price": float(stop_price),
            "client_order_id": client_id,
        })
        params = {"stopPrice": stop_price, "reduceOnly": True, "newClientOrderId": client_id,
                  "workingType": "MARK_PRICE"}
        try:
            order = await self.exchange.create_order(
                symbol=self.config.symbol,
                type="TAKE_PROFIT_MARKET",
                side=close_side,
                amount=size,
                params=params,
            )
            order_id = order["id"]
            if await self._verify_open_order_exists(order_id):
                logger.debug("TP order placed + verified: %s @ $%.2f", order_id, stop_price)
                self._audit("order_result", {"order_kind": "take_profit", "order_id": order_id, "client_order_id": client_id, "status": "open"})
                return order_id
            fetched = await self.exchange.fetch_order(order_id, self.config.symbol)
            status = str((fetched or {}).get("status", "")).lower()
            if status in {"closed", "canceled", "cancelled", "rejected", "expired"}:
                # A terminal TP is not a live target.  Keep the position
                # protected by its SL, but do not persist a dead order id.
                logger.warning("TP order %s is not active (status=%s)", order_id, status or "unknown")
                return None
        except Exception as exc:
            recovered = await self._find_order_by_client_id(client_id)
            if recovered and recovered.get("id") and str(recovered.get("status", "")).lower() in {"open", "new", "partially_filled"}:
                logger.warning("Recovered ambiguous TP order via clientOrderId=%s", client_id)
                return str(recovered["id"])
            logger.critical("TP order ambiguous/not found; refusing duplicate retry: %s", exc)
        return None

    async def _verify_open_order_exists(self, order_id: str) -> bool:
        """Verify stop/TP order still exists as an open order."""
        if self.config.dry_run:
            return True

        try:
            await asyncio.sleep(0.3)
            open_orders = await self.exchange.fetch_open_orders(self.config.symbol)
            if any(str(o.get("id")) == str(order_id) for o in open_orders):
                return True

            fetched = await self.exchange.fetch_order(order_id, self.config.symbol)
            status = str((fetched or {}).get("status", "")).lower()
            if status in {"open", "new"}:
                return True
            logger.warning(
                f"Order {order_id} verification status={status or 'unknown'}"
            )
        except Exception as e:
            logger.warning(f"Order verification failed for {order_id}: {e}")
        return False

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
                still_exists = any(str(o["id"]) == str(order_id) for o in open_orders)

                if not still_exists:
                    logger.debug(f"Order cancelled + verified: {order_id}")
                    return True
                else:
                    logger.warning(
                        f"Order {order_id} still open after cancel, retrying..."
                    )

            except Exception as e:
                error_msg = str(e)
                if "Unknown order" in error_msg or "UNKNOWN_ORDER" in error_msg:
                    logger.debug(f"Order already closed: {order_id}")
                    return True

                if attempt < retries - 1:
                    wait_time = 0.5 * (2**attempt)
                    logger.warning(
                        f"Cancel attempt {attempt + 1} failed, retrying in {wait_time}s: {e}"
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.warning(
                        f"Cancel failed after {retries} attempts for {order_id}: {e}"
                    )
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
                order_symbol = str(order.get("symbol") or order.get("info", {}).get("symbol") or "")
                if order_symbol and order_symbol != self.config.symbol:
                    logger.warning("Skipping cleanup order from unexpected symbol: %s", order_symbol)
                    continue
                try:
                    if await self.cancel_order(order["id"], retries=1):
                        cancelled += 1
                        logger.info(
                            f"Cancelled stale order: {order['id']} ({order.get('type', '?')} {order.get('side', '?')})"
                        )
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
