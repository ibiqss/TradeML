# -*- coding: utf-8 -*-
"""
Order executor: market, SL, TP orders with Binance + dry-run support.
Includes fill verification and slippage logging.
"""
from __future__ import annotations

import time as _time
from typing import Optional

import ccxt

from .config import BotConfig, logger


class OrderExecutor:
    """Execute orders on Binance (supports dry-run mode)."""
    
    FILL_CHECK_DELAY = 0.5  # seconds to wait before checking fill
    
    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self._dry_run_counter = 0
    
    def _next_dry_id(self) -> str:
        """Generate unique dry-run order ID."""
        self._dry_run_counter += 1
        return f"DRY_{int(_time.time())}_{self._dry_run_counter}"
    
    def place_market_order(self, side: str, size: float, expected_price: float = 0.0) -> Optional[dict]:
        """Place market order with fill verification.
        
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
                ticker = self.exchange.fetch_ticker(self.config.symbol)
                price = ticker.get('last', 0)
            except Exception:
                price = 0
            logger.info(f"[DRY-RUN] Market {side.upper()} | Size: {size} | ~Price: {price:.2f}")
            return {'id': fake_id, 'average': price, 'status': 'closed', 'dry_run': True, 'slippage_pct': 0.0}
        
        try:
            logger.info(f"Attempting {side} order for {size} units")
            order = self.exchange.create_market_order(
                symbol=self.config.symbol,
                side=side,
                amount=size
            )
            
            # Verify fill price
            fill_price = self._verify_fill(order, expected_price)
            order['verified_price'] = fill_price
            
            logger.info(f"Market order filled: {order['id']}")
            return order
            
        except Exception as e:
            logger.error(f"Market order failed: {e}")
            logger.error(f"Side={side}, Size={size}, Symbol={self.config.symbol}")
            return None
    
    def _verify_fill(self, order: dict, expected_price: float) -> float:
        """Check actual fill price and log slippage.
        
        Returns verified fill price.
        """
        order_id = order.get('id')
        fill_price = float(order.get('average', 0) or 0)
        
        # If average is not in the response, try to fetch the order
        if fill_price <= 0 and order_id:
            try:
                _time.sleep(self.FILL_CHECK_DELAY)
                fetched = self.exchange.fetch_order(order_id, self.config.symbol)
                fill_price = float(fetched.get('average', 0) or 0)
                
                if fetched.get('status') != 'closed':
                    logger.warning(f"Order {order_id} status: {fetched.get('status')} (expected closed)")
            except Exception as e:
                logger.warning(f"Fill verification failed: {e}")
        
        # Calculate and log slippage
        if expected_price > 0 and fill_price > 0:
            slippage_pct = abs(fill_price - expected_price) / expected_price * 100
            order['slippage_pct'] = slippage_pct
            
            if slippage_pct > 0.05:  # > 5 bps
                logger.warning(
                    f"SLIPPAGE: {slippage_pct:.3f}% | "
                    f"Expected: {expected_price:.4f} | Fill: {fill_price:.4f}"
                )
            else:
                logger.info(f"Fill verified: {fill_price:.4f} (slippage: {slippage_pct:.3f}%)")
        else:
            order['slippage_pct'] = 0.0
        
        return fill_price
    
    def place_sl_order(self, close_side: str, size: float, stop_price: float) -> Optional[str]:
        """Place stop-loss order with verification (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(f"[DRY-RUN] SL {close_side.upper()} | Size: {size} | Stop: ${stop_price:.2f}")
            return fake_id
        
        try:
            order = self.exchange.create_order(
                symbol=self.config.symbol,
                type='STOP_MARKET',
                side=close_side,
                amount=size,
                params={'stopPrice': stop_price, 'reduceOnly': True}
            )
            order_id = order['id']
            
            _time.sleep(0.3)
            open_orders = self.exchange.fetch_open_orders(self.config.symbol)
            exists = any(o['id'] == order_id for o in open_orders)
            
            if exists:
                logger.info(f"SL order placed + verified: {order_id} @ ${stop_price:.2f}")
            else:
                logger.warning(f"SL order {order_id} not found in open orders (may have filled)")
            return order_id
        except Exception as e:
            logger.error(f"SL order failed: {e}")
            return None
    
    def place_tp_order(self, close_side: str, size: float, stop_price: float) -> Optional[str]:
        """Place take-profit order (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(f"[DRY-RUN] TP {close_side.upper()} | Size: {size} | Stop: ${stop_price:.2f}")
            return fake_id
        
        try:
            order = self.exchange.create_order(
                symbol=self.config.symbol,
                type='TAKE_PROFIT_MARKET',
                side=close_side,
                amount=size,
                params={'stopPrice': stop_price, 'reduceOnly': True}
            )
            order_id = order['id']
            
            _time.sleep(0.3)
            open_orders = self.exchange.fetch_open_orders(self.config.symbol)
            exists = any(o['id'] == order_id for o in open_orders)
            
            if exists:
                logger.info(f"TP order placed + verified: {order_id} @ ${stop_price:.2f}")
            else:
                logger.warning(f"TP order {order_id} not found in open orders")
            return order_id
        except Exception as e:
            logger.warning(f"TP order failed: {e}")
            return None
    
    def cancel_order(self, order_id: str, retries: int = 3) -> bool:
        """Cancel order by ID with retry and verification (skip in dry-run)."""
        if self.config.dry_run:
            logger.info(f"[DRY-RUN] Cancel order: {order_id}")
            return True
        
        for attempt in range(retries):
            try:
                self.exchange.cancel_order(order_id, self.config.symbol)
                _time.sleep(0.3)
                
                open_orders = self.exchange.fetch_open_orders(self.config.symbol)
                still_exists = any(o['id'] == order_id for o in open_orders)
                
                if not still_exists:
                    logger.info(f"Order cancelled + verified: {order_id}")
                    return True
                else:
                    logger.warning(f"Order {order_id} still open after cancel, retrying...")
                    
            except Exception as e:
                error_msg = str(e)
                if 'Unknown order' in error_msg or 'UNKNOWN_ORDER' in error_msg:
                    logger.info(f"Order already closed: {order_id}")
                    return True
                    
                if attempt < retries - 1:
                    wait_time = 0.5 * (2 ** attempt)
                    logger.warning(f"Cancel attempt {attempt+1} failed, retrying in {wait_time}s: {e}")
                    _time.sleep(wait_time)
                else:
                    logger.warning(f"Cancel failed after {retries} attempts for {order_id}: {e}")
                    return False
        return False
