# -*- coding: utf-8 -*-
"""
Order executor: market, SL, TP orders with Binance + dry-run support.
"""
import time as _time
from typing import Optional

import ccxt

from .config import BotConfig, logger


class OrderExecutor:
    """Execute orders on Binance (supports dry-run mode)."""
    
    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self._dry_run_counter = 0
    
    def _next_dry_id(self) -> str:
        """Generate unique dry-run order ID."""
        self._dry_run_counter += 1
        return f"DRY_{int(_time.time())}_{self._dry_run_counter}"
    
    def place_market_order(self, side: str, size: float) -> Optional[dict]:
        """Place market order (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            try:
                ticker = self.exchange.fetch_ticker(self.config.symbol)
                price = ticker.get('last', 0)
            except Exception:
                price = 0
            logger.info(f"[DRY-RUN] Market {side.upper()} | Size: {size} | ~Price: {price:.2f}")
            return {'id': fake_id, 'average': price, 'status': 'closed', 'dry_run': True}
        try:
            logger.info(f"Attempting {side} order for {size} units")
            order = self.exchange.create_market_order(
                symbol=self.config.symbol,
                side=side,
                amount=size
            )
            logger.info(f"Market order filled: {order['id']}")
            return order
        except Exception as e:
            logger.error(f"Market order failed: {e}")
            logger.error(f"Side={side}, Size={size}, Symbol={self.config.symbol}")
            return None
    
    def place_sl_order(self, close_side: str, size: float, stop_price: float) -> Optional[str]:
        """Place stop-loss order with verification (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(f"[DRY-RUN] SL {close_side.upper()} | Size: {size} | Stop: ${stop_price:.2f}")
            return fake_id
        import time
        try:
            order = self.exchange.create_order(
                symbol=self.config.symbol,
                type='STOP_MARKET',
                side=close_side,
                amount=size,
                params={'stopPrice': stop_price, 'reduceOnly': True}
            )
            order_id = order['id']
            
            time.sleep(0.3)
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
        import time
        try:
            order = self.exchange.create_order(
                symbol=self.config.symbol,
                type='TAKE_PROFIT_MARKET',
                side=close_side,
                amount=size,
                params={'stopPrice': stop_price, 'reduceOnly': True}
            )
            order_id = order['id']
            
            time.sleep(0.3)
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
        import time
        
        for attempt in range(retries):
            try:
                self.exchange.cancel_order(order_id, self.config.symbol)
                time.sleep(0.3)
                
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
                    time.sleep(wait_time)
                else:
                    logger.warning(f"Cancel failed after {retries} attempts for {order_id}: {e}")
                    return False
        return False
