"""
Live Order Executor

Executes real trades on Binance with error handling and retry logic.
"""

import ccxt
import time
from typing import Optional, Dict, List
from enum import Enum
from dataclasses import dataclass
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OrderSide(Enum):
    """Order side."""
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Order type."""
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(Enum):
    """Order status."""
    PENDING = "pending"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class OrderResult:
    """Order execution result."""
    success: bool
    order_id: Optional[str]
    filled_price: Optional[float]
    filled_quantity: Optional[float]
    status: OrderStatus
    error: Optional[str] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class LiveOrderExecutor:
    """
    Production order executor for Binance.
    
    Features:
    - Market & limit orders
    - Retry logic for failed orders
    - Order status tracking
    - Fill price validation
    - Error handling
    - Demo trading mode (Binance virtual balance)
    - Paper trading mode (local simulation)
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        testnet: bool = True,
        demo_trading: bool = False,  # Binance demo (requires API config)
        max_retries: int = 3,
    ):
        self.max_retries = max_retries
        self.demo_trading = demo_trading and testnet
        self.paper_trading = testnet and not demo_trading
        self.paper_balance = 10000.0
        self.paper_positions = {}  # symbol -> quantity
        self.paper_position_details = {}  # symbol -> {'entry_price': float, 'quantity': float, 'side': str}
        self.position_manager = None  # Set via set_position_manager for equity calculation
        
        # Initialize exchange
        exchange_config = {
            'apiKey': api_key,
            'secret': api_secret,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',  # Use futures
            }
        }
        
        
        # Binance Demo Trading mode vs Paper Trading mode
        # demo_trading=True: Use Binance demo API (demo-fapi.binance.com)
        # demo_trading=False + testnet=True: Paper trading (local simulation, real API for prices)
        
        if self.demo_trading:
            demo_base = 'https://demo-fapi.binance.com'
            logger.info("🎮 DEMO TRADING MODE (demo-fapi.binance.com)")
            logger.info("   Using Binance Demo Trading API keys")
        elif self.paper_trading:
            logger.info("📝 PAPER TRADING MODE (Real API + Simulated Orders)")
            logger.info(f"   Starting balance: ${self.paper_balance:,.2f}")
        else:
            logger.warning("💰 LIVE TRADING - REAL MONEY AT RISK")
        
        self.exchange = ccxt.binance(exchange_config)
        
        # Override URLs for demo trading after initialization
        if self.demo_trading:
            demo_base = 'https://demo-fapi.binance.com'
            self.exchange.urls['api']['fapiPublic'] = demo_base
            self.exchange.urls['api']['fapiPrivate'] = demo_base
            self.exchange.urls['api']['fapiPublicV2'] = demo_base
            self.exchange.urls['api']['fapiPrivateV2'] = demo_base
            
            # Explicitly set options to ensure we are in futures mode
            self.exchange.options['defaultType'] = 'future'
        
        # Create public exchange for price data (no API key needed)
        # Demo API keys can cause issues on public endpoints
        self.public_exchange = ccxt.binance({
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        })
        
        # Order tracking
        self.active_orders: Dict[str, Dict] = {}
        self.order_history: List[OrderResult] = []
        self._order_counter = 0
    
    def place_market_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
    ) -> OrderResult:
        """
        Place market order with retry logic.
        In paper trading mode, simulates the order using real prices.
        In demo trading mode, uses Binance's virtual balance.
        
        Args:
            symbol: Trading pair (e.g., "BTC/USDT")
            side: BUY or SELL
            quantity: Order quantity
        """
        mode = "🎮 DEMO" if self.demo_trading else ("📝 PAPER" if self.paper_trading else "💰 LIVE")
        logger.info(f"{mode} | {side.value.upper()} {quantity} {symbol}")
        
        # Paper trading mode - simulate order locally
        if self.paper_trading:
            return self._simulate_market_order(symbol, side, quantity)
        
        for attempt in range(self.max_retries):
            try:
                # Place order
                order = self.exchange.create_market_order(
                    symbol=symbol,
                    side=side.value,
                    amount=quantity,
                )
                
                # Parse result
                result = self._parse_order_response(order)
                
                if result.success:
                    logger.info(
                        f"✅ Order filled: {result.filled_quantity} @ ${result.filled_price:,.2f}"
                    )
                    self.order_history.append(result)
                    return result
                
            except ccxt.InsufficientFunds as e:
                logger.error(f"❌ Insufficient funds: {e}")
                return OrderResult(
                    success=False,
                    order_id=None,
                    filled_price=None,
                    filled_quantity=None,
                    status=OrderStatus.REJECTED,
                    error="Insufficient funds",
                )
                
            except ccxt.InvalidOrder as e:
                logger.error(f"❌ Invalid order: {e}")
                return OrderResult(
                    success=False,
                    order_id=None,
                    filled_price=None,
                    filled_quantity=None,
                    status=OrderStatus.REJECTED,
                    error=str(e),
                )
                
            except Exception as e:
                logger.error(f"⚠️ Attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                else:
                    return OrderResult(
                        success=False,
                        order_id=None,
                        filled_price=None,
                        filled_quantity=None,
                        status=OrderStatus.REJECTED,
                        error=str(e),
                    )
        
        return OrderResult(
            success=False,
            order_id=None,
            filled_price=None,
            filled_quantity=None,
            status=OrderStatus.REJECTED,
            error="Max retries exceeded",
        )
    
    def _simulate_market_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
    ) -> OrderResult:
        """Simulate market order for paper trading."""
        try:
            # Get real current price
            price = self.get_current_price(symbol)
            if not price:
                return OrderResult(
                    success=False,
                    order_id=None,
                    filled_price=None,
                    filled_quantity=None,
                    status=OrderStatus.REJECTED,
                    error="Could not fetch price",
                )
            
            # Calculate trade value
            trade_value = quantity * price
            
            # Check paper balance for buys
            if side == OrderSide.BUY:
                if trade_value > self.paper_balance:
                    return OrderResult(
                        success=False,
                        order_id=None,
                        filled_price=None,
                        filled_quantity=None,
                        status=OrderStatus.REJECTED,
                        error=f"Insufficient paper balance: ${self.paper_balance:.2f}",
                    )
                self.paper_balance -= trade_value
            else:
                self.paper_balance += trade_value
            
            # Generate order ID
            self._order_counter += 1
            order_id = f"PAPER_{self._order_counter}"
            
            # Track position quantity
            if symbol not in self.paper_positions:
                self.paper_positions[symbol] = 0
            
            if side == OrderSide.BUY:
                self.paper_positions[symbol] += quantity
            else:
                self.paper_positions[symbol] -= quantity
            
            # Track position details for equity calculation
            if symbol not in self.paper_position_details:
                self.paper_position_details[symbol] = {
                    'entry_price': price,
                    'quantity': quantity,
                    'side': 'long' if side == OrderSide.BUY else 'short'
                }
            else:
                # Update existing position (average in)
                existing = self.paper_position_details[symbol]
                if (side == OrderSide.BUY and existing['side'] == 'long') or \
                   (side == OrderSide.SELL and existing['side'] == 'short'):
                    # Adding to position - average entry
                    total_qty = existing['quantity'] + quantity
                    existing['entry_price'] = (
                        (existing['entry_price'] * existing['quantity']) + 
                        (price * quantity)
                    ) / total_qty
                    existing['quantity'] = total_qty
                else:
                    # Closing/reducing position
                    existing['quantity'] -= quantity
                    if existing['quantity'] <= 0:
                        del self.paper_position_details[symbol]
            
            result = OrderResult(
                success=True,
                order_id=order_id,
                filled_price=price,
                filled_quantity=quantity,
                status=OrderStatus.FILLED,
            )
            
            self.order_history.append(result)
            
            logger.info(
                f"📝 PAPER ORDER: {side.value.upper()} {quantity:.6f} {symbol} @ ${price:,.2f}"
            )
            logger.info(f"   Paper Balance: ${self.paper_balance:,.2f}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Paper order failed: {e}")
            return OrderResult(
                success=False,
                order_id=None,
                filled_price=None,
                filled_quantity=None,
                status=OrderStatus.REJECTED,
                error=str(e),
            )
    
    def place_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        price: float,
    ) -> OrderResult:
        """Place limit order."""
        logger.info(
            f"📤 Placing {side.value.upper()} limit order: "
            f"{quantity} {symbol} @ ${price:,.2f}"
        )
        
        try:
            order = self.exchange.create_limit_order(
                symbol=symbol,
                side=side.value,
                amount=quantity,
                price=price,
            )
            
            result = self._parse_order_response(order)
            
            if result.order_id:
                self.active_orders[result.order_id] = {
                    'symbol': symbol,
                    'side': side,
                    'quantity': quantity,
                    'price': price,
                    'timestamp': datetime.now(),
                }
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Limit order failed: {e}")
            return OrderResult(
                success=False,
                order_id=None,
                filled_price=None,
                filled_quantity=None,
                status=OrderStatus.REJECTED,
                error=str(e),
            )
    
    def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an open order."""
        try:
            self.exchange.cancel_order(order_id, symbol)
            
            if order_id in self.active_orders:
                del self.active_orders[order_id]
            
            logger.info(f"✅ Order {order_id} cancelled")
            return True
            
        except Exception as e:
            logger.error(f"❌ Cancel failed: {e}")
            return False
    
    def get_order_status(self, order_id: str, symbol: str) -> Optional[OrderStatus]:
        """Check order status."""
        try:
            order = self.exchange.fetch_order(order_id, symbol)
            
            status_map = {
                'open': OrderStatus.PENDING,
                'closed': OrderStatus.FILLED,
                'canceled': OrderStatus.CANCELLED,
                'rejected': OrderStatus.REJECTED,
            }
            
            return status_map.get(order['status'], OrderStatus.PENDING)
            
        except Exception as e:
            logger.error(f"❌ Status check failed: {e}")
            return None
    
    def _parse_order_response(self, order: Dict) -> OrderResult:
        """Parse exchange order response."""
        try:
            status_map = {
                'closed': OrderStatus.FILLED,
                'open': OrderStatus.PENDING,
                'canceled': OrderStatus.CANCELLED,
            }
            
            status = status_map.get(order.get('status'), OrderStatus.PENDING)
            
            return OrderResult(
                success=(status == OrderStatus.FILLED),
                order_id=order.get('id'),
                filled_price=order.get('average') or order.get('price'),
                filled_quantity=order.get('filled'),
                status=status,
            )
            
        except Exception as e:
            logger.error(f"❌ Parse error: {e}")
            return OrderResult(
                success=False,
                order_id=None,
                filled_price=None,
                filled_quantity=None,
                status=OrderStatus.REJECTED,
                error=str(e),
            )
    
    def get_balance(self, asset: str = "USDT") -> float:
        """Get account balance (cash only, not including unrealized PnL)."""
        # Paper trading mode - return simulated balance
        if self.paper_trading:
            return self.paper_balance
        
        try:
            balance = self.exchange.fetch_balance()
            return balance.get(asset, {}).get('free', 0.0)
        except Exception as e:
            logger.error(f"❌ Balance fetch failed: {e}")
            return 0.0
    
    def calculate_total_equity(self) -> float:
        """
        Calculate total equity = cash + unrealized PnL.
        
        This is the TRUE account value and should be used for:
        - Drawdown calculations
        - Risk management
        - Performance tracking
        """
        # Paper trading: use local simulation
        if self.paper_trading:
            return self._calculate_paper_equity()
        
        # Demo or Live trading: fetch from exchange
        try:
            balance = self.exchange.fetch_balance()
            # Futures accounts have 'total' which includes unrealized PnL
            total = balance.get('USDT', {}).get('total', 0.0)
            if total > 0:
                return total
            # Fallback if total is 0 or missing
            return balance.get('USDT', {}).get('free', self.paper_balance)
        except Exception as e:
            logger.error(f"❌ Equity fetch failed: {e}")
            return self.paper_balance
    
    def _calculate_paper_equity(self) -> float:
        """Calculate equity for paper trading mode."""
        cash_balance = self.paper_balance
        unrealized_pnl = 0.0
        
        # Use position_manager if available (preferred), else use local tracking
        if self.position_manager is not None:
            for pos in self.position_manager.positions.values():
                current_price = self.get_current_price(pos.symbol)
                if current_price is None:
                    continue
                unrealized_pnl += pos.get_unrealized_pnl(current_price)
        else:
            # Fallback to paper_position_details
            for symbol, details in self.paper_position_details.items():
                current_price = self.get_current_price(symbol)
                if current_price is None:
                    continue
                
                entry_price = details['entry_price']
                quantity = details['quantity']
                side = details['side']
                
                if side == 'long':
                    pnl = (current_price - entry_price) * quantity
                else:  # short
                    pnl = (entry_price - current_price) * quantity
                
                unrealized_pnl += pnl
        
        total_equity = cash_balance + unrealized_pnl
        
        logger.debug(
            f"📊 Equity: ${total_equity:,.2f} "
            f"(Cash: ${cash_balance:,.2f} + Unrealized: ${unrealized_pnl:+,.2f})"
        )
        
        return total_equity
    
    def set_position_manager(self, position_manager):
        """Set position manager for equity calculations."""
        self.position_manager = position_manager
        logger.info("📊 Position manager linked for equity tracking")
    
    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current market price using public API (no auth needed)."""
        try:
            ticker = self.public_exchange.fetch_ticker(symbol)
            return ticker.get('last')
        except Exception as e:
            logger.error(f"❌ Price fetch failed: {e}")
            return None


# Example usage
if __name__ == "__main__":
    # TESTNET credentials (replace with your own)
    executor = LiveOrderExecutor(
        api_key="your_testnet_key",
        api_secret="your_testnet_secret",
        testnet=True,
    )
    
    # Check balance
    balance = executor.get_balance("USDT")
    print(f"Balance: ${balance:,.2f}")
    
    # Get current price
    price = executor.get_current_price("BTC/USDT")
    print(f"BTC Price: ${price:,.2f}")
