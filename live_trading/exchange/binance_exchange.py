"""
Binance Futures Exchange Implementation

Implements BaseExchange for Binance Futures trading.
"""

import ccxt
from typing import Dict, List, Optional
import logging

from .base_exchange import (
    BaseExchange,
    OrderSide,
    OrderType,
    OrderStatus,
    OrderResult,
    Position,
    Balance,
    ExchangeFactory,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BinanceExchange(BaseExchange):
    """
    Binance Futures exchange implementation.
    
    Uses CCXT for API communication.
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        testnet: bool = True,
    ):
        super().__init__(api_key, api_secret, testnet)
        self.name = "binance"
        self.exchange = None
        self._init_exchange()
    
    def _init_exchange(self):
        """Initialize CCXT exchange."""
        config = {
            'apiKey': self.api_key,
            'secret': self.api_secret,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
            }
        }
        
        if self.testnet:
            config['sandbox'] = True
            logger.info("🔧 Binance: Using TESTNET")
        else:
            logger.warning("💰 Binance: Using LIVE trading")
        
        self.exchange = ccxt.binance(config)
    
    def connect(self) -> bool:
        """Connect and verify credentials."""
        try:
            self.exchange.fetch_balance()
            logger.info("✅ Binance connected successfully")
            return True
        except Exception as e:
            logger.error(f"❌ Binance connection failed: {e}")
            return False
    
    def get_balance(self, asset: str = "USDT") -> Balance:
        """Get account balance."""
        try:
            balance = self.exchange.fetch_balance()
            asset_balance = balance.get(asset, {})
            
            return Balance(
                asset=asset,
                free=asset_balance.get('free', 0.0),
                locked=asset_balance.get('used', 0.0),
                total=asset_balance.get('total', 0.0),
            )
        except Exception as e:
            logger.error(f"❌ Balance fetch failed: {e}")
            return Balance(asset=asset, free=0, locked=0, total=0)
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get current position for a symbol."""
        try:
            positions = self.exchange.fetch_positions([symbol])
            
            for pos in positions:
                if pos['symbol'] == symbol and float(pos['contracts']) > 0:
                    side = 'long' if pos['side'] == 'long' else 'short'
                    
                    return Position(
                        symbol=symbol,
                        side=side,
                        quantity=float(pos['contracts']),
                        entry_price=float(pos['entryPrice']),
                        unrealized_pnl=float(pos['unrealizedPnl']),
                        leverage=int(pos['leverage']),
                        liquidation_price=float(pos['liquidationPrice']) if pos['liquidationPrice'] else None,
                    )
            
            return None
        except Exception as e:
            logger.error(f"❌ Position fetch failed: {e}")
            return None
    
    def get_all_positions(self) -> List[Position]:
        """Get all open positions."""
        try:
            positions = self.exchange.fetch_positions()
            result = []
            
            for pos in positions:
                if float(pos['contracts']) > 0:
                    side = 'long' if pos['side'] == 'long' else 'short'
                    
                    result.append(Position(
                        symbol=pos['symbol'],
                        side=side,
                        quantity=float(pos['contracts']),
                        entry_price=float(pos['entryPrice']),
                        unrealized_pnl=float(pos['unrealizedPnl']),
                        leverage=int(pos['leverage']),
                        liquidation_price=float(pos['liquidationPrice']) if pos['liquidationPrice'] else None,
                    ))
            
            return result
        except Exception as e:
            logger.error(f"❌ Positions fetch failed: {e}")
            return []
    
    def get_current_price(self, symbol: str) -> float:
        """Get current market price."""
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            return float(ticker['last'])
        except Exception as e:
            logger.error(f"❌ Price fetch failed: {e}")
            return 0.0
    
    def place_market_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
    ) -> OrderResult:
        """Place a market order."""
        try:
            order = self.exchange.create_market_order(
                symbol=symbol,
                side=side.value,
                amount=quantity,
            )
            
            return OrderResult(
                success=True,
                order_id=order['id'],
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.MARKET,
                quantity=quantity,
                filled_quantity=float(order.get('filled', 0)),
                price=None,
                filled_price=float(order.get('average', 0)) if order.get('average') else None,
                status=OrderStatus.FILLED,
                raw_response=order,
            )
        except Exception as e:
            logger.error(f"❌ Market order failed: {e}")
            return OrderResult(
                success=False,
                order_id=None,
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.MARKET,
                quantity=quantity,
                filled_quantity=0,
                price=None,
                filled_price=None,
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
        """Place a limit order."""
        try:
            order = self.exchange.create_limit_order(
                symbol=symbol,
                side=side.value,
                amount=quantity,
                price=price,
            )
            
            return OrderResult(
                success=True,
                order_id=order['id'],
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.LIMIT,
                quantity=quantity,
                filled_quantity=float(order.get('filled', 0)),
                price=price,
                filled_price=float(order.get('average', 0)) if order.get('average') else None,
                status=OrderStatus.OPEN,
                raw_response=order,
            )
        except Exception as e:
            logger.error(f"❌ Limit order failed: {e}")
            return OrderResult(
                success=False,
                order_id=None,
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.LIMIT,
                quantity=quantity,
                filled_quantity=0,
                price=price,
                filled_price=None,
                status=OrderStatus.REJECTED,
                error=str(e),
            )
    
    def place_stop_loss(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        stop_price: float,
    ) -> OrderResult:
        """Place a stop-loss order."""
        try:
            order = self.exchange.create_order(
                symbol=symbol,
                type='STOP_MARKET',
                side=side.value,
                amount=quantity,
                params={'stopPrice': stop_price},
            )
            
            return OrderResult(
                success=True,
                order_id=order['id'],
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.STOP_MARKET,
                quantity=quantity,
                filled_quantity=0,
                price=stop_price,
                filled_price=None,
                status=OrderStatus.OPEN,
                raw_response=order,
            )
        except Exception as e:
            logger.error(f"❌ Stop-loss order failed: {e}")
            return OrderResult(
                success=False,
                order_id=None,
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.STOP_MARKET,
                quantity=quantity,
                filled_quantity=0,
                price=stop_price,
                filled_price=None,
                status=OrderStatus.REJECTED,
                error=str(e),
            )
    
    def place_take_profit(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        take_profit_price: float,
    ) -> OrderResult:
        """Place a take-profit order."""
        try:
            order = self.exchange.create_order(
                symbol=symbol,
                type='TAKE_PROFIT_MARKET',
                side=side.value,
                amount=quantity,
                params={'stopPrice': take_profit_price},
            )
            
            return OrderResult(
                success=True,
                order_id=order['id'],
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.TAKE_PROFIT_MARKET,
                quantity=quantity,
                filled_quantity=0,
                price=take_profit_price,
                filled_price=None,
                status=OrderStatus.OPEN,
                raw_response=order,
            )
        except Exception as e:
            logger.error(f"❌ Take-profit order failed: {e}")
            return OrderResult(
                success=False,
                order_id=None,
                exchange=self.name,
                symbol=symbol,
                side=side,
                order_type=OrderType.TAKE_PROFIT_MARKET,
                quantity=quantity,
                filled_quantity=0,
                price=take_profit_price,
                filled_price=None,
                status=OrderStatus.REJECTED,
                error=str(e),
            )
    
    def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel an order."""
        try:
            self.exchange.cancel_order(order_id, symbol)
            logger.info(f"✅ Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Cancel order failed: {e}")
            return False
    
    def cancel_all_orders(self, symbol: str) -> bool:
        """Cancel all orders for a symbol."""
        try:
            self.exchange.cancel_all_orders(symbol)
            logger.info(f"✅ All orders cancelled: {symbol}")
            return True
        except Exception as e:
            logger.error(f"❌ Cancel all orders failed: {e}")
            return False
    
    def close_position(self, symbol: str) -> OrderResult:
        """Close entire position."""
        position = self.get_position(symbol)
        
        if not position:
            return OrderResult(
                success=False,
                order_id=None,
                exchange=self.name,
                symbol=symbol,
                side=OrderSide.SELL,
                order_type=OrderType.MARKET,
                quantity=0,
                filled_quantity=0,
                price=None,
                filled_price=None,
                status=OrderStatus.REJECTED,
                error="No position to close",
            )
        
        # Close by placing opposite order
        close_side = OrderSide.SELL if position.side == 'long' else OrderSide.BUY
        return self.place_market_order(symbol, close_side, position.quantity)
    
    def set_leverage(self, symbol: str, leverage: int) -> bool:
        """Set leverage for a symbol."""
        try:
            self.exchange.set_leverage(leverage, symbol)
            logger.info(f"✅ Leverage set: {symbol} = {leverage}x")
            return True
        except Exception as e:
            logger.error(f"❌ Set leverage failed: {e}")
            return False
    
    def get_funding_rate(self, symbol: str) -> float:
        """Get current funding rate."""
        try:
            funding = self.exchange.fetch_funding_rate(symbol)
            return float(funding.get('fundingRate', 0))
        except Exception as e:
            logger.error(f"❌ Funding rate fetch failed: {e}")
            return 0.0
    
    def get_order_book(self, symbol: str, depth: int = 10) -> Dict:
        """Get order book depth."""
        try:
            book = self.exchange.fetch_order_book(symbol, limit=depth)
            return {
                'bids': book['bids'][:depth],
                'asks': book['asks'][:depth],
                'spread': book['asks'][0][0] - book['bids'][0][0] if book['bids'] and book['asks'] else 0,
            }
        except Exception as e:
            logger.error(f"❌ Order book fetch failed: {e}")
            return {'bids': [], 'asks': [], 'spread': 0}


# Register with factory
ExchangeFactory.register("binance", BinanceExchange)
