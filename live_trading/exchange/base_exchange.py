"""
Multi-Exchange Support

Abstract base class and factory pattern for multiple exchange support.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP_MARKET = "stop_market"
    TAKE_PROFIT_MARKET = "take_profit_market"


class OrderStatus(Enum):
    PENDING = "pending"
    OPEN = "open"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class OrderResult:
    """Standardized order result across exchanges."""
    success: bool
    order_id: Optional[str]
    exchange: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    filled_quantity: float
    price: Optional[float]
    filled_price: Optional[float]
    status: OrderStatus
    error: Optional[str] = None
    raw_response: Optional[Dict] = None


@dataclass
class Position:
    """Standardized position across exchanges."""
    symbol: str
    side: str  # 'long' or 'short'
    quantity: float
    entry_price: float
    unrealized_pnl: float
    leverage: int
    liquidation_price: Optional[float] = None


@dataclass
class Balance:
    """Standardized balance across exchanges."""
    asset: str
    free: float
    locked: float
    total: float


class BaseExchange(ABC):
    """
    Abstract base class for exchange implementations.
    
    All exchange-specific logic should be in subclasses.
    This provides a unified interface for the trading bot.
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        testnet: bool = True,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self.name = "base"
    
    @abstractmethod
    def connect(self) -> bool:
        """Connect to exchange and verify credentials."""
        pass
    
    @abstractmethod
    def get_balance(self, asset: str = "USDT") -> Balance:
        """Get account balance for an asset."""
        pass
    
    @abstractmethod
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get current position for a symbol."""
        pass
    
    @abstractmethod
    def get_all_positions(self) -> List[Position]:
        """Get all open positions."""
        pass
    
    @abstractmethod
    def get_current_price(self, symbol: str) -> float:
        """Get current market price."""
        pass
    
    @abstractmethod
    def place_market_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
    ) -> OrderResult:
        """Place a market order."""
        pass
    
    @abstractmethod
    def place_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        price: float,
    ) -> OrderResult:
        """Place a limit order."""
        pass
    
    @abstractmethod
    def place_stop_loss(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        stop_price: float,
    ) -> OrderResult:
        """Place a stop-loss order."""
        pass
    
    @abstractmethod
    def place_take_profit(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        take_profit_price: float,
    ) -> OrderResult:
        """Place a take-profit order."""
        pass
    
    @abstractmethod
    def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel an order."""
        pass
    
    @abstractmethod
    def cancel_all_orders(self, symbol: str) -> bool:
        """Cancel all orders for a symbol."""
        pass
    
    @abstractmethod
    def close_position(self, symbol: str) -> OrderResult:
        """Close entire position for a symbol."""
        pass
    
    @abstractmethod
    def set_leverage(self, symbol: str, leverage: int) -> bool:
        """Set leverage for a symbol."""
        pass
    
    @abstractmethod
    def get_funding_rate(self, symbol: str) -> float:
        """Get current funding rate."""
        pass
    
    @abstractmethod
    def get_order_book(self, symbol: str, depth: int = 10) -> Dict:
        """Get order book depth."""
        pass
    
    # Common helper methods
    
    def format_symbol(self, symbol: str) -> str:
        """
        Format symbol for this exchange.
        Override in subclass if needed.
        """
        return symbol.upper().replace("/", "")
    
    def calculate_position_value(self, position: Position) -> float:
        """Calculate position value in quote currency."""
        return position.quantity * position.entry_price
    
    def calculate_total_equity(self, base_asset: str = "USDT") -> float:
        """Calculate total equity including unrealized PnL."""
        balance = self.get_balance(base_asset)
        positions = self.get_all_positions()
        
        total_unrealized = sum(p.unrealized_pnl for p in positions)
        return balance.total + total_unrealized


class ExchangeFactory:
    """
    Factory for creating exchange instances.
    
    Usage:
        exchange = ExchangeFactory.create("binance", api_key, api_secret)
    """
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str, exchange_class: type):
        """Register an exchange implementation."""
        cls._registry[name.lower()] = exchange_class
        logger.info(f"✅ Registered exchange: {name}")
    
    @classmethod
    def create(
        cls,
        name: str,
        api_key: str,
        api_secret: str,
        testnet: bool = True,
        **kwargs,
    ) -> BaseExchange:
        """Create an exchange instance."""
        name = name.lower()
        
        if name not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(f"Unknown exchange: {name}. Available: {available}")
        
        exchange_class = cls._registry[name]
        return exchange_class(api_key, api_secret, testnet=testnet, **kwargs)
    
    @classmethod
    def available_exchanges(cls) -> List[str]:
        """Get list of available exchanges."""
        return list(cls._registry.keys())


# Auto-register exchanges when module is imported
def register_exchanges():
    """Register all exchange implementations."""
    try:
        from .binance_exchange import BinanceExchange
        ExchangeFactory.register("binance", BinanceExchange)
    except ImportError:
        logger.warning("Binance exchange not available")
    
    try:
        from .bybit_exchange import BybitExchange
        ExchangeFactory.register("bybit", BybitExchange)
    except ImportError:
        logger.warning("Bybit exchange not available")
