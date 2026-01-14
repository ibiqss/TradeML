"""
Core Models Module

Defines data models used throughout the trading system.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import uuid

from core.enums import Side, OrderType, OrderStatus


@dataclass
class Bar:
    """OHLCV bar/candle data."""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    timeframe: str = "1h"
    
    @property
    def typical_price(self) -> float:
        """Calculate typical price (HLC/3)."""
        return (self.high + self.low + self.close) / 3
    
    @property
    def range(self) -> float:
        """Calculate bar range."""
        return self.high - self.low
    
    @property
    def body(self) -> float:
        """Calculate candle body size."""
        return abs(self.close - self.open)
    
    @property
    def is_bullish(self) -> bool:
        """Check if bar is bullish."""
        return self.close > self.open


@dataclass
class Order:
    """Order model representing a trading order."""
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: Side = Side.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: float = 0.0
    price: Optional[float] = None
    stop_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    average_price: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    exchange_order_id: Optional[str] = None
    
    @property
    def is_filled(self) -> bool:
        """Check if order is completely filled."""
        return self.status == OrderStatus.FILLED
    
    @property
    def is_active(self) -> bool:
        """Check if order is still active."""
        return self.status in (OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED)
    
    @property
    def remaining_quantity(self) -> float:
        """Calculate remaining quantity to fill."""
        return self.quantity - self.filled_quantity


@dataclass
class Fill:
    """Represents an order fill/execution."""
    fill_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    order_id: str = ""
    symbol: str = ""
    side: Side = Side.BUY
    quantity: float = 0.0
    price: float = 0.0
    commission: float = 0.0
    commission_asset: str = "USDT"
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    @property
    def value(self) -> float:
        """Calculate fill value."""
        return self.quantity * self.price
    
    @property
    def net_value(self) -> float:
        """Calculate fill value minus commission."""
        return self.value - self.commission


@dataclass
class Trade:
    """Represents a completed trade (entry + exit)."""
    trade_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: Side = Side.BUY
    entry_price: float = 0.0
    exit_price: float = 0.0
    quantity: float = 0.0
    entry_time: datetime = field(default_factory=datetime.utcnow)
    exit_time: Optional[datetime] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    commission: float = 0.0
    strategy_name: str = ""
    
    @property
    def duration(self) -> Optional[float]:
        """Calculate trade duration in seconds."""
        if self.exit_time:
            return (self.exit_time - self.entry_time).total_seconds()
        return None
    
    @property
    def is_winner(self) -> bool:
        """Check if trade is profitable."""
        return self.pnl > 0
    
    def calculate_pnl(self) -> None:
        """Calculate PnL for the trade."""
        if self.side == Side.BUY:
            self.pnl = (self.exit_price - self.entry_price) * self.quantity - self.commission
        else:
            self.pnl = (self.entry_price - self.exit_price) * self.quantity - self.commission
        
        if self.entry_price > 0:
            self.pnl_pct = self.pnl / (self.entry_price * self.quantity) * 100


@dataclass
class Tick:
    """Represents a single tick/trade from exchange."""
    symbol: str
    price: float
    quantity: float
    timestamp: datetime
    is_buyer_maker: bool = False
