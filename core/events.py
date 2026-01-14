"""
Core Events Module

Defines all event types used in the event-driven trading system.
Events flow through the system in this order:
1. NewMarketDataEvent
2. StrategySignalEvent
3. RiskApprovedEvent
4. OrderPlacedEvent
5. OrderFilledEvent
6. PortfolioUpdatedEvent
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Any
from enum import Enum
import uuid

from core.enums import Side, OrderType


class EventType(Enum):
    """Event type enumeration."""
    MARKET_DATA = "market_data"
    STRATEGY_SIGNAL = "strategy_signal"
    RISK_APPROVED = "risk_approved"
    RISK_REJECTED = "risk_rejected"
    ORDER_PLACED = "order_placed"
    ORDER_FILLED = "order_filled"
    ORDER_CANCELLED = "order_cancelled"
    PORTFOLIO_UPDATED = "portfolio_updated"


@dataclass
class Event:
    """Base event class."""
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    event_type: EventType = EventType.MARKET_DATA
    
    def __post_init__(self):
        if isinstance(self.timestamp, str):
            self.timestamp = datetime.fromisoformat(self.timestamp)


@dataclass
class NewMarketDataEvent(Event):
    """Event triggered when new market data arrives."""
    symbol: str = ""
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    volume: float = 0.0
    timeframe: str = "1h"
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.MARKET_DATA


@dataclass
class StrategySignalEvent(Event):
    """Event triggered when strategy generates a signal."""
    symbol: str = ""
    side: Side = Side.BUY
    strategy_name: str = ""
    signal_strength: float = 1.0  # 0.0 to 1.0
    suggested_quantity: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    metadata: dict = field(default_factory=dict)
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.STRATEGY_SIGNAL


@dataclass
class RiskApprovedEvent(Event):
    """Event triggered when risk manager approves a trade."""
    signal_event_id: str = ""
    symbol: str = ""
    side: Side = Side.BUY
    approved_quantity: float = 0.0
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.RISK_APPROVED


@dataclass
class RiskRejectedEvent(Event):
    """Event triggered when risk manager rejects a trade."""
    signal_event_id: str = ""
    symbol: str = ""
    reason: str = ""
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.RISK_REJECTED


@dataclass
class OrderPlacedEvent(Event):
    """Event triggered when order is placed."""
    order_id: str = ""
    symbol: str = ""
    side: Side = Side.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: float = 0.0
    price: Optional[float] = None
    exchange: str = ""
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.ORDER_PLACED


@dataclass
class OrderFilledEvent(Event):
    """Event triggered when order is filled."""
    order_id: str = ""
    symbol: str = ""
    side: Side = Side.BUY
    filled_quantity: float = 0.0
    fill_price: float = 0.0
    commission: float = 0.0
    commission_asset: str = "USDT"
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.ORDER_FILLED


@dataclass
class OrderCancelledEvent(Event):
    """Event triggered when order is cancelled."""
    order_id: str = ""
    symbol: str = ""
    reason: str = ""
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.ORDER_CANCELLED


@dataclass
class PortfolioUpdatedEvent(Event):
    """Event triggered when portfolio is updated."""
    total_equity: float = 0.0
    cash: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    positions_count: int = 0
    
    def __post_init__(self):
        super().__post_init__()
        self.event_type = EventType.PORTFOLIO_UPDATED


class EventQueue:
    """Simple event queue for processing events in order."""
    
    def __init__(self):
        self._queue: list[Event] = []
        self._handlers: dict[EventType, list] = {}
    
    def put(self, event: Event) -> None:
        """Add event to queue."""
        self._queue.append(event)
    
    def get(self) -> Optional[Event]:
        """Get next event from queue."""
        if self._queue:
            return self._queue.pop(0)
        return None
    
    def is_empty(self) -> bool:
        """Check if queue is empty."""
        return len(self._queue) == 0
    
    def register_handler(self, event_type: EventType, handler) -> None:
        """Register event handler for specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
    
    def dispatch(self, event: Event) -> None:
        """Dispatch event to registered handlers."""
        handlers = self._handlers.get(event.event_type, [])
        for handler in handlers:
            handler(event)
