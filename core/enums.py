"""
Core Enums Module

Defines enumerations used throughout the trading system.
"""

from enum import Enum, auto


class Side(Enum):
    """Trade side enumeration."""
    BUY = "BUY"
    SELL = "SELL"
    
    def opposite(self) -> "Side":
        """Get opposite side."""
        return Side.SELL if self == Side.BUY else Side.BUY


class OrderType(Enum):
    """Order type enumeration."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"
    TRAILING_STOP = "TRAILING_STOP"


class OrderStatus(Enum):
    """Order status enumeration."""
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class TimeInForce(Enum):
    """Time in force enumeration."""
    GTC = "GTC"  # Good Till Cancel
    IOC = "IOC"  # Immediate Or Cancel
    FOK = "FOK"  # Fill Or Kill
    GTD = "GTD"  # Good Till Date
    DAY = "DAY"  # Day Order


class TradingMode(Enum):
    """Trading mode enumeration."""
    BACKTEST = "BACKTEST"
    PAPER = "PAPER"
    LIVE = "LIVE"


class PositionSide(Enum):
    """Position side for futures trading."""
    LONG = "LONG"
    SHORT = "SHORT"
    BOTH = "BOTH"  # For hedge mode


class MarketType(Enum):
    """Market type enumeration."""
    SPOT = "SPOT"
    FUTURES = "FUTURES"
    MARGIN = "MARGIN"


class Timeframe(Enum):
    """Supported timeframes."""
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"
    
    @property
    def minutes(self) -> int:
        """Get timeframe in minutes."""
        mapping = {
            "1m": 1,
            "5m": 5,
            "15m": 15,
            "30m": 30,
            "1h": 60,
            "4h": 240,
            "1d": 1440,
            "1w": 10080,
        }
        return mapping.get(self.value, 60)


class SignalStrength(Enum):
    """Signal strength levels."""
    WEAK = 0.25
    MODERATE = 0.5
    STRONG = 0.75
    VERY_STRONG = 1.0


class RiskLevel(Enum):
    """Risk level enumeration."""
    LOW = auto()
    MEDIUM = auto()
    HIGH = auto()
    CRITICAL = auto()
