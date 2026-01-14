"""
Position Manager

Tracks open positions, calculates P&L, manages exits.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PositionSide(Enum):
    """Position side."""
    LONG = "long"
    SHORT = "short"


class PositionStatus(Enum):
    """Position status."""
    OPEN = "open"
    CLOSED = "closed"


@dataclass
class Position:
    """Open position."""
    symbol: str
    side: PositionSide
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    
    # State
    status: PositionStatus = PositionStatus.OPEN
    entry_time: datetime = field(default_factory=datetime.now)
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    realized_pnl: float = 0.0
    
    # Tracking
    highest_price: float = 0.0
    lowest_price: float = float('inf')
    
    def update_price(self, current_price: float):
        """Update price tracking."""
        self.highest_price = max(self.highest_price, current_price)
        self.lowest_price = min(self.lowest_price, current_price)
    
    def get_unrealized_pnl(self, current_price: float) -> float:
        """Calculate unrealized P&L."""
        if self.side == PositionSide.LONG:
            return (current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - current_price) * self.quantity
    
    def get_unrealized_pnl_pct(self, current_price: float) -> float:
        """Calculate unrealized P&L percentage."""
        if self.side == PositionSide.LONG:
            return (current_price / self.entry_price - 1) * 100
        else:
            return (1 - current_price / self.entry_price) * 100
    
    def should_stop_loss(self, current_price: float) -> bool:
        """Check if stop loss hit."""
        if self.side == PositionSide.LONG:
            return current_price <= self.stop_loss
        else:
            return current_price >= self.stop_loss
    
    def should_take_profit(self, current_price: float) -> bool:
        """Check if take profit hit."""
        if self.side == PositionSide.LONG:
            return current_price >= self.take_profit
        else:
            return current_price <= self.take_profit
    
    def close(self, exit_price: float) -> float:
        """Close position and return realized P&L."""
        self.status = PositionStatus.CLOSED
        self.exit_time = datetime.now()
        self.exit_price = exit_price
        self.realized_pnl = self.get_unrealized_pnl(exit_price)
        return self.realized_pnl


class PositionManager:
    """
    Manages all open positions.
    
    Features:
    - Track multiple positions
    - Auto SL/TP monitoring
    - Trailing stop
    - Partial close
    - P&L tracking
    """
    
    def __init__(self, max_positions: int = 3):
        self.max_positions = max_positions
        self.positions: Dict[str, Position] = {}
        self.closed_positions: List[Position] = []
        
        # P&L tracking
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
    
    def can_open_position(self) -> bool:
        """Check if can open new position."""
        return len(self.positions) < self.max_positions
    
    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float,
    ) -> Optional[Position]:
        """Open new position."""
        if not self.can_open_position():
            logger.warning(f"⚠️ Max positions ({self.max_positions}) reached")
            return None
        
        if symbol in self.positions:
            logger.warning(f"⚠️ Position already exists for {symbol}")
            return None
        
        position = Position(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            quantity=quantity,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )
        
        self.positions[symbol] = position
        
        logger.info(
            f"✅ Opened {side.value.upper()} position: {symbol} "
            f"@ ${entry_price:,.2f} | SL: ${stop_loss:,.2f} | TP: ${take_profit:,.2f}"
        )
        
        return position
    
    def close_position(
        self,
        symbol: str,
        exit_price: float,
        reason: str = "manual",
    ) -> Optional[float]:
        """Close position."""
        if symbol not in self.positions:
            logger.warning(f"⚠️ No position found for {symbol}")
            return None
        
        position = self.positions[symbol]
        pnl = position.close(exit_price)
        
        # Update P&L
        self.daily_pnl += pnl
        self.total_pnl += pnl
        
        # Move to history
        self.closed_positions.append(position)
        del self.positions[symbol]
        
        logger.info(
            f"{'✅' if pnl > 0 else '❌'} Closed {symbol} @ ${exit_price:,.2f} | "
            f"P&L: ${pnl:+,.2f} ({position.get_unrealized_pnl_pct(exit_price):+.2f}%) | "
            f"Reason: {reason}"
        )
        
        return pnl
    
    def update_prices(self, prices: Dict[str, float]) -> List[Dict]:
        """
        Update all positions with current prices.
        
        Returns list of positions that hit SL/TP.
        """
        to_close = []
        
        for symbol, position in self.positions.items():
            if symbol not in prices:
                continue
            
            current_price = prices[symbol]
            position.update_price(current_price)
            
            # Check SL/TP
            if position.should_stop_loss(current_price):
                to_close.append({
                    'symbol': symbol,
                    'price': current_price,
                    'reason': 'STOP_LOSS',
                })
            elif position.should_take_profit(current_price):
                to_close.append({
                    'symbol': symbol,
                    'price': current_price,
                    'reason': 'TAKE_PROFIT',
                })
        
        return to_close
    
    def get_total_unrealized_pnl(self, prices: Dict[str, float]) -> float:
        """Get total unrealized P&L across all positions."""
        total = 0.0
        for symbol, position in self.positions.items():
            if symbol in prices:
                total += position.get_unrealized_pnl(prices[symbol])
        return total
    
    def get_position_summary(self, prices: Dict[str, float]) -> Dict:
        """Get summary of all positions."""
        summary = {
            'open_positions': len(self.positions),
            'max_positions': self.max_positions,
            'daily_pnl': self.daily_pnl,
            'total_pnl': self.total_pnl,
            'unrealized_pnl': self.get_total_unrealized_pnl(prices),
            'positions': []
        }
        
        for symbol, pos in self.positions.items():
            if symbol in prices:
                current_price = prices[symbol]
                summary['positions'].append({
                    'symbol': symbol,
                    'side': pos.side.value,
                    'entry': pos.entry_price,
                    'current': current_price,
                    'quantity': pos.quantity,
                    'unrealized_pnl': pos.get_unrealized_pnl(current_price),
                    'unrealized_pnl_pct': pos.get_unrealized_pnl_pct(current_price),
                })
        
        return summary
    
    def reset_daily(self):
        """Reset daily P&L (call at start of day)."""
        self.daily_pnl = 0.0
        logger.info("📅 Daily P&L reset")
    
    def emergency_close_all(self, prices: Dict[str, float]) -> List[float]:
        """Emergency close all positions."""
        logger.warning("🚨 EMERGENCY CLOSE ALL POSITIONS")
        
        pnls = []
        symbols = list(self.positions.keys())
        
        for symbol in symbols:
            if symbol in prices:
                pnl = self.close_position(symbol, prices[symbol], "EMERGENCY")
                if pnl is not None:
                    pnls.append(pnl)
        
        return pnls


# Example usage
if __name__ == "__main__":
    pm = PositionManager(max_positions=3)
    
    # Open position
    pm.open_position(
        symbol="BTCUSDT",
        side=PositionSide.LONG,
        entry_price=50000,
        quantity=0.1,
        stop_loss=49000,
        take_profit=52000,
    )
    
    # Update prices
    prices = {"BTCUSDT": 51000}
    to_close = pm.update_prices(prices)
    
    # Get summary
    summary = pm.get_position_summary(prices)
    print(f"\nOpen Positions: {summary['open_positions']}")
    print(f"Unrealized P&L: ${summary['unrealized_pnl']:+,.2f}")
