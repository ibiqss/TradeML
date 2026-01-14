"""
Trailing Stop Implementation

Dynamic stop loss that follows price.
"""

from dataclasses import dataclass
from typing import Optional
from enum import Enum


class TrailingType(Enum):
    """Trailing stop type."""
    ATR_BASED = "atr"          # Trail by ATR distance
    PERCENTAGE = "percentage"   # Trail by percentage
    FIXED = "fixed"            # Fixed distance


@dataclass
class TrailingStop:
    """
    Trailing stop manager.
    
    Features:
    - ATR-based trailing
    - Percentage trailing
    - Activation threshold
    - Step adjustment
    """
    
    # Config
    trailing_type: TrailingType = TrailingType.ATR_BASED
    atr_multiplier: float = 2.0        # For ATR trailing
    percentage: float = 0.02           # For percentage (2%)
    activation_profit_pct: float = 0.01 # Activate after 1% profit
    
    # State
    side: str = "long"
    entry_price: float = 0.0
    initial_stop: float = 0.0
    current_stop: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = float('inf')
    is_activated: bool = False
    
    def initialize(
        self,
        side: str,
        entry_price: float,
        initial_stop: float,
        atr: Optional[float] = None,
    ):
        """Initialize trailing stop for new position."""
        self.side = side
        self.entry_price = entry_price
        self.initial_stop = initial_stop
        self.current_stop = initial_stop
        self.highest_price = entry_price if side == "long" else float('inf')
        self.lowest_price = entry_price if side == "short" else float('inf')
        self.is_activated = False
        
        if atr:
            self.trail_distance = atr * self.atr_multiplier
        else:
            self.trail_distance = entry_price * self.percentage
    
    def update(self, current_price: float, atr: Optional[float] = None) -> float:
        """
        Update trailing stop with new price.
        
        Returns new stop level.
        """
        if atr and self.trailing_type == TrailingType.ATR_BASED:
            self.trail_distance = atr * self.atr_multiplier
        
        if self.side == "long":
            return self._update_long(current_price)
        else:
            return self._update_short(current_price)
    
    def _update_long(self, current_price: float) -> float:
        """Update trailing for long position."""
        # Track highest price
        if current_price > self.highest_price:
            self.highest_price = current_price
        
        # Check activation threshold
        profit_pct = (current_price - self.entry_price) / self.entry_price
        
        if not self.is_activated and profit_pct >= self.activation_profit_pct:
            self.is_activated = True
        
        # Trail stop if activated
        if self.is_activated:
            new_stop = self.highest_price - self.trail_distance
            
            # Only move stop UP, never down
            if new_stop > self.current_stop:
                self.current_stop = new_stop
        
        return self.current_stop
    
    def _update_short(self, current_price: float) -> float:
        """Update trailing for short position."""
        # Track lowest price
        if current_price < self.lowest_price:
            self.lowest_price = current_price
        
        # Check activation threshold
        profit_pct = (self.entry_price - current_price) / self.entry_price
        
        if not self.is_activated and profit_pct >= self.activation_profit_pct:
            self.is_activated = True
        
        # Trail stop if activated
        if self.is_activated:
            new_stop = self.lowest_price + self.trail_distance
            
            # Only move stop DOWN, never up
            if new_stop < self.current_stop:
                self.current_stop = new_stop
        
        return self.current_stop
    
    def should_exit(self, current_price: float) -> bool:
        """Check if stop is hit."""
        if self.side == "long":
            return current_price <= self.current_stop
        else:
            return current_price >= self.current_stop
    
    def get_info(self) -> dict:
        """Get trailing stop info."""
        return {
            'side': self.side,
            'entry': self.entry_price,
            'initial_stop': self.initial_stop,
            'current_stop': self.current_stop,
            'trail_distance': self.trail_distance,
            'highest': self.highest_price,
            'lowest': self.lowest_price,
            'activated': self.is_activated,
        }


# Example usage
if __name__ == "__main__":
    ts = TrailingStop(
        trailing_type=TrailingType.ATR_BASED,
        atr_multiplier=2.0,
        activation_profit_pct=0.01,  # 1%
    )
    
    # Initialize for long position
    ts.initialize(
        side="long",
        entry_price=50000,
        initial_stop=49000,
        atr=500,
    )
    
    # Simulate price movement
    prices = [50000, 50500, 51000, 51500, 51200, 51800, 51300]
    
    for price in prices:
        stop = ts.update(price)
        print(f"Price: ${price} | Stop: ${stop:.0f} | Activated: {ts.is_activated}")
