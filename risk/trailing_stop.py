"""
Trailing Stop Module

Dynamic profit protection with multiple trailing stop strategies.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict
from enum import Enum

from core.enums import Side


class TrailingType(Enum):
    """Trailing stop type."""
    PERCENTAGE = "percentage"
    ATR = "atr"
    FIXED_PIPS = "fixed_pips"


@dataclass
class TrailingStopConfig:
    """Trailing stop configuration."""
    enabled: bool = True
    trailing_type: TrailingType = TrailingType.PERCENTAGE
    trailing_pct: float = 0.02  # 2% trailing
    atr_multiplier: float = 2.0  # 2x ATR
    activation_pct: float = 0.01  # Activate after 1% profit
    break_even_pct: float = 0.005  # Move to break-even after 0.5% profit
    step_pct: float = 0.005  # Move in 0.5% steps


@dataclass
class TrailingStopState:
    """State for an active trailing stop."""
    symbol: str
    side: Side
    entry_price: float
    highest_price: float = 0.0  # For long
    lowest_price: float = float('inf')  # For short
    current_stop: Optional[float] = None
    is_activated: bool = False
    is_break_even: bool = False
    last_update: datetime = field(default_factory=datetime.utcnow)


class TrailingStopManager:
    """
    Manages trailing stops for open positions.
    
    Features:
    - Percentage-based trailing
    - ATR-based trailing
    - Break-even stop after X% profit
    - Activation threshold
    """
    
    def __init__(self, config: Optional[TrailingStopConfig] = None):
        """
        Initialize trailing stop manager.
        
        Args:
            config: Trailing stop configuration
        """
        self.config = config or TrailingStopConfig()
        self._stops: Dict[str, TrailingStopState] = {}
    
    def add_position(
        self,
        symbol: str,
        side: Side,
        entry_price: float,
        initial_stop: Optional[float] = None,
    ) -> None:
        """
        Start tracking trailing stop for a position.
        
        Args:
            symbol: Trading symbol
            side: Position side
            entry_price: Entry price
            initial_stop: Initial stop loss price
        """
        state = TrailingStopState(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            highest_price=entry_price if side == Side.BUY else 0,
            lowest_price=entry_price if side == Side.SELL else float('inf'),
            current_stop=initial_stop,
        )
        self._stops[symbol] = state
    
    def update(
        self,
        symbol: str,
        current_price: float,
        atr: Optional[float] = None,
    ) -> Optional[float]:
        """
        Update trailing stop based on current price.
        
        Args:
            symbol: Trading symbol
            current_price: Current market price
            atr: Current ATR value (for ATR-based trailing)
            
        Returns:
            New stop price if updated, None if unchanged
        """
        if symbol not in self._stops:
            return None
        
        state = self._stops[symbol]
        old_stop = state.current_stop
        
        if state.side == Side.BUY:
            new_stop = self._update_long(state, current_price, atr)
        else:
            new_stop = self._update_short(state, current_price, atr)
        
        if new_stop != old_stop:
            state.current_stop = new_stop
            state.last_update = datetime.utcnow()
            return new_stop
        
        return None
    
    def _update_long(
        self,
        state: TrailingStopState,
        current_price: float,
        atr: Optional[float],
    ) -> Optional[float]:
        """Update trailing stop for long position."""
        config = self.config
        
        # Update highest price
        if current_price > state.highest_price:
            state.highest_price = current_price
        
        # Calculate profit percentage
        profit_pct = (current_price - state.entry_price) / state.entry_price
        
        # Check break-even activation
        if not state.is_break_even and profit_pct >= config.break_even_pct:
            state.is_break_even = True
            # Move stop to break-even (entry price + small buffer)
            return state.entry_price * 1.001
        
        # Check trailing activation
        if not state.is_activated and profit_pct >= config.activation_pct:
            state.is_activated = True
        
        # If not activated, keep current stop
        if not state.is_activated:
            return state.current_stop
        
        # Calculate new trailing stop
        if config.trailing_type == TrailingType.PERCENTAGE:
            new_stop = state.highest_price * (1 - config.trailing_pct)
        elif config.trailing_type == TrailingType.ATR and atr:
            new_stop = state.highest_price - (atr * config.atr_multiplier)
        else:
            new_stop = state.highest_price * (1 - config.trailing_pct)
        
        # Only move stop up, never down
        if state.current_stop is None or new_stop > state.current_stop:
            return new_stop
        
        return state.current_stop
    
    def _update_short(
        self,
        state: TrailingStopState,
        current_price: float,
        atr: Optional[float],
    ) -> Optional[float]:
        """Update trailing stop for short position."""
        config = self.config
        
        # Update lowest price
        if current_price < state.lowest_price:
            state.lowest_price = current_price
        
        # Calculate profit percentage (inverted for short)
        profit_pct = (state.entry_price - current_price) / state.entry_price
        
        # Check break-even activation
        if not state.is_break_even and profit_pct >= config.break_even_pct:
            state.is_break_even = True
            return state.entry_price * 0.999
        
        # Check trailing activation
        if not state.is_activated and profit_pct >= config.activation_pct:
            state.is_activated = True
        
        if not state.is_activated:
            return state.current_stop
        
        # Calculate new trailing stop
        if config.trailing_type == TrailingType.PERCENTAGE:
            new_stop = state.lowest_price * (1 + config.trailing_pct)
        elif config.trailing_type == TrailingType.ATR and atr:
            new_stop = state.lowest_price + (atr * config.atr_multiplier)
        else:
            new_stop = state.lowest_price * (1 + config.trailing_pct)
        
        # Only move stop down, never up
        if state.current_stop is None or new_stop < state.current_stop:
            return new_stop
        
        return state.current_stop
    
    def check_stop_hit(self, symbol: str, current_price: float) -> bool:
        """
        Check if stop loss was hit.
        
        Args:
            symbol: Trading symbol
            current_price: Current price
            
        Returns:
            True if stop was hit
        """
        if symbol not in self._stops:
            return False
        
        state = self._stops[symbol]
        if state.current_stop is None:
            return False
        
        if state.side == Side.BUY:
            return current_price <= state.current_stop
        else:
            return current_price >= state.current_stop
    
    def get_stop(self, symbol: str) -> Optional[float]:
        """Get current stop price for symbol."""
        if symbol in self._stops:
            return self._stops[symbol].current_stop
        return None
    
    def get_state(self, symbol: str) -> Optional[TrailingStopState]:
        """Get trailing stop state for symbol."""
        return self._stops.get(symbol)
    
    def remove_position(self, symbol: str) -> None:
        """Remove position from tracking."""
        if symbol in self._stops:
            del self._stops[symbol]
    
    def reset(self) -> None:
        """Reset all trailing stops."""
        self._stops.clear()
