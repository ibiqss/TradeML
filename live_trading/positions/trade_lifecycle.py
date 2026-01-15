"""
Trade Lifecycle State Machine

Transforms trades from binary outcomes into managed processes.
States: ENTRY → ACTIVE → PARTIAL_TP → BREAK_EVEN → TRAILING → EXIT
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class TradeState(Enum):
    """Trade lifecycle states."""
    ENTRY = "entry"
    ACTIVE = "active"
    PARTIAL_TP = "partial_tp"
    BREAK_EVEN = "break_even"
    TRAILING = "trailing"
    EXIT = "exit"


class ExitReason(Enum):
    """Reasons for trade exit."""
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    PARTIAL_TP = "partial_tp"
    TRAILING_STOP = "trailing_stop"
    TIME_EXIT = "time_exit"
    MANUAL = "manual"
    KILL_SWITCH = "kill_switch"


@dataclass
class ManagedPosition:
    """
    Position with full lifecycle management.
    
    Features:
    - State machine tracking
    - Partial take profit
    - Break-even logic
    - Trailing stop
    - Time-based exit
    """
    # Identity
    symbol: str
    side: str  # "long" or "short"
    
    # Entry
    entry_price: float
    entry_time: datetime
    original_quantity: float
    
    # Risk levels
    initial_stop_loss: float
    initial_take_profit: float
    atr_at_entry: float
    
    # Current state
    state: TradeState = TradeState.ACTIVE
    current_stop_loss: float = 0.0
    current_quantity: float = 0.0
    
    # Tracking
    highest_price: float = 0.0
    lowest_price: float = float('inf')
    bars_in_trade: int = 0
    
    # Partial exits
    partial_exits: List[dict] = field(default_factory=list)
    
    # Configuration
    partial_tp_r: float = 1.0        # Take partial at 1R
    partial_tp_percent: float = 0.5  # Close 50%
    break_even_r: float = 0.5        # Move SL to entry at 0.5R
    trailing_activation_r: float = 1.5  # Start trailing at 1.5R
    trailing_distance_atr: float = 1.0  # Trail by 1 ATR
    max_bars: int = 48               # Time-based exit (increased for better trades)
    max_hold_hours: int = 24         # Max hold time in hours
    
    # Dynamic TP/SL settings
    use_dynamic_targets: bool = True
    volatility_expand_factor: float = 1.5  # Expand targets in high vol
    volatility_contract_factor: float = 0.7  # Contract in low vol
    
    # Multi-tier scaling out (R multiples)
    scale_out_levels: List[Tuple[float, float]] = field(
        default_factory=lambda: [(1.0, 0.3), (2.0, 0.3), (3.0, 0.4)]  # (R, % to close)
    )
    current_scale_level: int = 0
    
    def __post_init__(self):
        self.current_stop_loss = self.initial_stop_loss
        self.current_quantity = self.original_quantity
        self.highest_price = self.entry_price
        self.lowest_price = self.entry_price
    
    @property
    def r_distance(self) -> float:
        """1R distance in price."""
        return abs(self.entry_price - self.initial_stop_loss)
    
    def get_unrealized_r(self, current_price: float) -> float:
        """Get current profit in R multiples."""
        if self.side == "long":
            pnl = current_price - self.entry_price
        else:
            pnl = self.entry_price - current_price
        
        return pnl / self.r_distance if self.r_distance > 0 else 0
    
    def get_unrealized_pnl(self, current_price: float) -> float:
        """Get current P&L in price units."""
        if self.side == "long":
            return (current_price - self.entry_price) * self.current_quantity
        else:
            return (self.entry_price - current_price) * self.current_quantity
    
    def update(self, current_price: float) -> Tuple[Optional[ExitReason], Optional[dict]]:
        """
        Update position with new price.
        
        Returns: (exit_reason, action_info) or (None, None)
        
        action_info contains details about partial closes or SL moves.
        """
        if self.state == TradeState.EXIT:
            return None, None
        
        # Update tracking
        self.bars_in_trade += 1
        self.highest_price = max(self.highest_price, current_price)
        self.lowest_price = min(self.lowest_price, current_price)
        
        current_r = self.get_unrealized_r(current_price)
        
        # Check time-based exit (bars)
        if self.bars_in_trade >= self.max_bars:
            self.state = TradeState.EXIT
            return ExitReason.TIME_EXIT, {'close_all': True, 'reason': 'max_bars'}
        
        # Check time-based exit (hours)
        hours_held = (datetime.now() - self.entry_time).total_seconds() / 3600
        if hours_held >= self.max_hold_hours:
            self.state = TradeState.EXIT
            return ExitReason.TIME_EXIT, {'close_all': True, 'reason': 'max_hours'}
        
        # Check stop loss
        if self._is_stop_hit(current_price):
            self.state = TradeState.EXIT
            reason = ExitReason.TRAILING_STOP if self.state == TradeState.TRAILING else ExitReason.STOP_LOSS
            return reason, {'close_all': True}
        
        # Check take profit (full)
        if self._is_tp_hit(current_price):
            self.state = TradeState.EXIT
            return ExitReason.TAKE_PROFIT, {'close_all': True}
        
        # State transitions
        action = self._process_state_transitions(current_price, current_r)
        
        return None, action
    
    def _is_stop_hit(self, current_price: float) -> bool:
        """Check if stop loss is hit."""
        if self.side == "long":
            return current_price <= self.current_stop_loss
        else:
            return current_price >= self.current_stop_loss
    
    def _is_tp_hit(self, current_price: float) -> bool:
        """Check if take profit is hit."""
        if self.side == "long":
            return current_price >= self.initial_take_profit
        else:
            return current_price <= self.initial_take_profit
    
    def _process_state_transitions(
        self, 
        current_price: float, 
        current_r: float
    ) -> Optional[dict]:
        """Process state machine transitions."""
        action = None
        
        # ACTIVE → BREAK_EVEN
        if self.state == TradeState.ACTIVE and current_r >= self.break_even_r:
            self._move_to_break_even()
            self.state = TradeState.BREAK_EVEN
            action = {'sl_moved': self.current_stop_loss, 'reason': 'break_even'}
            logger.info(f"📍 {self.symbol}: Break-even activated, SL → ${self.current_stop_loss:,.2f}")
        
        # BREAK_EVEN → PARTIAL_TP
        if self.state == TradeState.BREAK_EVEN and current_r >= self.partial_tp_r:
            close_qty = self.current_quantity * self.partial_tp_percent
            self.current_quantity -= close_qty
            self.partial_exits.append({
                'price': current_price,
                'quantity': close_qty,
                'r': current_r,
            })
            self.state = TradeState.PARTIAL_TP
            action = {
                'partial_close': True, 
                'quantity': close_qty, 
                'remaining': self.current_quantity
            }
            logger.info(f"💰 {self.symbol}: Partial TP at {current_r:.1f}R, closed {close_qty:.4f}")
        
        # PARTIAL_TP → TRAILING
        if self.state == TradeState.PARTIAL_TP and current_r >= self.trailing_activation_r:
            self.state = TradeState.TRAILING
            self._update_trailing_stop(current_price)
            action = {'trailing_activated': True, 'sl': self.current_stop_loss}
            logger.info(f"📈 {self.symbol}: Trailing activated at {current_r:.1f}R")
        
        # TRAILING → Update stop
        if self.state == TradeState.TRAILING:
            new_sl = self._calculate_trailing_stop(current_price)
            if self._is_better_stop(new_sl):
                self.current_stop_loss = new_sl
                action = {'sl_moved': new_sl, 'reason': 'trailing'}
        
        return action
    
    def _move_to_break_even(self):
        """Move stop loss to entry price."""
        self.current_stop_loss = self.entry_price
    
    def _update_trailing_stop(self, current_price: float):
        """Update trailing stop based on price."""
        self.current_stop_loss = self._calculate_trailing_stop(current_price)
    
    def _calculate_trailing_stop(self, current_price: float) -> float:
        """Calculate new trailing stop level."""
        trail_distance = self.atr_at_entry * self.trailing_distance_atr
        
        if self.side == "long":
            return self.highest_price - trail_distance
        else:
            return self.lowest_price + trail_distance
    
    def _is_better_stop(self, new_sl: float) -> bool:
        """Check if new stop is better (tighter) than current."""
        if self.side == "long":
            return new_sl > self.current_stop_loss
        else:
            return new_sl < self.current_stop_loss
    
    def force_exit(self, reason: ExitReason) -> dict:
        """Force position exit."""
        self.state = TradeState.EXIT
        return {'close_all': True, 'reason': reason.value}
    
    def get_status(self) -> dict:
        """Get position status."""
        return {
            'symbol': self.symbol,
            'side': self.side,
            'state': self.state.value,
            'entry_price': self.entry_price,
            'current_stop': self.current_stop_loss,
            'quantity': self.current_quantity,
            'bars': self.bars_in_trade,
            'partial_exits': len(self.partial_exits),
        }


class PositionLifecycleManager:
    """
    Manages multiple positions with lifecycle tracking.
    """
    
    def __init__(self, max_positions: int = 3):
        self.max_positions = max_positions
        self.positions: dict[str, ManagedPosition] = {}
        self.closed_positions: List[ManagedPosition] = []
    
    def open_position(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        quantity: float,
        stop_loss: float,
        take_profit: float,
        atr: float,
    ) -> Optional[ManagedPosition]:
        """Open new managed position."""
        if len(self.positions) >= self.max_positions:
            logger.warning(f"Max positions ({self.max_positions}) reached")
            return None
        
        if symbol in self.positions:
            logger.warning(f"Position already exists for {symbol}")
            return None
        
        position = ManagedPosition(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            entry_time=datetime.now(),
            original_quantity=quantity,
            initial_stop_loss=stop_loss,
            initial_take_profit=take_profit,
            atr_at_entry=atr,
        )
        
        self.positions[symbol] = position
        logger.info(f"✅ Opened {side.upper()} {symbol} @ ${entry_price:,.2f}")
        
        return position
    
    def update_all(self, prices: dict[str, float]) -> List[dict]:
        """
        Update all positions with current prices.
        
        Returns list of actions to execute.
        """
        actions = []
        
        for symbol, position in list(self.positions.items()):
            if symbol not in prices:
                continue
            
            exit_reason, action = position.update(prices[symbol])
            
            if exit_reason:
                actions.append({
                    'symbol': symbol,
                    'action': 'close',
                    'reason': exit_reason.value,
                    'quantity': position.current_quantity,
                    'price': prices[symbol],
                    'position': position,  # Include position object for caller
                })
                # Don't close here - let caller handle after order execution
            
            elif action and action.get('partial_close'):
                actions.append({
                    'symbol': symbol,
                    'action': 'partial_close',
                    'quantity': action['quantity'],
                    'price': prices[symbol],
                    'position': position,
                })
            
            elif action and action.get('sl_moved'):
                actions.append({
                    'symbol': symbol,
                    'action': 'sl_moved',
                    'new_sl': action.get('new_sl', position.current_stop_loss),
                    'reason': action.get('reason', 'trailing'),
                    'position': position,
                })
        
        return actions
    
    def _close_position(self, symbol: str):
        """Move position to closed list."""
        if symbol in self.positions:
            self.closed_positions.append(self.positions[symbol])
            del self.positions[symbol]
    
    def get_summary(self) -> dict:
        """Get summary of all positions."""
        return {
            'open': len(self.positions),
            'closed': len(self.closed_positions),
            'positions': [p.get_status() for p in self.positions.values()]
        }
