"""
Position Module

Represents an open trading position.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from core.models import Trade
from core.enums import Side


@dataclass
class Position:
    """
    Represents an open position in a symbol.
    
    Tracks entry price, quantity, current market value,
    and unrealized P&L.
    """
    symbol: str
    side: Side
    quantity: float
    entry_price: float
    entry_time: datetime = field(default_factory=datetime.utcnow)
    current_price: float = 0.0
    commission: float = 0.0
    
    def __post_init__(self):
        """Set current price to entry price if not provided."""
        if self.current_price == 0.0:
            self.current_price = self.entry_price
    
    @property
    def market_value(self) -> float:
        """Calculate current market value."""
        return self.quantity * self.current_price
    
    @property
    def cost_basis(self) -> float:
        """Calculate cost basis (entry value)."""
        return self.quantity * self.entry_price
    
    @property
    def unrealized_pnl(self) -> float:
        """Calculate unrealized P&L."""
        if self.side == Side.BUY:
            return (self.current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - self.current_price) * self.quantity
    
    @property
    def unrealized_pnl_pct(self) -> float:
        """Calculate unrealized P&L as percentage."""
        if self.cost_basis == 0:
            return 0.0
        return self.unrealized_pnl / self.cost_basis * 100
    
    @property
    def is_profitable(self) -> bool:
        """Check if position is profitable."""
        return self.unrealized_pnl > 0
    
    def update_price(self, price: float) -> None:
        """Update current market price."""
        self.current_price = price
    
    def add(self, quantity: float, price: float) -> None:
        """
        Add to position (average in).
        
        Args:
            quantity: Quantity to add
            price: Entry price for new quantity
        """
        # Calculate new average price
        total_cost = self.cost_basis + (quantity * price)
        total_quantity = self.quantity + quantity
        
        self.entry_price = total_cost / total_quantity if total_quantity > 0 else 0
        self.quantity = total_quantity
        self.current_price = price
    
    def reduce(
        self,
        quantity: float,
        exit_price: float,
        commission: float = 0.0
    ) -> Trade:
        """
        Reduce position size.
        
        Args:
            quantity: Quantity to reduce
            exit_price: Exit price
            commission: Commission for this trade
            
        Returns:
            Trade record for the closed portion
        """
        # Calculate P&L for closed portion
        if self.side == Side.BUY:
            pnl = (exit_price - self.entry_price) * quantity - commission
        else:
            pnl = (self.entry_price - exit_price) * quantity - commission
        
        pnl_pct = (pnl / (self.entry_price * quantity)) * 100 if self.entry_price > 0 else 0
        
        # Create trade record
        trade = Trade(
            symbol=self.symbol,
            side=self.side,
            entry_price=self.entry_price,
            exit_price=exit_price,
            quantity=quantity,
            entry_time=self.entry_time,
            exit_time=datetime.utcnow(),
            pnl=pnl,
            pnl_pct=pnl_pct,
            commission=commission,
        )
        
        # Reduce quantity
        self.quantity -= quantity
        self.current_price = exit_price
        
        return trade
    
    def close(self, exit_price: float, commission: float = 0.0) -> Trade:
        """
        Close entire position.
        
        Args:
            exit_price: Exit price
            commission: Commission for this trade
            
        Returns:
            Trade record
        """
        return self.reduce(self.quantity, exit_price, commission)
    
    def __repr__(self) -> str:
        return (
            f"Position(symbol={self.symbol}, side={self.side.value}, "
            f"qty={self.quantity:.4f}, entry={self.entry_price:.2f}, "
            f"current={self.current_price:.2f}, pnl={self.unrealized_pnl:.2f})"
        )
