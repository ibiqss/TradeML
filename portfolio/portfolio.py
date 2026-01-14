"""
Portfolio Module

Tracks all positions, cash, equity, and P&L.
"""

from typing import Dict, Optional, List
from datetime import datetime
from dataclasses import dataclass, field

from core.events import OrderFilledEvent, PortfolioUpdatedEvent
from core.models import Trade
from core.enums import Side
from portfolio.position import Position


@dataclass
class PortfolioSnapshot:
    """Snapshot of portfolio state at a point in time."""
    timestamp: datetime
    equity: float
    cash: float
    unrealized_pnl: float
    realized_pnl: float
    positions_count: int


class Portfolio:
    """
    Portfolio tracks all positions and calculates P&L.
    
    Responsibilities:
    - Track open positions
    - Track cash balance
    - Calculate equity, unrealized/realized P&L
    - Handle fill updates
    - Maintain equity curve for analysis
    """
    
    def __init__(self, initial_capital: float = 10000.0):
        """
        Initialize portfolio.
        
        Args:
            initial_capital: Starting capital
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.closed_trades: List[Trade] = []
        
        # P&L tracking
        self._realized_pnl = 0.0
        self._peak_equity = initial_capital
        
        # Equity curve
        self._equity_curve: List[PortfolioSnapshot] = []
    
    @property
    def equity(self) -> float:
        """Calculate total equity (cash + positions value)."""
        positions_value = sum(p.market_value for p in self.positions.values())
        return self.cash + positions_value
    
    @property
    def unrealized_pnl(self) -> float:
        """Calculate total unrealized P&L from open positions."""
        return sum(p.unrealized_pnl for p in self.positions.values())
    
    @property
    def realized_pnl(self) -> float:
        """Get total realized P&L."""
        return self._realized_pnl
    
    @property
    def total_pnl(self) -> float:
        """Calculate total P&L (realized + unrealized)."""
        return self.realized_pnl + self.unrealized_pnl
    
    @property
    def peak_equity(self) -> float:
        """Get peak equity (for drawdown calculation)."""
        return self._peak_equity
    
    @property
    def drawdown(self) -> float:
        """Calculate current drawdown from peak."""
        if self._peak_equity <= 0:
            return 0.0
        return (self._peak_equity - self.equity) / self._peak_equity
    
    @property
    def return_pct(self) -> float:
        """Calculate portfolio return percentage."""
        if self.initial_capital <= 0:
            return 0.0
        return (self.equity - self.initial_capital) / self.initial_capital * 100
    
    def update_prices(self, prices: Dict[str, float]) -> None:
        """
        Update position mark-to-market prices.
        
        Args:
            prices: Dict of symbol -> current price
        """
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].update_price(price)
        
        # Update peak equity
        current_equity = self.equity
        if current_equity > self._peak_equity:
            self._peak_equity = current_equity
    
    def on_fill(self, fill: OrderFilledEvent) -> Optional[Trade]:
        """
        Process order fill and update positions.
        
        Args:
            fill: Order fill event
            
        Returns:
            Trade if position was closed, None otherwise
        """
        symbol = fill.symbol
        trade = None
        
        if symbol in self.positions:
            position = self.positions[symbol]
            
            # Check if this closes or adds to position
            if position.side == fill.side:
                # Adding to position
                position.add(fill.filled_quantity, fill.fill_price)
                self.cash -= fill.filled_quantity * fill.fill_price + fill.commission
            else:
                # Reducing/closing position
                if fill.filled_quantity >= position.quantity:
                    # Close entire position
                    close_qty = position.quantity  # Save before closing
                    trade = position.close(fill.fill_price, fill.commission)
                    self._realized_pnl += trade.pnl
                    self.cash += close_qty * fill.fill_price - fill.commission
                    del self.positions[symbol]
                    self.closed_trades.append(trade)
                else:
                    # Partial close
                    trade = position.reduce(fill.filled_quantity, fill.fill_price, fill.commission)
                    self._realized_pnl += trade.pnl
                    self.cash += fill.filled_quantity * fill.fill_price - fill.commission
                    self.closed_trades.append(trade)
        else:
            # New position
            self.positions[symbol] = Position(
                symbol=symbol,
                side=fill.side,
                quantity=fill.filled_quantity,
                entry_price=fill.fill_price,
            )
            self.cash -= fill.filled_quantity * fill.fill_price + fill.commission
        
        # Record snapshot
        self._record_snapshot()
        
        return trade
    
    def _record_snapshot(self) -> None:
        """Record current portfolio state."""
        snapshot = PortfolioSnapshot(
            timestamp=datetime.utcnow(),
            equity=self.equity,
            cash=self.cash,
            unrealized_pnl=self.unrealized_pnl,
            realized_pnl=self.realized_pnl,
            positions_count=len(self.positions),
        )
        self._equity_curve.append(snapshot)
    
    def get_portfolio_update_event(self) -> PortfolioUpdatedEvent:
        """Create portfolio update event."""
        return PortfolioUpdatedEvent(
            total_equity=self.equity,
            cash=self.cash,
            unrealized_pnl=self.unrealized_pnl,
            realized_pnl=self.realized_pnl,
            positions_count=len(self.positions),
        )
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for symbol."""
        return self.positions.get(symbol)
    
    def has_position(self, symbol: str) -> bool:
        """Check if portfolio has position in symbol."""
        return symbol in self.positions
    
    def get_equity_curve(self) -> List[PortfolioSnapshot]:
        """Get equity curve snapshots."""
        return self._equity_curve
    
    def reset(self) -> None:
        """Reset portfolio to initial state."""
        self.cash = self.initial_capital
        self.positions.clear()
        self.closed_trades.clear()
        self._realized_pnl = 0.0
        self._peak_equity = self.initial_capital
        self._equity_curve.clear()
    
    def summary(self) -> dict:
        """Get portfolio summary."""
        return {
            'equity': self.equity,
            'cash': self.cash,
            'unrealized_pnl': self.unrealized_pnl,
            'realized_pnl': self.realized_pnl,
            'total_pnl': self.total_pnl,
            'return_pct': self.return_pct,
            'drawdown': self.drawdown,
            'positions': len(self.positions),
            'closed_trades': len(self.closed_trades),
        }
