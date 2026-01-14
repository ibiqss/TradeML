"""
Position Sizing Module

Provides different position sizing algorithms for risk management.
"""

from enum import Enum
from typing import Optional


class SizingMethod(Enum):
    """Position sizing methods."""
    FIXED = "fixed"
    FIXED_RISK = "fixed_risk"
    KELLY = "kelly"
    PERCENTAGE = "percentage"


class PositionSizer:
    """
    Position sizing calculator.
    
    Supports multiple sizing methods:
    - Fixed: Always same size
    - Fixed Risk: Size based on risk per trade
    - Kelly: Kelly criterion for optimal sizing
    - Percentage: Percentage of equity
    """
    
    def __init__(self, config):
        """
        Initialize position sizer.
        
        Args:
            config: Risk configuration with sizing parameters
        """
        self.config = config
        self.method = SizingMethod.FIXED_RISK
        self.fixed_size = 100.0
        self.risk_per_trade = 0.01  # 1%
        self.kelly_fraction = 0.25  # Quarter Kelly
        self.equity_pct = 0.05  # 5%
        
        # Load from config if available
        if hasattr(config, 'max_portfolio_risk'):
            self.risk_per_trade = config.max_portfolio_risk
    
    def calculate_quantity(
        self,
        equity: float,
        price: float,
        stop_loss: Optional[float] = None,
        signal_strength: float = 1.0,
        win_rate: Optional[float] = None,
        avg_win_loss_ratio: Optional[float] = None,
    ) -> float:
        """
        Calculate position quantity based on sizing method.
        
        Args:
            equity: Current portfolio equity
            price: Current asset price
            stop_loss: Stop loss price (for risk-based sizing)
            signal_strength: Signal strength multiplier (0-1)
            win_rate: Historical win rate (for Kelly)
            avg_win_loss_ratio: Average win/loss ratio (for Kelly)
            
        Returns:
            Position quantity
        """
        if self.method == SizingMethod.FIXED:
            quantity = self._fixed_size(price)
        elif self.method == SizingMethod.FIXED_RISK:
            quantity = self._fixed_risk_size(equity, price, stop_loss)
        elif self.method == SizingMethod.KELLY:
            quantity = self._kelly_size(equity, price, win_rate, avg_win_loss_ratio)
        elif self.method == SizingMethod.PERCENTAGE:
            quantity = self._percentage_size(equity, price)
        else:
            quantity = self._fixed_size(price)
        
        # Apply signal strength multiplier
        quantity *= signal_strength
        
        # Apply max position size limit
        max_quantity = (equity * self.config.max_position_size) / price
        quantity = min(quantity, max_quantity)
        
        return max(0, quantity)
    
    def _fixed_size(self, price: float) -> float:
        """Calculate fixed dollar size."""
        return self.fixed_size / price if price > 0 else 0
    
    def _fixed_risk_size(
        self,
        equity: float,
        price: float,
        stop_loss: Optional[float]
    ) -> float:
        """
        Calculate size based on fixed risk per trade.
        
        If I risk 1% per trade with a 2% stop loss, I can take
        50% position size (1% / 2% = 0.5).
        """
        if price <= 0 or equity <= 0:
            return 0
        
        # Amount we're willing to risk
        risk_amount = equity * self.risk_per_trade
        
        # Calculate risk per unit
        if stop_loss is not None:
            risk_per_unit = abs(price - stop_loss)
        else:
            # Default 2% stop
            risk_per_unit = price * 0.02
        
        if risk_per_unit <= 0:
            return 0
        
        # Quantity = risk amount / risk per unit
        quantity = risk_amount / risk_per_unit
        
        return quantity
    
    def _kelly_size(
        self,
        equity: float,
        price: float,
        win_rate: Optional[float] = None,
        avg_win_loss_ratio: Optional[float] = None,
    ) -> float:
        """
        Calculate size using Kelly criterion.
        
        Kelly % = W - (1-W)/R
        Where:
            W = Win rate
            R = Win/Loss ratio
        """
        if price <= 0 or equity <= 0:
            return 0
        
        # Default values if not provided
        if win_rate is None:
            win_rate = 0.55
        if avg_win_loss_ratio is None:
            avg_win_loss_ratio = 1.5
        
        # Calculate Kelly percentage
        if avg_win_loss_ratio <= 0:
            return 0
        
        kelly_pct = win_rate - (1 - win_rate) / avg_win_loss_ratio
        
        # Use fractional Kelly for safety
        kelly_pct *= self.kelly_fraction
        
        # Ensure positive
        kelly_pct = max(0, kelly_pct)
        
        # Calculate quantity
        position_value = equity * kelly_pct
        quantity = position_value / price
        
        return quantity
    
    def _percentage_size(self, equity: float, price: float) -> float:
        """Calculate size as percentage of equity."""
        if price <= 0 or equity <= 0:
            return 0
        
        position_value = equity * self.equity_pct
        return position_value / price
    
    def set_method(self, method: SizingMethod) -> None:
        """Set sizing method."""
        self.method = method
    
    def set_fixed_size(self, size: float) -> None:
        """Set fixed size in dollars."""
        self.fixed_size = size
    
    def set_risk_per_trade(self, pct: float) -> None:
        """Set risk per trade as decimal (e.g., 0.01 for 1%)."""
        self.risk_per_trade = pct
    
    def set_kelly_fraction(self, fraction: float) -> None:
        """Set Kelly fraction (e.g., 0.25 for quarter Kelly)."""
        self.kelly_fraction = fraction
    
    def set_equity_pct(self, pct: float) -> None:
        """Set equity percentage for percentage sizing."""
        self.equity_pct = pct
