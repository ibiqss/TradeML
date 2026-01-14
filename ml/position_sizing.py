"""
Advanced Position Sizing

Volatility-adjusted and Kelly criterion position sizing.
"""

import numpy as np
from typing import Optional, List
from dataclasses import dataclass


@dataclass
class PositionSizeResult:
    """Position sizing calculation result."""
    quantity: float
    dollar_amount: float
    risk_amount: float
    method: str
    adjustments: dict


class AdvancedPositionSizer:
    """
    Advanced position sizing with multiple methods.
    
    Methods:
    - Volatility-adjusted sizing
    - Kelly criterion (capped)
    - Drawdown-adjusted sizing
    - Fixed fractional
    """
    
    def __init__(
        self,
        max_risk_per_trade: float = 0.01,  # 1% risk per trade
        max_position_pct: float = 0.25,     # Max 25% of capital per trade
        kelly_cap: float = 0.25,            # Max 25% Kelly
        max_drawdown_threshold: float = 0.10,  # Start reducing at 10% DD
    ):
        self.max_risk_per_trade = max_risk_per_trade
        self.max_position_pct = max_position_pct
        self.kelly_cap = kelly_cap
        self.max_dd_threshold = max_drawdown_threshold
        
        # Track for Kelly calculation
        self.trade_history: List[float] = []
    
    def volatility_adjusted_size(
        self,
        capital: float,
        current_price: float,
        atr: float,
        stop_loss_atr_multiple: float = 2.0,
    ) -> PositionSizeResult:
        """
        Position size based on volatility (ATR).
        
        Risk a fixed dollar amount per trade, adjusted for volatility.
        Larger ATR = smaller position size.
        """
        # Dollar risk per trade
        dollar_risk = capital * self.max_risk_per_trade
        
        # Stop loss distance in price
        stop_distance = atr * stop_loss_atr_multiple
        
        # Position size in units
        if stop_distance > 0:
            quantity = dollar_risk / stop_distance
        else:
            quantity = 0
        
        # Dollar amount
        dollar_amount = quantity * current_price
        
        # Apply max position limit
        max_dollar = capital * self.max_position_pct
        if dollar_amount > max_dollar:
            quantity = max_dollar / current_price
            dollar_amount = max_dollar
        
        return PositionSizeResult(
            quantity=quantity,
            dollar_amount=dollar_amount,
            risk_amount=dollar_risk,
            method='volatility_adjusted',
            adjustments={
                'atr': atr,
                'stop_distance': stop_distance,
                'atr_multiple': stop_loss_atr_multiple,
            }
        )
    
    def kelly_criterion_size(
        self,
        capital: float,
        current_price: float,
        win_rate: Optional[float] = None,
        avg_win: Optional[float] = None,
        avg_loss: Optional[float] = None,
    ) -> PositionSizeResult:
        """
        Kelly Criterion position sizing.
        
        Optimal f = (W * R - L) / R
        Where:
        - W = win rate
        - L = loss rate (1 - W)
        - R = avg_win / avg_loss ratio
        
        Always capped to prevent overleveraging.
        """
        # Use provided values or calculate from history
        if win_rate is None:
            if len(self.trade_history) < 10:
                # Not enough data, use conservative default
                return self._fixed_fractional_size(capital, current_price, 0.05)
            
            wins = [t for t in self.trade_history if t > 0]
            losses = [t for t in self.trade_history if t <= 0]
            
            win_rate = len(wins) / len(self.trade_history)
            avg_win = np.mean(wins) if wins else 0.01
            avg_loss = abs(np.mean(losses)) if losses else 0.01
        
        # Kelly formula
        if avg_loss == 0:
            kelly_fraction = 0.05
        else:
            win_loss_ratio = abs(avg_win / avg_loss)
            kelly_fraction = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio
        
        # Cap Kelly (half-Kelly is common practice)
        kelly_fraction = max(0, min(kelly_fraction * 0.5, self.kelly_cap))
        
        # Calculate position
        dollar_amount = capital * kelly_fraction
        quantity = dollar_amount / current_price
        
        return PositionSizeResult(
            quantity=quantity,
            dollar_amount=dollar_amount,
            risk_amount=dollar_amount * self.max_risk_per_trade,
            method='kelly_criterion',
            adjustments={
                'win_rate': win_rate,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'kelly_raw': kelly_fraction * 2,  # Before halving
                'kelly_used': kelly_fraction,
            }
        )
    
    def drawdown_adjusted_size(
        self,
        base_size: PositionSizeResult,
        current_drawdown: float,
    ) -> PositionSizeResult:
        """
        Reduce position size based on current drawdown.
        
        Linear reduction as drawdown increases:
        - 0% DD → 100% position
        - 5% DD → 75% position
        - 10% DD → 50% position
        - 20% DD → 0% position (stop trading)
        """
        if current_drawdown <= 0:
            reduction_factor = 1.0
        elif current_drawdown >= self.max_dd_threshold * 2:
            reduction_factor = 0.0  # Stop trading
        else:
            # Linear reduction
            reduction_factor = 1.0 - (current_drawdown / (self.max_dd_threshold * 2))
        
        adjusted_quantity = base_size.quantity * reduction_factor
        adjusted_dollar = base_size.dollar_amount * reduction_factor
        
        return PositionSizeResult(
            quantity=adjusted_quantity,
            dollar_amount=adjusted_dollar,
            risk_amount=base_size.risk_amount * reduction_factor,
            method=f'{base_size.method}_dd_adjusted',
            adjustments={
                **base_size.adjustments,
                'drawdown': current_drawdown,
                'reduction_factor': reduction_factor,
            }
        )
    
    def _fixed_fractional_size(
        self,
        capital: float,
        current_price: float,
        fraction: float,
    ) -> PositionSizeResult:
        """Simple fixed fractional sizing."""
        dollar_amount = capital * fraction
        quantity = dollar_amount / current_price
        
        return PositionSizeResult(
            quantity=quantity,
            dollar_amount=dollar_amount,
            risk_amount=dollar_amount * self.max_risk_per_trade,
            method='fixed_fractional',
            adjustments={'fraction': fraction}
        )
    
    def optimal_size(
        self,
        capital: float,
        current_price: float,
        atr: float,
        current_drawdown: float = 0.0,
        signal_confidence: float = 1.0,
    ) -> PositionSizeResult:
        """
        Calculate optimal position size using all factors.
        
        Combines volatility-adjusted base with:
        - Kelly adjustment for edge
        - Drawdown adjustment for risk
        - Confidence adjustment for signal quality
        """
        # Base: volatility-adjusted
        base = self.volatility_adjusted_size(capital, current_price, atr)
        
        # Adjust for drawdown
        dd_adjusted = self.drawdown_adjusted_size(base, current_drawdown)
        
        # Adjust for signal confidence
        confidence_factor = 0.5 + (signal_confidence * 0.5)  # 50%-100%
        
        final_quantity = dd_adjusted.quantity * confidence_factor
        final_dollar = dd_adjusted.dollar_amount * confidence_factor
        
        return PositionSizeResult(
            quantity=final_quantity,
            dollar_amount=final_dollar,
            risk_amount=dd_adjusted.risk_amount * confidence_factor,
            method='optimal_combined',
            adjustments={
                **dd_adjusted.adjustments,
                'confidence': signal_confidence,
                'confidence_factor': confidence_factor,
            }
        )
    
    def record_trade(self, pnl_pct: float) -> None:
        """Record trade result for Kelly calculation."""
        self.trade_history.append(pnl_pct)
        
        # Keep only last 100 trades
        if len(self.trade_history) > 100:
            self.trade_history = self.trade_history[-100:]
    
    def reset_history(self) -> None:
        """Reset trade history."""
        self.trade_history = []
