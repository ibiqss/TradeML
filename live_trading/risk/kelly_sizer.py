"""
Kelly Criterion Position Sizing

Optimal position sizing based on:
- Historical win rate
- Average win/loss ratio
- Signal confidence
- Current drawdown

Kelly Formula: f* = (p * b - q) / b
Where:
- p = probability of winning
- q = probability of losing (1 - p)
- b = ratio of avg win to avg loss
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class KellyResult:
    """Result of Kelly Criterion calculation."""
    full_kelly: float  # Optimal fraction without adjustment
    half_kelly: float  # Half-Kelly (more conservative)
    quarter_kelly: float  # Quarter-Kelly (very conservative)
    recommended: float  # Recommended fraction based on confidence
    reasoning: str


class KellyPositionSizer:
    """
    Kelly Criterion-based position sizing with safety constraints.
    
    Features:
    - Full, half, and quarter Kelly options
    - Confidence-scaled sizing
    - Drawdown-adjusted sizing
    - Maximum cap for safety
    """
    
    MAX_POSITION_FRACTION = 0.30  # Never risk more than 30% per trade
    MIN_POSITION_FRACTION = 0.02  # Minimum 2% position
    DRAWDOWN_SCALE_THRESHOLD = 0.05  # Start scaling at 5% drawdown
    DRAWDOWN_SCALE_MAX = 0.15  # Minimum size at 15% drawdown
    
    def __init__(
        self,
        default_win_rate: float = 0.55,
        default_win_loss_ratio: float = 1.5,
        kelly_fraction: float = 0.5,  # Use half-Kelly by default
    ):
        """
        Initialize Kelly Position Sizer.
        
        Args:
            default_win_rate: Default win rate if no history (55%)
            default_win_loss_ratio: Default avg_win/avg_loss ratio (1.5)
            kelly_fraction: Fraction of Kelly to use (0.5 = half-Kelly)
        """
        self.default_win_rate = default_win_rate
        self.default_win_loss_ratio = default_win_loss_ratio
        self.kelly_fraction = kelly_fraction
        
        # Track performance for adaptive sizing
        self.wins = 0
        self.losses = 0
        self.total_win_pnl = 0.0
        self.total_loss_pnl = 0.0
    
    def calculate_kelly(
        self,
        win_rate: Optional[float] = None,
        win_loss_ratio: Optional[float] = None,
    ) -> float:
        """
        Calculate optimal Kelly fraction.
        
        Returns:
            Kelly fraction (0 to 1, or negative if edge is negative)
        """
        p = win_rate if win_rate is not None else self.default_win_rate
        b = win_loss_ratio if win_loss_ratio is not None else self.default_win_loss_ratio
        q = 1 - p
        
        # Kelly formula: f* = (p * b - q) / b
        if b <= 0:
            return 0.0
        
        kelly = (p * b - q) / b
        return kelly
    
    def get_position_size(
        self,
        balance: float,
        signal_confidence: float = 0.5,
        current_drawdown: float = 0.0,
        win_rate: Optional[float] = None,
        win_loss_ratio: Optional[float] = None,
    ) -> KellyResult:
        """
        Get recommended position size.
        
        Args:
            balance: Current account balance
            signal_confidence: Model confidence in signal (0-1)
            current_drawdown: Current account drawdown (0-1)
            win_rate: Override win rate
            win_loss_ratio: Override win/loss ratio
            
        Returns:
            KellyResult with position sizing recommendation
        """
        # Calculate base Kelly
        full_kelly = self.calculate_kelly(win_rate, win_loss_ratio)
        
        # Handle negative edge
        if full_kelly <= 0:
            return KellyResult(
                full_kelly=0.0,
                half_kelly=0.0,
                quarter_kelly=0.0,
                recommended=self.MIN_POSITION_FRACTION,
                reasoning="Negative edge detected, using minimum size"
            )
        
        # Calculate Kelly variants
        half_kelly = full_kelly * 0.5
        quarter_kelly = full_kelly * 0.25
        
        # Start with selected Kelly fraction
        base_fraction = full_kelly * self.kelly_fraction
        
        # Apply confidence scaling (0.5 to 1.5x)
        confidence_multiplier = 0.5 + signal_confidence
        adjusted_fraction = base_fraction * confidence_multiplier
        
        # Apply drawdown scaling
        dd_multiplier = self._get_drawdown_multiplier(current_drawdown)
        adjusted_fraction *= dd_multiplier
        
        # Apply safety constraints
        final_fraction = np.clip(
            adjusted_fraction,
            self.MIN_POSITION_FRACTION,
            self.MAX_POSITION_FRACTION
        )
        
        # Build reasoning
        reasons = []
        reasons.append(f"Kelly={full_kelly:.1%}")
        reasons.append(f"using {self.kelly_fraction:.0%}")
        if confidence_multiplier != 1.0:
            reasons.append(f"conf={signal_confidence:.1%}")
        if dd_multiplier < 1.0:
            reasons.append(f"DD scale={dd_multiplier:.1%}")
        
        return KellyResult(
            full_kelly=full_kelly,
            half_kelly=half_kelly,
            quarter_kelly=quarter_kelly,
            recommended=final_fraction,
            reasoning=" | ".join(reasons)
        )
    
    def _get_drawdown_multiplier(self, drawdown: float) -> float:
        """Calculate position size multiplier based on drawdown."""
        if drawdown <= self.DRAWDOWN_SCALE_THRESHOLD:
            return 1.0
        
        if drawdown >= self.DRAWDOWN_SCALE_MAX:
            return 0.25  # 25% size at max drawdown
        
        # Linear interpolation
        dd_range = self.DRAWDOWN_SCALE_MAX - self.DRAWDOWN_SCALE_THRESHOLD
        dd_progress = (drawdown - self.DRAWDOWN_SCALE_THRESHOLD) / dd_range
        return 1.0 - (0.75 * dd_progress)  # Scale from 1.0 to 0.25
    
    def record_trade(self, pnl: float, is_win: bool):
        """Record a trade for adaptive Kelly calculation."""
        if is_win:
            self.wins += 1
            self.total_win_pnl += pnl
        else:
            self.losses += 1
            self.total_loss_pnl += abs(pnl)
    
    @property
    def historical_win_rate(self) -> Optional[float]:
        """Get historical win rate from recorded trades."""
        total = self.wins + self.losses
        if total < 10:  # Need minimum trades
            return None
        return self.wins / total
    
    @property
    def historical_win_loss_ratio(self) -> Optional[float]:
        """Get historical win/loss ratio from recorded trades."""
        if self.wins < 5 or self.losses < 5:
            return None
        avg_win = self.total_win_pnl / self.wins
        avg_loss = self.total_loss_pnl / self.losses
        if avg_loss == 0:
            return None
        return avg_win / avg_loss
    
    def get_adaptive_position_size(
        self,
        balance: float,
        signal_confidence: float = 0.5,
        current_drawdown: float = 0.0,
    ) -> KellyResult:
        """Get position size using historical performance if available."""
        win_rate = self.historical_win_rate or self.default_win_rate
        win_loss_ratio = self.historical_win_loss_ratio or self.default_win_loss_ratio
        
        return self.get_position_size(
            balance=balance,
            signal_confidence=signal_confidence,
            current_drawdown=current_drawdown,
            win_rate=win_rate,
            win_loss_ratio=win_loss_ratio,
        )


# Singleton for global access
_kelly_sizer: Optional[KellyPositionSizer] = None

def get_kelly_sizer() -> KellyPositionSizer:
    """Get global Kelly position sizer."""
    global _kelly_sizer
    if _kelly_sizer is None:
        _kelly_sizer = KellyPositionSizer()
    return _kelly_sizer
