"""
Execution Safety Checks

Reduces backtest-to-live performance gap with realistic execution guards.
"""

from dataclasses import dataclass
from typing import Tuple, Optional
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class ExecutionConfig:
    """Execution safety configuration."""
    # Spread and slippage (basis points)
    spread_bps: float = 2.0      # 0.02%
    slippage_bps: float = 3.0    # 0.03%
    
    # Candle quality
    min_body_ratio: float = 0.1     # Reject doji
    max_wick_ratio: float = 3.0     # Reject extreme wicks
    max_gap_atr_mult: float = 2.0   # Relaxed from 0.5 (allow normal gaps on short TFs)
    
    # Liquidity
    min_volume_ratio: float = 0.1   # Relaxed from 0.5 (allow lower volume candles)
    
    # Safety
    max_spread_during_vol: float = 10.0  # 0.1% spread during volatility


@dataclass
class ExecutionResult:
    """Result of execution check."""
    is_safe: bool
    adjusted_price: float
    estimated_cost_bps: float
    block_reason: Optional[str] = None
    warnings: list = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class ExecutionSafetyChecker:
    """
    Validates trade execution safety.
    
    Features:
    - Spread and slippage modeling
    - Candle quality filters
    - Minimum liquidity check
    - Gap detection
    - Abnormal candle rejection
    """
    
    def __init__(self, config: ExecutionConfig = None):
        self.config = config or ExecutionConfig()
    
    def check_entry_safety(
        self,
        df: pd.DataFrame,
        side: str,
        entry_price: float,
    ) -> ExecutionResult:
        """
        Check if entry is safe to execute.
        
        Args:
            df: OHLCV data
            side: "long" or "short"
            entry_price: Intended entry price
        """
        warnings = []
        
        # Check candle quality
        candle_ok, candle_reason = self._check_candle_quality(df)
        if not candle_ok:
            return ExecutionResult(
                is_safe=False,
                adjusted_price=entry_price,
                estimated_cost_bps=0,
                block_reason=candle_reason,
            )
        
        # Check liquidity
        liquidity_ok, liquidity_reason = self._check_liquidity(df)
        if not liquidity_ok:
            return ExecutionResult(
                is_safe=False,
                adjusted_price=entry_price,
                estimated_cost_bps=0,
                block_reason=liquidity_reason,
            )
        
        # Check for gaps
        gap_ok, gap_reason = self._check_gap(df)
        if not gap_ok:
            return ExecutionResult(
                is_safe=False,
                adjusted_price=entry_price,
                estimated_cost_bps=0,
                block_reason=gap_reason,
            )
        
        # Calculate adjusted price with spread/slippage
        adjusted_price = self._apply_execution_costs(entry_price, side, is_entry=True)
        cost_bps = self.config.spread_bps + self.config.slippage_bps
        
        return ExecutionResult(
            is_safe=True,
            adjusted_price=adjusted_price,
            estimated_cost_bps=cost_bps,
            warnings=warnings,
        )
    
    def check_exit_safety(
        self,
        df: pd.DataFrame,
        side: str,
        exit_price: float,
    ) -> ExecutionResult:
        """Check if exit is safe."""
        # Exits are generally always executed, but we adjust for costs
        adjusted_price = self._apply_execution_costs(exit_price, side, is_entry=False)
        cost_bps = self.config.spread_bps
        
        return ExecutionResult(
            is_safe=True,
            adjusted_price=adjusted_price,
            estimated_cost_bps=cost_bps,
        )
    
    def _check_candle_quality(self, df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
        """
        Check if current candle is tradeable quality.
        
        Rejects:
        - Doji (body too small)
        - Extreme wicks
        - Abnormal range
        """
        if len(df) < 2:
            return True, None
        
        candle = df.iloc[-1]
        open_price = candle['open']
        high = candle['high']
        low = candle['low']
        close = candle['close']
        
        body = abs(close - open_price)
        full_range = high - low
        
        if full_range == 0:
            return False, "ZERO_RANGE_CANDLE"
        
        # Body ratio check (reject doji)
        body_ratio = body / full_range
        if body_ratio < self.config.min_body_ratio:
            return False, "DOJI_CANDLE"
        
        # Wick ratio check
        upper_wick = high - max(open_price, close)
        lower_wick = min(open_price, close) - low
        max_wick = max(upper_wick, lower_wick)
        
        if body > 0 and max_wick / body > self.config.max_wick_ratio:
            return False, "EXTREME_WICK"
        
        return True, None
    
    def _check_liquidity(self, df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
        """Check if volume is sufficient."""
        if 'volume' not in df.columns or len(df) < 20:
            return True, None
        
        current_volume = df['volume'].iloc[-1]
        avg_volume = df['volume'].rolling(20).mean().iloc[-1]
        
        if avg_volume > 0:
            volume_ratio = current_volume / avg_volume
            if volume_ratio < self.config.min_volume_ratio:
                return False, "LOW_LIQUIDITY"
        
        return True, None
    
    def _check_gap(self, df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
        """Check for price gaps."""
        if len(df) < 2:
            return True, None
        
        prev_close = df['close'].iloc[-2]
        current_open = df['open'].iloc[-1]
        gap = abs(current_open - prev_close)
        
        # Calculate ATR for comparison
        atr = self._quick_atr(df)
        
        if atr > 0 and gap > atr * self.config.max_gap_atr_mult:
            return False, "PRICE_GAP"
        
        return True, None
    
    def _quick_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Quick ATR calculation."""
        if len(df) < period:
            return 0
        
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        return tr.rolling(period).mean().iloc[-1]
    
    def _apply_execution_costs(
        self,
        price: float,
        side: str,
        is_entry: bool,
    ) -> float:
        """Apply spread and slippage to price."""
        spread_mult = self.config.spread_bps / 10000
        slippage_mult = self.config.slippage_bps / 10000
        
        if is_entry:
            # Entry: pay spread + slippage
            total_cost = spread_mult + slippage_mult
            if side == "long":
                return price * (1 + total_cost)  # Pay more
            else:
                return price * (1 - total_cost)  # Receive less
        else:
            # Exit: pay spread only
            if side == "long":
                return price * (1 - spread_mult)  # Receive less
            else:
                return price * (1 + spread_mult)  # Pay more
    
    def estimate_round_trip_cost(self, entry_price: float) -> float:
        """Estimate total round-trip execution cost in price."""
        entry_cost = (self.config.spread_bps + self.config.slippage_bps) / 10000
        exit_cost = self.config.spread_bps / 10000
        return entry_price * (entry_cost + exit_cost)
