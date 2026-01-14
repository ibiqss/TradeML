"""
Core System with NO-TRADE Analysis Integration

Extended core system that logs every decision for analysis.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from core_system import (
    SqueezeBreakoutCore,
    TradeSetup,
    TradeSignal,
    MarketState,
)
from no_trade_analyzer import NoTradeAnalyzer, NoTradeReason


class CoreSystemWithAnalysis(SqueezeBreakoutCore):
    """
    Extended core system with NO-TRADE logging.
    
    Every decision is logged for analysis:
    - TRADE decisions → trade_logs
    - NO-TRADE decisions → no_trade_logs with specific reason
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.analyzer = NoTradeAnalyzer()
        self.last_indicators: Dict = {}
        self.symbol: str = "BTCUSDT"
    
    def generate_signal_with_analysis(
        self,
        df: pd.DataFrame,
        capital: float,
        symbol: str = "BTCUSDT",
    ) -> Tuple[Optional[TradeSetup], Optional[NoTradeReason]]:
        """
        Generate signal with full decision logging.
        
        Returns: (setup, no_trade_reason)
        - If trade: (TradeSetup, None)
        - If no trade: (None, NoTradeReason)
        """
        self.symbol = symbol
        
        # Update equity tracking
        self.current_equity = capital
        if capital > self.peak_equity:
            self.peak_equity = capital
        
        # 1. Check risk limits
        can_trade, reason_text = self.check_risk_limits(capital)
        if not can_trade:
            self._log_no_trade(NoTradeReason.RISK_LIMIT, {})
            return None, NoTradeReason.RISK_LIMIT
        
        # 2. Analyze market
        indicators = self.analyze(df)
        self.last_indicators = indicators
        
        if 'error' in indicators:
            self._log_no_trade(NoTradeReason.NO_SIGNAL, indicators)
            return None, NoTradeReason.NO_SIGNAL
        
        # Add squeeze_bars to indicators
        indicators['squeeze_bars'] = self.squeeze_bars_count
        
        # 3. Check regime
        regime = self.get_regime(indicators)
        
        if regime != MarketState.TREND:
            self._log_no_trade(NoTradeReason.REGIME_FILTER, indicators)
            self.squeeze_bars_count = 0
            return None, NoTradeReason.REGIME_FILTER
        
        # 4. Check squeeze
        is_squeeze = self.detect_squeeze(indicators)
        
        if is_squeeze:
            self.squeeze_bars_count += 1
            # Still in squeeze, no signal yet
            return None, None
        
        # 5. Check if we had enough squeeze bars
        if self.squeeze_bars_count < self.min_squeeze_bars:
            self._log_no_trade(NoTradeReason.WEAK_SQUEEZE, indicators)
            self.squeeze_bars_count = 0
            return None, NoTradeReason.WEAK_SQUEEZE
        
        # 6. Check breakout
        signal = self.detect_breakout(indicators)
        
        if signal == TradeSignal.NONE:
            self._log_no_trade(NoTradeReason.POOR_BREAKOUT, indicators)
            self.squeeze_bars_count = 0
            return None, NoTradeReason.POOR_BREAKOUT
        
        # 7. Valid trade - calculate position
        entry = indicators['close']
        atr = indicators['atr']
        
        sl, tp, size, risk = self.calculate_position(
            capital, entry, atr, signal
        )
        
        # Check R:R (already built into calculation, but log if issue)
        # For this system, R:R is fixed at min_rr, so always valid
        
        setup = TradeSetup(
            signal=signal,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            position_size=size,
            risk_amount=risk,
            atr=atr,
            regime=regime,
            squeeze_bars=self.squeeze_bars_count,
            confidence=min(self.squeeze_bars_count / 10, 1.0),
        )
        
        # Log the trade
        self.analyzer.log_trade(
            symbol=symbol,
            entry_price=entry,
            side='long' if signal == TradeSignal.LONG else 'short',
            indicators=indicators,
        )
        
        self.squeeze_bars_count = 0
        return setup, None
    
    def _log_no_trade(self, reason: NoTradeReason, indicators: Dict) -> None:
        """Log NO-TRADE decision."""
        price = indicators.get('close', 0) or 0
        
        self.analyzer.log_no_trade(
            symbol=self.symbol,
            reason=reason,
            price=price,
            indicators=indicators,
        )
    
    def update_opportunity_cost(self, df: pd.DataFrame) -> None:
        """
        Update opportunity cost for recent NO-TRADE decisions.
        
        Call this with recent price data to check what would have happened.
        """
        for log in self.analyzer.no_trade_logs[-50:]:  # Last 50
            if log.would_have_profited is None and log.atr > 0:
                # Find future prices after this timestamp
                future_mask = df.index > log.timestamp
                if future_mask.any():
                    future_prices = df.loc[future_mask, 'close'].iloc[:20]
                    if len(future_prices) > 0:
                        self.analyzer.update_opportunity_cost(log, future_prices)
    
    def print_analysis(self) -> None:
        """Print comprehensive NO-TRADE analysis."""
        self.analyzer.print_report()
    
    def get_filter_recommendations(self) -> Dict:
        """Get filter calibration recommendations."""
        return self.analyzer.get_calibration_recommendations()


def run_analysis_test():
    """Test the analysis system with sample data."""
    print("=" * 60)
    print("NO-TRADE ANALYSIS TEST")
    print("=" * 60)
    
    # Create sample data with various market conditions
    np.random.seed(42)
    n = 500
    
    # Simulate price with trends and ranges
    returns = np.random.randn(n) * 0.01
    
    # Add trend periods
    returns[100:150] += 0.002  # Uptrend
    returns[200:250] -= 0.002  # Downtrend
    # Range: natural random walk
    
    prices = 50000 * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        'open': prices * (1 - np.random.rand(n) * 0.005),
        'high': prices * (1 + np.random.rand(n) * 0.01),
        'low': prices * (1 - np.random.rand(n) * 0.01),
        'close': prices,
        'volume': np.random.rand(n) * 1000000 + 500000,
    }, index=pd.date_range('2024-01-01', periods=n, freq='5min'))
    
    # Run system
    core = CoreSystemWithAnalysis()
    capital = 10000
    
    print("\nProcessing bars...")
    
    for i in range(100, len(df)):
        window = df.iloc[:i+1]
        setup, reason = core.generate_signal_with_analysis(window, capital)
        
        if setup:
            print(f"  ✅ TRADE at ${setup.entry_price:.2f}")
    
    # Update opportunity cost
    core.update_opportunity_cost(df)
    
    # Print report
    core.print_analysis()


if __name__ == "__main__":
    run_analysis_test()
