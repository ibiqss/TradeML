"""
Multi-Timeframe Strategy Module

Example strategy that uses multiple timeframes for confirmation.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass

from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side, SignalStrength
from strategies.base import Strategy, StrategyConfig
from utils.regime import RegimeDetector, MarketRegime


@dataclass
class MTFSignal:
    """Multi-timeframe signal."""
    symbol: str
    side: Optional[Side]
    strength: SignalStrength
    higher_tf_trend: str
    lower_tf_signal: str
    regime: MarketRegime


class MultiTimeframeStrategy(Strategy):
    """
    Multi-Timeframe Trend Following Strategy.
    
    Logic:
    1. Use higher timeframe (4H) to determine trend direction
    2. Use lower timeframe (1H) to find entry points
    3. Only trade in direction of higher TF trend
    4. Use ADX/regime detection for confirmation
    
    Entry Rules:
    - 4H is in uptrend (EMA fast > EMA slow)
    - 1H gives pullback buy signal (price touches EMA then bounces)
    - Market regime is TRENDING (ADX > 25)
    
    Exit Rules:
    - 4H trend reverses
    - Stop loss hit
    - Take profit hit
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        # Parameters
        self.higher_tf = config.params.get('higher_tf', '4h')
        self.lower_tf = config.params.get('lower_tf', '1h')
        self.fast_ema = config.params.get('fast_ema', 12)
        self.slow_ema = config.params.get('slow_ema', 26)
        self.pullback_ema = config.params.get('pullback_ema', 21)
        
        # Multi-timeframe bars storage
        self._higher_tf_bars: Dict[str, List[Bar]] = {}
        self._lower_tf_bars: Dict[str, List[Bar]] = {}
        
        # Regime detector
        self.regime_detector = RegimeDetector()
        
        # State
        self._last_higher_tf_trend: Dict[str, int] = {}  # 1=up, -1=down, 0=neutral
    
    def initialize(self) -> None:
        """Initialize strategy."""
        for symbol in self.symbols:
            self._higher_tf_bars[symbol] = []
            self._lower_tf_bars[symbol] = []
            self._last_higher_tf_trend[symbol] = 0
    
    def add_higher_tf_bar(self, bar: Bar) -> None:
        """Add higher timeframe bar."""
        if bar.symbol not in self._higher_tf_bars:
            self._higher_tf_bars[bar.symbol] = []
        
        self._higher_tf_bars[bar.symbol].append(bar)
        
        # Keep limited history
        max_bars = max(self.slow_ema, 50) + 10
        if len(self._higher_tf_bars[bar.symbol]) > max_bars:
            self._higher_tf_bars[bar.symbol] = self._higher_tf_bars[bar.symbol][-max_bars:]
    
    def add_bar(self, bar: Bar) -> None:
        """Add lower timeframe bar."""
        super().add_bar(bar)
        
        # Also store in lower_tf_bars
        if bar.symbol not in self._lower_tf_bars:
            self._lower_tf_bars[bar.symbol] = []
        
        self._lower_tf_bars[bar.symbol].append(bar)
        
        max_bars = max(self.pullback_ema, 50) + 10
        if len(self._lower_tf_bars[bar.symbol]) > max_bars:
            self._lower_tf_bars[bar.symbol] = self._lower_tf_bars[bar.symbol][-max_bars:]
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """Process bar and generate signal."""
        self.add_bar(bar)
        return self.generate_signal(bar.symbol)
    
    def generate_signal(self, symbol: str) -> Optional[StrategySignalEvent]:
        """Generate trading signal using multi-timeframe analysis."""
        # Check if we have enough data
        higher_bars = self._higher_tf_bars.get(symbol, [])
        lower_bars = self._lower_tf_bars.get(symbol, [])
        
        if len(higher_bars) < self.slow_ema + 1:
            return None
        if len(lower_bars) < self.pullback_ema + 1:
            return None
        
        # Analyze higher timeframe trend
        higher_trend = self._analyze_higher_tf_trend(higher_bars)
        
        # Detect market regime
        closes = [b.close for b in higher_bars]
        highs = [b.high for b in higher_bars]
        lows = [b.low for b in higher_bars]
        regime_info = self.regime_detector.detect(highs, lows, closes)
        
        # Only trade in trending markets
        if not self.regime_detector.should_trade_trend(regime_info):
            return None
        
        # Analyze lower timeframe for entry
        entry_signal = self._analyze_lower_tf_entry(lower_bars, higher_trend)
        
        if entry_signal is None:
            return None
        
        # Create signal
        current_price = lower_bars[-1].close
        
        return StrategySignalEvent(
            symbol=symbol,
            side=entry_signal,
            signal_strength=0.8 if regime_info.strength > 0.5 else 0.6,
            strategy_name=self.name,
            stop_loss=self._calculate_stop_loss(lower_bars, entry_signal),
            take_profit=self._calculate_take_profit(current_price, entry_signal),
        )
    
    def _analyze_higher_tf_trend(self, bars: List[Bar]) -> int:
        """
        Analyze higher timeframe trend.
        
        Returns:
            1 for uptrend, -1 for downtrend, 0 for neutral
        """
        closes = [b.close for b in bars]
        
        # Calculate EMAs
        fast_ema = self._calculate_ema(closes, self.fast_ema)
        slow_ema = self._calculate_ema(closes, self.slow_ema)
        
        if fast_ema is None or slow_ema is None:
            return 0
        
        # Trend direction
        if fast_ema > slow_ema * 1.001:  # 0.1% buffer
            return 1
        elif fast_ema < slow_ema * 0.999:
            return -1
        return 0
    
    def _analyze_lower_tf_entry(
        self,
        bars: List[Bar],
        higher_trend: int,
    ) -> Optional[Side]:
        """
        Analyze lower timeframe for entry signal.
        
        Looks for pullback to EMA in direction of higher timeframe trend.
        """
        if higher_trend == 0:
            return None
        
        closes = [b.close for b in bars]
        lows = [b.low for b in bars]
        highs = [b.high for b in bars]
        
        ema = self._calculate_ema(closes, self.pullback_ema)
        if ema is None:
            return None
        
        current_close = closes[-1]
        prev_low = lows[-2] if len(lows) > 1 else lows[-1]
        prev_high = highs[-2] if len(highs) > 1 else highs[-1]
        
        # Long entry: price pulled back to EMA and bounced
        if higher_trend == 1:
            # Check if recent low touched EMA (within 0.5%)
            touched_ema = prev_low <= ema * 1.005
            # And now closing above EMA
            bounced = current_close > ema
            
            if touched_ema and bounced:
                return Side.BUY
        
        # Short entry: price pulled back to EMA and rejected
        elif higher_trend == -1:
            touched_ema = prev_high >= ema * 0.995
            rejected = current_close < ema
            
            if touched_ema and rejected:
                return Side.SELL
        
        return None
    
    def _calculate_ema(self, values: List[float], period: int) -> Optional[float]:
        """Calculate EMA."""
        if len(values) < period:
            return None
        
        multiplier = 2 / (period + 1)
        ema = sum(values[:period]) / period
        
        for value in values[period:]:
            ema = (value - ema) * multiplier + ema
        
        return ema
    
    def _calculate_stop_loss(self, bars: List[Bar], side: Side) -> float:
        """Calculate stop loss based on recent price action."""
        if side == Side.BUY:
            # Stop below recent swing low
            recent_lows = [b.low for b in bars[-10:]]
            return min(recent_lows) * 0.995
        else:
            # Stop above recent swing high
            recent_highs = [b.high for b in bars[-10:]]
            return max(recent_highs) * 1.005
    
    def _calculate_take_profit(self, current_price: float, side: Side) -> float:
        """Calculate take profit (2:1 R:R target)."""
        if side == Side.BUY:
            return current_price * 1.04  # 4% target
        else:
            return current_price * 0.96
    
    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._higher_tf_bars.clear()
        self._lower_tf_bars.clear()
        self._last_higher_tf_trend.clear()
