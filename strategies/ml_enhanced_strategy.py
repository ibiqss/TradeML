"""
ML-Enhanced Strategy

Combines traditional indicators with ML components:
- Regime-aware strategy selection
- ML confidence filtering
- Volatility-adjusted position sizing
"""

import sys
sys.path.insert(0, '.')

from typing import Optional, List, Dict
from dataclasses import dataclass
import numpy as np
import pandas as pd

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side

from ml.regime_classifier import RegimeClassifier, MarketRegime
from ml.position_sizing import AdvancedPositionSizer
from ml.feature_pipeline import FeaturePipeline


@dataclass
class MLSignalResult:
    """Enhanced signal with ML components."""
    side: Optional[Side]
    confidence: float
    regime: MarketRegime
    position_size_modifier: float
    indicators: Dict


class MLEnhancedStrategy(Strategy):
    """
    ML-Enhanced Strategy.
    
    Features:
    - Market regime detection
    - Strategy switching based on regime
    - ML confidence thresholding
    - Volatility-adjusted sizing
    - False signal filtering
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        # Configuration
        self.min_confidence = config.params.get('min_confidence', 0.6)
        self.use_regime_switching = config.params.get('regime_switching', True)
        
        # ML Components
        self.regime_classifier = RegimeClassifier(use_xgboost=True)
        self.position_sizer = AdvancedPositionSizer()
        self.feature_pipeline = FeaturePipeline()
        
        # Strategy params (EMA + RSI base)
        self.ema_fast = config.params.get('ema_fast', 15)
        self.ema_slow = config.params.get('ema_slow', 39)
        self.rsi_period = config.params.get('rsi_period', 14)
        self.rsi_buy = config.params.get('rsi_buy', 35)
        self.rsi_sell = config.params.get('rsi_sell', 65)
        
        # Bollinger params (for ranging markets)
        self.bb_length = config.params.get('bb_length', 28)
        self.bb_std = config.params.get('bb_std', 2.45)
        
        # Risk params
        self.base_tp = config.params.get('take_profit', 0.01)
        self.base_sl = config.params.get('stop_loss', 0.007)
        
        # State
        self._bars: Dict[str, List[Bar]] = {}
        self._last_regime: MarketRegime = MarketRegime.RANGING
        self._regime_trained = False
    
    def initialize(self) -> None:
        """Initialize strategy."""
        for symbol in self.symbols:
            self._bars[symbol] = []
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """Process bar with ML enhancement."""
        symbol = bar.symbol
        
        if symbol not in self._bars:
            self._bars[symbol] = []
        self._bars[symbol].append(bar)
        
        # Limit history
        if len(self._bars[symbol]) > 500:
            self._bars[symbol] = self._bars[symbol][-300:]
        
        # Need minimum bars
        if len(self._bars[symbol]) < 50:
            return None
        
        # Build DataFrame
        df = self._build_dataframe(self._bars[symbol])
        
        # Get ML signal
        ml_signal = self._generate_ml_signal(df, bar)
        
        if ml_signal.side is None:
            return None
        
        # Apply confidence filter
        if ml_signal.confidence < self.min_confidence:
            return None
        
        # Calculate adjusted TP/SL based on regime
        tp, sl = self._adjust_risk_params(ml_signal.regime)
        
        return StrategySignalEvent(
            symbol=symbol,
            side=ml_signal.side,
            signal_strength=ml_signal.confidence,
            strategy_name=self.name,
            stop_loss=bar.close * (1 - sl) if ml_signal.side == Side.BUY else bar.close * (1 + sl),
            take_profit=bar.close * (1 + tp) if ml_signal.side == Side.BUY else bar.close * (1 - tp),
        )
    
    def _build_dataframe(self, bars: List[Bar]) -> pd.DataFrame:
        """Convert bar list to DataFrame."""
        data = {
            'timestamp': [b.timestamp for b in bars],
            'open': [b.open for b in bars],
            'high': [b.high for b in bars],
            'low': [b.low for b in bars],
            'close': [b.close for b in bars],
            'volume': [b.volume for b in bars],
        }
        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        return df
    
    def _generate_ml_signal(self, df: pd.DataFrame, bar: Bar) -> MLSignalResult:
        """Generate ML-enhanced signal."""
        
        # 1. Detect regime
        try:
            if not self._regime_trained and len(df) > 100:
                self.regime_classifier.train(df)
                self._regime_trained = True
            
            if self._regime_trained:
                regime_pred = self.regime_classifier.predict(df)
                regime = regime_pred.regime
                regime_confidence = regime_pred.confidence
            else:
                regime = MarketRegime.RANGING
                regime_confidence = 0.5
        except:
            regime = self._last_regime
            regime_confidence = 0.5
        
        self._last_regime = regime
        
        # 2. Calculate indicators
        closes = df['close'].values
        indicators = self._calculate_indicators(df)
        
        # 3. Select strategy based on regime
        if self.use_regime_switching:
            if regime in [MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN]:
                signal, confidence = self._ema_cross_signal(indicators)
            else:  # RANGING or HIGH_VOLATILITY
                signal, confidence = self._bollinger_signal(indicators, df)
        else:
            signal, confidence = self._ema_cross_signal(indicators)
        
        # 4. Apply regime adjustments
        position_modifier = 1.0
        
        if regime == MarketRegime.HIGH_VOLATILITY:
            position_modifier = 0.5  # Reduce size in high vol
            confidence *= 0.8
        elif regime == MarketRegime.RANGING and signal is not None:
            # In ranging, only take mean reversion signals
            if signal == Side.BUY and indicators['rsi'] > 50:
                signal = None
            elif signal == Side.SELL and indicators['rsi'] < 50:
                signal = None
        
        # 5. Additional filters
        signal = self._apply_filters(signal, indicators, regime)
        
        return MLSignalResult(
            side=signal,
            confidence=confidence * regime_confidence,
            regime=regime,
            position_size_modifier=position_modifier,
            indicators=indicators,
        )
    
    def _calculate_indicators(self, df: pd.DataFrame) -> Dict:
        """Calculate all required indicators."""
        closes = df['close']
        highs = df['high']
        lows = df['low']
        
        # EMAs
        ema_fast = closes.ewm(span=self.ema_fast, adjust=False).mean().iloc[-1]
        ema_slow = closes.ewm(span=self.ema_slow, adjust=False).mean().iloc[-1]
        
        # RSI
        delta = closes.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(self.rsi_period).mean().iloc[-1]
        avg_loss = loss.rolling(self.rsi_period).mean().iloc[-1]
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        bb_mid = closes.rolling(self.bb_length).mean().iloc[-1]
        bb_std = closes.rolling(self.bb_length).std().iloc[-1]
        bb_upper = bb_mid + (self.bb_std * bb_std)
        bb_lower = bb_mid - (self.bb_std * bb_std)
        
        # ATR
        tr = pd.concat([
            highs - lows,
            abs(highs - closes.shift(1)),
            abs(lows - closes.shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        
        # Volatility ratio
        vol = closes.pct_change().rolling(20).std().iloc[-1]
        vol_avg = closes.pct_change().rolling(50).std().mean()
        vol_ratio = vol / vol_avg if vol_avg > 0 else 1.0
        
        current_price = closes.iloc[-1]
        
        return {
            'ema_fast': ema_fast,
            'ema_slow': ema_slow,
            'ema_cross': ema_fast > ema_slow,
            'rsi': rsi,
            'bb_upper': bb_upper,
            'bb_lower': bb_lower,
            'bb_mid': bb_mid,
            'atr': atr,
            'volatility_ratio': vol_ratio,
            'price': current_price,
            'bb_position': (current_price - bb_lower) / (bb_upper - bb_lower + 1e-10),
        }
    
    def _ema_cross_signal(self, ind: Dict) -> tuple:
        """EMA crossover signal for trending markets."""
        signal = None
        confidence = 0.5
        
        if ind['ema_cross'] and ind['rsi'] < self.rsi_buy:
            signal = Side.BUY
            # Confidence based on RSI distance from threshold
            confidence = 0.6 + 0.4 * (self.rsi_buy - ind['rsi']) / self.rsi_buy
        
        return signal, min(confidence, 1.0)
    
    def _bollinger_signal(self, ind: Dict, df: pd.DataFrame) -> tuple:
        """Bollinger band signal for ranging markets."""
        signal = None
        confidence = 0.5
        
        price = ind['price']
        
        if price <= ind['bb_lower'] and ind['rsi'] < 30:
            signal = Side.BUY
            # Confidence based on how far below lower band
            overshoot = (ind['bb_lower'] - price) / price
            confidence = 0.7 + min(overshoot * 10, 0.3)
        
        return signal, min(confidence, 1.0)
    
    def _apply_filters(
        self,
        signal: Optional[Side],
        ind: Dict,
        regime: MarketRegime,
    ) -> Optional[Side]:
        """Apply additional filters to reduce false signals."""
        if signal is None:
            return None
        
        # Filter 1: High volatility filter
        if ind['volatility_ratio'] > 2.5:
            return None  # Too volatile
        
        # Filter 2: Trend alignment filter
        if signal == Side.BUY and not ind['ema_cross']:
            if regime != MarketRegime.RANGING:
                return None  # Don't buy against trend
        
        # Filter 3: RSI extreme filter
        if signal == Side.BUY and ind['rsi'] > 70:
            return None  # Already overbought
        
        return signal
    
    def _adjust_risk_params(self, regime: MarketRegime) -> tuple:
        """Adjust TP/SL based on market regime."""
        
        if regime == MarketRegime.TRENDING_UP:
            # Wider TP in trends
            tp = self.base_tp * 1.5
            sl = self.base_sl
        elif regime == MarketRegime.TRENDING_DOWN:
            # Tighter in downtrends
            tp = self.base_tp
            sl = self.base_sl * 0.8
        elif regime == MarketRegime.HIGH_VOLATILITY:
            # Wider both in high vol
            tp = self.base_tp * 1.3
            sl = self.base_sl * 1.3
        else:  # RANGING
            # Tighter in ranging
            tp = self.base_tp * 0.8
            sl = self.base_sl * 0.8
        
        return tp, sl
    
    def get_position_size(
        self,
        capital: float,
        price: float,
        atr: float,
        drawdown: float = 0.0,
        confidence: float = 1.0,
    ) -> float:
        """Get ML-adjusted position size."""
        result = self.position_sizer.optimal_size(
            capital=capital,
            current_price=price,
            atr=atr,
            current_drawdown=drawdown,
            signal_confidence=confidence,
        )
        return result.quantity
    
    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._bars.clear()
        self._regime_trained = False
