"""
Signal Confidence Scorer

ML model to predict expected R-multiple for a trade setup.
Trained on historical/simulated trade outcomes.
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class TradeOutcome:
    """Record of a completed trade."""
    # Entry info
    symbol: str
    side: str
    entry_price: float
    entry_time: str
    
    # Exit info
    exit_price: float
    exit_time: str
    exit_reason: str
    
    # Results
    pnl: float
    pnl_r: float  # P&L in R-multiples
    
    # Features at entry (for training)
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class SignalPrediction:
    """Prediction result."""
    expected_r: float
    should_trade: bool
    confidence: float


class SignalConfidenceScorer:
    """
    Predicts expected R-multiple for a signal.
    
    Training:
    - Features: Setup characteristics at entry
    - Target: Actual R achieved (PnL / initial risk)
    
    Usage:
        scorer = SignalConfidenceScorer()
        scorer.load_model('models/signal_scorer.pkl')
        
        prediction = scorer.predict(features)
        if prediction.expected_r >= 0.5:
            # Good setup, trade it
    """
    
    def __init__(self, min_expected_r: float = 0.5):
        self.min_expected_r = min_expected_r
        self.model = None
        self.features = None
        self.is_loaded = False
    
    def load_model(self, model_path: str = 'models/signal_scorer.pkl'):
        """Load trained model."""
        try:
            data = joblib.load(model_path)
            self.model = data['model']
            self.features = data['features']
            self.is_loaded = True
            logger.info(f"✅ Signal Confidence Scorer loaded: {model_path}")
        except FileNotFoundError:
            logger.warning(f"Signal scorer model not found: {model_path}")
            self.is_loaded = False
        except Exception as e:
            logger.error(f"Failed to load signal scorer: {e}")
            self.is_loaded = False
    
    def predict(self, features: Dict[str, float]) -> Optional[SignalPrediction]:
        """
        Predict expected R for a signal.
        
        Args:
            features: Dict of setup features
        
        Returns:
            SignalPrediction with expected_r and should_trade
        """
        if not self.is_loaded:
            return None
        
        try:
            # Order features
            X = np.array([[features.get(f, 0) for f in self.features]])
            
            # Predict
            expected_r = float(self.model.predict(X)[0])
            
            # Confidence based on how far from threshold
            confidence = min(abs(expected_r - self.min_expected_r) / 1.0, 1.0)
            
            return SignalPrediction(
                expected_r=expected_r,
                should_trade=expected_r >= self.min_expected_r,
                confidence=confidence,
            )
            
        except Exception as e:
            logger.error(f"Signal prediction error: {e}")
            return None
    
    @staticmethod
    def extract_features(df: pd.DataFrame, squeeze_bars: int = 5) -> Dict[str, float]:
        """
        Extract features from current market state.
        
        These are the features used for prediction.
        """
        if len(df) < 100:
            return {}
        
        features = {}
        
        # Squeeze characteristics
        bb_width = (df['close'].rolling(20).std() * 2) / df['close'].rolling(20).mean()
        atr = _calculate_atr(df)
        
        features['squeeze_width'] = bb_width.iloc[-1] / atr * df['close'].iloc[-1]
        features['squeeze_duration'] = squeeze_bars
        
        # Volume
        volume_ma = df['volume'].rolling(20).mean()
        features['volume_ratio'] = df['volume'].iloc[-1] / volume_ma.iloc[-1]
        
        # Trend
        features['adx'] = _calculate_adx(df)
        
        ema_20 = df['close'].ewm(span=20).mean()
        ema_50 = df['close'].ewm(span=50).mean()
        features['trend_strength'] = (ema_20.iloc[-1] - ema_50.iloc[-1]) / ema_50.iloc[-1] * 100
        
        # Volatility
        atr_100 = df['high'].sub(df['low']).rolling(100).mean().iloc[-1]
        features['atr_percentile'] = atr / atr_100 if atr_100 > 0 else 1
        
        # Time
        from datetime import datetime
        now = datetime.utcnow()
        features['hour_utc'] = now.hour
        features['day_of_week'] = now.weekday()
        
        # Price action
        features['rsi'] = _calculate_rsi(df['close'])
        features['body_ratio'] = abs(df['close'].iloc[-1] - df['open'].iloc[-1]) / (df['high'].iloc[-1] - df['low'].iloc[-1] + 0.0001)
        
        return features


def _calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Calculate ATR."""
    high = df['high']
    low = df['low']
    close = df['close']
    
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    
    return tr.rolling(period).mean().iloc[-1]


def _calculate_adx(df: pd.DataFrame, period: int = 14) -> float:
    """Calculate ADX."""
    high = df['high']
    low = df['low']
    close = df['close']
    
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    
    smoothed_tr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / smoothed_tr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / smoothed_tr)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
    
    return dx.rolling(period).mean().iloc[-1]


def _calculate_rsi(prices: pd.Series, period: int = 14) -> float:
    """Calculate RSI."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi.iloc[-1]
