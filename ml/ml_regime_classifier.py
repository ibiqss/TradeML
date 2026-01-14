"""
ML Regime Classifier - Production Wrapper

Provides inference interface for trained model.
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class RegimePrediction:
    """Regime prediction result."""
    prediction: str  # TREND, RANGE, UNCERTAIN
    confidence: float  # 0-1
    probabilities: dict  # Per-class probs


class MLRegimeClassifier:
    """
    Production wrapper for trained regime model.
    
    Usage:
        classifier = MLRegimeClassifier()
        classifier.load_model('models/regime_classifier.pkl')
        
        result = classifier.predict(df)
        if result.prediction == "TREND" and result.confidence > 0.7:
            # Good to trade
    """
    
    def __init__(self):
        self.model = None
        self.features = None
        self.label_encoder = None
        self.is_loaded = False
    
    def load_model(self, model_path: str = 'models/regime_classifier.pkl'):
        """Load trained model."""
        try:
            data = joblib.load(model_path)
            self.model = data['model']
            self.features = data['features']
            self.label_encoder = data['label_encoder']
            self.is_loaded = True
            logger.info(f"✅ ML Regime Classifier loaded: {model_path}")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            self.is_loaded = False
    
    def predict(self, df: pd.DataFrame) -> Optional[RegimePrediction]:
        """
        Predict regime for current market state.
        
        Args:
            df: OHLCV DataFrame with at least 200 rows
        
        Returns:
            RegimePrediction with class and confidence
        """
        if not self.is_loaded:
            logger.warning("Model not loaded, skipping ML prediction")
            return None
        
        try:
            # Generate features
            features = self._generate_features(df)
            
            if features is None or features.isna().any():
                return None
            
            # Reshape for single prediction
            X = features.values.reshape(1, -1)
            
            # Predict
            pred_encoded = self.model.predict(X)[0]
            pred_proba = self.model.predict_proba(X)[0]
            
            # Decode
            prediction = self.label_encoder.inverse_transform([pred_encoded])[0]
            
            # Build probability dict
            classes = self.label_encoder.classes_
            probabilities = {c: float(p) for c, p in zip(classes, pred_proba)}
            
            # Confidence is probability of predicted class
            confidence = float(max(pred_proba))
            
            return RegimePrediction(
                prediction=prediction,
                confidence=confidence,
                probabilities=probabilities,
            )
            
        except Exception as e:
            logger.error(f"ML prediction error: {e}")
            return None
    
    def _generate_features(self, df: pd.DataFrame) -> Optional[pd.Series]:
        """Generate features for prediction."""
        if len(df) < 200:
            return None
        
        # Use last row
        features = {}
        
        # EMAs
        ema_20 = df['close'].ewm(span=20).mean()
        ema_50 = df['close'].ewm(span=50).mean()
        
        features['price_vs_ema20'] = (df['close'].iloc[-1] - ema_20.iloc[-1]) / ema_20.iloc[-1]
        features['price_vs_ema50'] = (df['close'].iloc[-1] - ema_50.iloc[-1]) / ema_50.iloc[-1]
        features['ema20_vs_ema50'] = (ema_20.iloc[-1] - ema_50.iloc[-1]) / ema_50.iloc[-1]
        
        # ADX
        features['adx'] = self._calculate_adx(df)
        
        # ATR
        atr = self._calculate_atr(df)
        atr_mean = self._calculate_atr(df, 100)
        features['atr_pct'] = atr / df['close'].iloc[-1]
        features['atr_ratio'] = atr / atr_mean if atr_mean > 0 else 1
        
        # BB width
        bb_ma = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        bb_width = (bb_std * 2) / bb_ma
        features['bb_width'] = bb_width.iloc[-1]
        features['bb_width_pct'] = bb_width.iloc[-1] / bb_width.rolling(100).mean().iloc[-1]
        
        # Volume
        volume_ma = df['volume'].rolling(20).mean()
        features['volume_ratio'] = df['volume'].iloc[-1] / volume_ma.iloc[-1]
        
        # RSI
        features['rsi'] = self._calculate_rsi(df['close'])
        
        # MACD
        ema12 = df['close'].ewm(span=12).mean()
        ema26 = df['close'].ewm(span=26).mean()
        macd = ema12 - ema26
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd.iloc[-1]
        features['macd_signal'] = macd_signal.iloc[-1]
        features['macd_hist'] = (macd - macd_signal).iloc[-1]
        
        # Price action
        features['body_ratio'] = abs(df['close'].iloc[-1] - df['open'].iloc[-1]) / (df['high'].iloc[-1] - df['low'].iloc[-1] + 0.0001)
        features['high_low_range'] = (df['high'].iloc[-1] - df['low'].iloc[-1]) / df['close'].iloc[-1]
        
        # Returns
        features['return_1'] = df['close'].pct_change(1).iloc[-1]
        features['return_5'] = df['close'].pct_change(5).iloc[-1]
        features['return_10'] = df['close'].pct_change(10).iloc[-1]
        
        # Order by feature list
        return pd.Series([features.get(f, 0) for f in self.features], index=self.features)
    
    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate current ADX."""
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
        adx = dx.rolling(period).mean()
        
        return adx.iloc[-1]
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate current ATR."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        return tr.rolling(period).mean().iloc[-1]
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        """Calculate current RSI."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
