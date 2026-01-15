"""
Ensemble ML Signal Scorer

Combines XGBoost (tabular) + LSTM (sequential) + Meta-Learner
for robust signal confidence scoring.

Usage:
    scorer = EnsembleSignalScorer()
    scorer.load_models()
    confidence = scorer.predict(df)
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class EnsemblePrediction:
    """Result from ensemble scoring."""
    confidence: float  # 0-1 probability
    xgb_prob: float
    lstm_prob: float
    meta_prob: float
    expected_r: float
    is_strong: bool


class FeatureBuilder:
    """Build features for ML models."""
    
    def __init__(self, lookback: int = 30):
        self.lookback = lookback
    
    def build_tabular_features(self, df: pd.DataFrame) -> np.ndarray:
        """Build features for XGBoost."""
        if len(df) < self.lookback:
            return None
        
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values
        
        # Price features
        returns = np.diff(close) / close[:-1]
        
        # EMAs
        ema8 = pd.Series(close).ewm(span=8).mean().values
        ema21 = pd.Series(close).ewm(span=21).mean().values
        
        # RSI
        delta = pd.Series(close).diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        # ATR
        tr = np.maximum(high - low, 
                        np.maximum(np.abs(high - np.roll(close, 1)),
                                   np.abs(low - np.roll(close, 1))))
        atr = pd.Series(tr).rolling(14).mean().values
        
        # Bollinger Bands
        sma20 = pd.Series(close).rolling(20).mean().values
        std20 = pd.Series(close).rolling(20).std().values
        bb_upper = sma20 + 2 * std20
        bb_lower = sma20 - 2 * std20
        bb_pct = (close - bb_lower) / (bb_upper - bb_lower + 1e-10)
        
        # MACD
        ema12 = pd.Series(close).ewm(span=12).mean().values
        ema26 = pd.Series(close).ewm(span=26).mean().values
        macd = ema12 - ema26
        macd_signal = pd.Series(macd).ewm(span=9).mean().values
        macd_hist = macd - macd_signal
        
        # Volume features
        vol_sma = pd.Series(volume).rolling(20).mean().values
        vol_ratio = volume / (vol_sma + 1e-10)
        
        # Latest features (last row)
        latest = len(close) - 1
        features = np.array([
            returns[-1] if len(returns) > 0 else 0,  # Last return
            (ema8[latest] - ema21[latest]) / close[latest],  # EMA diff
            rsi.iloc[latest] / 100,  # RSI normalized
            atr[latest] / close[latest],  # ATR %
            bb_pct[latest],  # BB position
            macd_hist[latest] / close[latest],  # MACD hist normalized
            vol_ratio[latest],  # Volume ratio
            np.std(returns[-14:]) if len(returns) >= 14 else 0,  # Volatility
            np.mean(returns[-5:]) if len(returns) >= 5 else 0,  # Momentum 5
            np.mean(returns[-10:]) if len(returns) >= 10 else 0,  # Momentum 10
        ])
        
        return features.reshape(1, -1)
    
    def build_sequence_features(self, df: pd.DataFrame) -> np.ndarray:
        """Build sequence features for LSTM."""
        if len(df) < self.lookback:
            return None
        
        close = df['close'].values[-self.lookback:]
        high = df['high'].values[-self.lookback:]
        low = df['low'].values[-self.lookback:]
        volume = df['volume'].values[-self.lookback:]
        
        # Normalize
        close_norm = (close - close.mean()) / (close.std() + 1e-10)
        vol_norm = (volume - volume.mean()) / (volume.std() + 1e-10)
        range_norm = (high - low) / close
        
        # Stack into sequence (lookback, features)
        sequence = np.column_stack([close_norm, vol_norm, range_norm])
        
        return sequence.reshape(1, self.lookback, 3)


class EnsembleSignalScorer:
    """
    Ensemble ML Signal Scorer.
    
    Combines:
    - XGBoost: Fast tabular model
    - LSTM: Sequential pattern model
    - Meta-Learner: Combines both predictions
    """
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.feature_builder = FeatureBuilder()
        
        self.xgb_model = None
        self.lstm_model = None
        self.meta_model = None
        
        self.loaded = False
    
    def load_models(self) -> bool:
        """Load all ensemble models."""
        try:
            import joblib
            
            # XGBoost
            xgb_path = self.models_dir / "ensemble_xgb.pkl"
            if xgb_path.exists():
                self.xgb_model = joblib.load(xgb_path)
                logger.info("✅ XGBoost model loaded")
            else:
                logger.warning(f"⚠️ XGBoost model not found: {xgb_path}")
            
            # LSTM (optional - requires tensorflow)
            lstm_path = self.models_dir / "ensemble_lstm.h5"
            if lstm_path.exists():
                try:
                    import tensorflow as tf
                    self.lstm_model = tf.keras.models.load_model(lstm_path)
                    logger.info("✅ LSTM model loaded")
                except ImportError:
                    logger.warning("⚠️ TensorFlow not installed, LSTM disabled")
            
            # Meta-Learner
            meta_path = self.models_dir / "ensemble_meta.pkl"
            if meta_path.exists():
                self.meta_model = joblib.load(meta_path)
                logger.info("✅ Meta-learner loaded")
            else:
                logger.warning(f"⚠️ Meta-learner not found: {meta_path}")
            
            self.loaded = self.xgb_model is not None
            return self.loaded
            
        except Exception as e:
            logger.error(f"❌ Error loading models: {e}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Optional[EnsemblePrediction]:
        """
        Generate ensemble prediction.
        
        Args:
            df: OHLCV DataFrame with at least 30 rows
            
        Returns:
            EnsemblePrediction with confidence scores
        """
        if not self.loaded:
            # Fallback: use existing signal scorer logic
            return self._fallback_predict(df)
        
        try:
            # Build features
            tabular_feats = self.feature_builder.build_tabular_features(df)
            if tabular_feats is None:
                return None
            
            # XGBoost prediction
            if self.xgb_model is not None:
                xgb_prob = float(self.xgb_model.predict_proba(tabular_feats)[0, 1])
            else:
                xgb_prob = 0.5
            
            # LSTM prediction (if available)
            if self.lstm_model is not None:
                seq_feats = self.feature_builder.build_sequence_features(df)
                if seq_feats is not None:
                    lstm_prob = float(self.lstm_model.predict(seq_feats, verbose=0)[0, 0])
                else:
                    lstm_prob = 0.5
            else:
                lstm_prob = 0.5
            
            # Meta-learner (if available)
            if self.meta_model is not None:
                meta_input = np.array([[xgb_prob, lstm_prob]])
                meta_prob = float(self.meta_model.predict_proba(meta_input)[0, 1])
            else:
                # Simple average fallback
                meta_prob = (xgb_prob + lstm_prob) / 2
            
            # Expected R calculation (simplified)
            expected_r = meta_prob * 2.0  # Scale 0-1 to 0-2 expected R
            
            return EnsemblePrediction(
                confidence=meta_prob,
                xgb_prob=xgb_prob,
                lstm_prob=lstm_prob,
                meta_prob=meta_prob,
                expected_r=expected_r,
                is_strong=meta_prob >= 0.6
            )
            
        except Exception as e:
            logger.error(f"Ensemble prediction error: {e}")
            return self._fallback_predict(df)
    
    def _fallback_predict(self, df: pd.DataFrame) -> Optional[EnsemblePrediction]:
        """Fallback prediction using simple indicators."""
        if len(df) < 30:
            return None
        
        close = df['close'].values
        
        # Simple momentum check
        returns_5 = (close[-1] / close[-6] - 1) if close[-6] != 0 else 0
        returns_10 = (close[-1] / close[-11] - 1) if close[-11] != 0 else 0
        
        # RSI
        delta = pd.Series(close).diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        rsi = (100 - (100 / (1 + rs))).iloc[-1]
        
        # Simple score
        score = 0.5
        if abs(returns_5) > 0.005:  # Strong momentum
            score += 0.15
        if abs(returns_10) > 0.01:
            score += 0.1
        if 30 < rsi < 70:  # Not overbought/oversold
            score += 0.1
        
        score = min(max(score, 0), 1)
        
        return EnsemblePrediction(
            confidence=score,
            xgb_prob=score,
            lstm_prob=score,
            meta_prob=score,
            expected_r=score * 1.5,
            is_strong=score >= 0.6
        )
