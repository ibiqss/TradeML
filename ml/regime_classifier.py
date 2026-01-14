"""
ML-Based Market Regime Classifier

Classifies market into regimes using XGBoost.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum
import pickle

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


class MarketRegime(Enum):
    """Market regime types."""
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    HIGH_VOLATILITY = "high_volatility"


@dataclass
class RegimePrediction:
    """Regime prediction with confidence."""
    regime: MarketRegime
    confidence: float
    probabilities: dict


class RegimeClassifier:
    """
    ML-based market regime classifier.
    
    Uses XGBoost (or RandomForest fallback) to classify market conditions.
    """
    
    def __init__(self, use_xgboost: bool = True):
        self.use_xgboost = use_xgboost and HAS_XGBOOST
        self.model = None
        self.is_trained = False
        self.regime_map = {
            0: MarketRegime.TRENDING_UP,
            1: MarketRegime.TRENDING_DOWN,
            2: MarketRegime.RANGING,
            3: MarketRegime.HIGH_VOLATILITY,
        }
        self.feature_names: List[str] = []
    
    def _create_training_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Create regime labels from price data.
        
        Uses rule-based labeling for training:
        - TRENDING_UP: ADX > 25, returns positive
        - TRENDING_DOWN: ADX > 25, returns negative
        - RANGING: ADX < 25, low volatility
        - HIGH_VOLATILITY: volatility > 2x average
        """
        labels = pd.Series(index=df.index, dtype=int)
        
        # Calculate indicators
        returns_20 = df['close'].pct_change(20)
        
        # ADX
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
        
        atr = tr.rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(14).mean()
        
        # Volatility
        volatility = df['close'].pct_change().rolling(20).std()
        vol_avg = volatility.rolling(50).mean()
        vol_ratio = volatility / vol_avg
        
        # Label assignment
        for i in range(50, len(df)):
            if vol_ratio.iloc[i] > 2.0:
                labels.iloc[i] = 3  # HIGH_VOLATILITY
            elif adx.iloc[i] > 25:
                if returns_20.iloc[i] > 0:
                    labels.iloc[i] = 0  # TRENDING_UP
                else:
                    labels.iloc[i] = 1  # TRENDING_DOWN
            else:
                labels.iloc[i] = 2  # RANGING
        
        return labels
    
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for regime classification."""
        features = pd.DataFrame(index=df.index)
        
        # Returns
        features['return_5'] = df['close'].pct_change(5)
        features['return_10'] = df['close'].pct_change(10)
        features['return_20'] = df['close'].pct_change(20)
        
        # Volatility
        features['volatility'] = df['close'].pct_change().rolling(20).std()
        features['volatility_ratio'] = features['volatility'] / features['volatility'].rolling(50).mean()
        
        # ATR
        high = df['high']
        low = df['low']
        close = df['close']
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        features['atr'] = tr.rolling(14).mean() / close
        
        # ADX components
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        atr_raw = tr.rolling(14).mean()
        features['plus_di'] = 100 * (plus_dm.rolling(14).mean() / atr_raw)
        features['minus_di'] = 100 * (minus_dm.rolling(14).mean() / atr_raw)
        features['adx'] = (100 * abs(features['plus_di'] - features['minus_di']) / 
                          (features['plus_di'] + features['minus_di'] + 1e-10)).rolling(14).mean()
        
        # Volume
        features['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        
        # EMA position
        ema_9 = close.ewm(span=9).mean()
        ema_21 = close.ewm(span=21).mean()
        features['ema_cross'] = (ema_9 - ema_21) / close
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        features['rsi'] = 100 - (100 / (1 + rs))
        
        self.feature_names = list(features.columns)
        
        return features
    
    def train(self, df: pd.DataFrame, test_size: float = 0.2) -> dict:
        """
        Train the regime classifier.
        
        Args:
            df: DataFrame with OHLCV data
            test_size: Fraction for test split
            
        Returns:
            Training metrics
        """
        # Prepare features and labels
        features = self._prepare_features(df)
        labels = self._create_training_labels(df)
        
        # Remove NaN
        valid_idx = features.dropna().index.intersection(labels.dropna().index)
        X = features.loc[valid_idx]
        y = labels.loc[valid_idx]
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False  # No shuffle for time series
        )
        
        # Train model
        if self.use_xgboost:
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                objective='multi:softprob',
                num_class=4,
                random_state=42,
                verbosity=0
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42
            )
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Class distribution
        regime_dist = y.value_counts().to_dict()
        
        return {
            'accuracy': accuracy,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'regime_distribution': regime_dist,
        }
    
    def predict(self, df: pd.DataFrame) -> RegimePrediction:
        """
        Predict current market regime.
        
        Args:
            df: Recent OHLCV data (at least 50 bars)
            
        Returns:
            RegimePrediction with regime and confidence
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        features = self._prepare_features(df)
        features = features.dropna()
        
        if len(features) == 0:
            return RegimePrediction(
                regime=MarketRegime.RANGING,
                confidence=0.5,
                probabilities={}
            )
        
        # Use last row
        X = features.iloc[[-1]]
        
        # Predict
        pred_class = int(self.model.predict(X)[0])
        pred_proba = self.model.predict_proba(X)[0]
        
        # Handle case where not all classes are in training data
        classes = self.model.classes_ if hasattr(self.model, 'classes_') else list(range(4))
        
        regime = self.regime_map.get(pred_class, MarketRegime.RANGING)
        
        # Get confidence for predicted class
        try:
            class_idx = list(classes).index(pred_class)
            confidence = float(pred_proba[class_idx])
        except (ValueError, IndexError):
            confidence = 0.5
        
        probabilities = {}
        for i, p in enumerate(pred_proba):
            if i < len(classes):
                class_label = int(classes[i])
                if class_label in self.regime_map:
                    probabilities[self.regime_map[class_label].value] = float(p)
        
        return RegimePrediction(
            regime=regime,
            confidence=confidence,
            probabilities=probabilities
        )
    
    def get_strategy_recommendation(self, regime: MarketRegime) -> dict:
        """
        Get strategy recommendation based on regime.
        
        Returns:
            Dict with recommended strategy and position size modifier
        """
        recommendations = {
            MarketRegime.TRENDING_UP: {
                'strategy': 'ema_cross_rsi',
                'position_modifier': 1.0,
                'action': 'aggressive_long'
            },
            MarketRegime.TRENDING_DOWN: {
                'strategy': 'ema_cross_rsi',
                'position_modifier': 0.5,
                'action': 'cautious_short'
            },
            MarketRegime.RANGING: {
                'strategy': 'bollinger_rsi',
                'position_modifier': 0.8,
                'action': 'mean_reversion'
            },
            MarketRegime.HIGH_VOLATILITY: {
                'strategy': 'bollinger_rsi',
                'position_modifier': 0.3,
                'action': 'reduce_exposure'
            },
        }
        
        return recommendations.get(regime, recommendations[MarketRegime.RANGING])
    
    def save(self, path: str) -> None:
        """Save trained model to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
                'use_xgboost': self.use_xgboost,
            }, f)
    
    def load(self, path: str) -> 'RegimeClassifier':
        """Load trained model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        self.use_xgboost = data['use_xgboost']
        
        return self
