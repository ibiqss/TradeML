"""
Meta-Learning Strategy Selector

ML model that predicts WHICH STRATEGY will work,
not buy/sell direction.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import pickle

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


class StrategyChoice(Enum):
    """Available strategy choices."""
    EMA_TREND = 0
    MEAN_REVERSION = 1
    BREAKOUT = 2
    NO_TRADE = 3


@dataclass
class StrategyPrediction:
    """Strategy selection prediction."""
    recommended: StrategyChoice
    confidence: float
    probabilities: Dict[str, float]
    features_used: List[str]


class MetaLearner:
    """
    Meta-Learning Strategy Selector.
    
    Core Concept:
    Instead of predicting price direction, predict which strategy
    will be profitable in current market conditions.
    
    Input Features:
    - Market: returns, volatility, volume patterns
    - Regime: trend strength, range width
    - Time: session, day of week
    - Performance: recent strategy performance
    
    Output:
    - Strategy choice: EMA_TREND, MEAN_REVERSION, BREAKOUT, NO_TRADE
    
    Custom Loss:
    Penalize wrong strategy selection proportional to resulting drawdown.
    
    Why This Works:
    - Reduces exposure in unfavorable conditions
    - Matches strategy to market regime
    - "No trade" prevents overtrading
    """
    
    def __init__(self, use_xgboost: bool = True):
        self.use_xgboost = use_xgboost and HAS_XGBOOST
        self.model = None
        self.is_trained = False
        self.feature_names: List[str] = []
        self.strategy_performance: Dict[str, List[float]] = {
            s.name: [] for s in StrategyChoice
        }
    
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for strategy selection."""
        features = pd.DataFrame(index=df.index)
        
        close = df['close']
        
        # === MARKET FEATURES ===
        # Returns at different horizons
        features['return_5'] = close.pct_change(5)
        features['return_10'] = close.pct_change(10)
        features['return_20'] = close.pct_change(20)
        
        # Volatility
        features['volatility'] = close.pct_change().rolling(20).std()
        features['volatility_regime'] = features['volatility'] / features['volatility'].rolling(50).mean()
        
        # Volume patterns
        if 'volume' in df.columns:
            features['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
            features['volume_trend'] = df['volume'].rolling(10).mean() / df['volume'].rolling(30).mean()
        
        # === TREND FEATURES ===
        # EMA cross
        ema_9 = close.ewm(span=9).mean()
        ema_21 = close.ewm(span=21).mean()
        ema_50 = close.ewm(span=50).mean()
        
        features['ema_cross_9_21'] = (ema_9 - ema_21) / close
        features['ema_cross_21_50'] = (ema_21 - ema_50) / close
        features['trend_strength'] = abs(features['ema_cross_9_21']) + abs(features['ema_cross_21_50'])
        
        # ADX (trend strength)
        features['adx'] = self._calculate_adx(df)
        
        # === RANGE FEATURES ===
        # Bollinger position
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        features['bb_position'] = (close - bb_mid) / (2 * bb_std + 1e-10)
        features['bb_width'] = (4 * bb_std) / bb_mid
        
        # Range width
        high_20 = df['high'].rolling(20).max()
        low_20 = df['low'].rolling(20).min()
        features['range_width'] = (high_20 - low_20) / close
        
        # === MOMENTUM FEATURES ===
        # RSI
        features['rsi'] = self._calculate_rsi(close)
        features['rsi_normalized'] = (features['rsi'] - 50) / 50
        
        # MACD
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        features['macd'] = (ema_12 - ema_26) / close
        
        # === TIME FEATURES ===
        if hasattr(df.index, 'hour'):
            features['hour'] = df.index.hour
            features['day_of_week'] = df.index.dayofweek
            
            # Session encoding
            features['is_london'] = ((df.index.hour >= 8) & (df.index.hour < 16)).astype(int)
            features['is_ny'] = ((df.index.hour >= 13) & (df.index.hour < 21)).astype(int)
        
        self.feature_names = list(features.columns)
        return features
    
    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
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
        
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(period).mean()
        
        return adx
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _create_labels(
        self,
        df: pd.DataFrame,
        lookahead: int = 20,
        tp_threshold: float = 0.01,
        sl_threshold: float = 0.005,
    ) -> pd.Series:
        """
        Create strategy labels based on what WOULD have worked.
        
        For each bar, determine which strategy would have been profitable
        looking ahead.
        """
        labels = pd.Series(index=df.index, dtype=int)
        close = df['close']
        
        for i in range(len(df) - lookahead):
            current_price = close.iloc[i]
            future_prices = close.iloc[i+1:i+lookahead+1]
            
            max_price = future_prices.max()
            min_price = future_prices.min()
            final_price = future_prices.iloc[-1]
            
            max_gain = (max_price - current_price) / current_price
            max_loss = (current_price - min_price) / current_price
            net_change = (final_price - current_price) / current_price
            
            # Determine best strategy
            # Trend: Good if price moves consistently in one direction
            # Mean Reversion: Good if price reverts after extreme
            # Breakout: Good if price breaks range with momentum
            # No Trade: If no clear edge
            
            adx = self._calculate_adx(df).iloc[i] if i > 20 else 25
            rsi = self._calculate_rsi(close).iloc[i] if i > 20 else 50
            
            if adx > 25 and abs(net_change) > tp_threshold:
                # Strong trend - EMA strategy works
                labels.iloc[i] = StrategyChoice.EMA_TREND.value
            elif rsi < 30 and max_gain > tp_threshold:
                # Oversold bounce - Mean reversion works
                labels.iloc[i] = StrategyChoice.MEAN_REVERSION.value
            elif rsi > 70 and max_loss > tp_threshold:
                # Overbought drop - Mean reversion works
                labels.iloc[i] = StrategyChoice.MEAN_REVERSION.value
            elif max_gain > 0.015 or max_loss > 0.015:
                # Range breakout
                labels.iloc[i] = StrategyChoice.BREAKOUT.value
            else:
                # No clear edge
                labels.iloc[i] = StrategyChoice.NO_TRADE.value
        
        return labels
    
    def train(self, df: pd.DataFrame, test_size: float = 0.2) -> Dict:
        """
        Train the meta-learner.
        
        Returns training metrics.
        """
        features = self._prepare_features(df)
        labels = self._create_labels(df)
        
        # Remove NaN rows
        valid_mask = features.notna().all(axis=1) & labels.notna()
        X = features[valid_mask]
        y = labels[valid_mask]
        
        if len(X) < 100:
            return {'error': 'Not enough data'}
        
        # Split (no shuffle for time series)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )
        
        # Train model
        if self.use_xgboost:
            self.model = xgb.XGBClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                objective='multi:softprob',
                num_class=4,
                random_state=42,
                verbosity=0,
            )
        else:
            self.model = GradientBoostingClassifier(
                n_estimators=150,
                max_depth=6,
                random_state=42,
            )
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Class distribution
        distribution = y.value_counts().to_dict()
        
        return {
            'accuracy': accuracy,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'class_distribution': distribution,
            'feature_importance': self._get_feature_importance(),
        }
    
    def _get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained model."""
        if not self.is_trained:
            return {}
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            return {name: float(imp) for name, imp in zip(self.feature_names, importance)}
        return {}
    
    def predict(self, df: pd.DataFrame) -> StrategyPrediction:
        """
        Predict best strategy for current conditions.
        """
        if not self.is_trained:
            raise ValueError("Model not trained")
        
        features = self._prepare_features(df)
        features = features.dropna()
        
        if len(features) == 0:
            return StrategyPrediction(
                recommended=StrategyChoice.NO_TRADE,
                confidence=0.5,
                probabilities={},
                features_used=self.feature_names,
            )
        
        X = features.iloc[[-1]][self.feature_names]
        
        pred_class = int(self.model.predict(X)[0])
        pred_proba = self.model.predict_proba(X)[0]
        
        recommended = StrategyChoice(pred_class)
        confidence = float(pred_proba[pred_class])
        
        probabilities = {
            StrategyChoice(i).name: float(p)
            for i, p in enumerate(pred_proba)
        }
        
        return StrategyPrediction(
            recommended=recommended,
            confidence=confidence,
            probabilities=probabilities,
            features_used=self.feature_names,
        )
    
    def update_performance(self, strategy: str, pnl: float) -> None:
        """Update strategy performance history."""
        if strategy in self.strategy_performance:
            self.strategy_performance[strategy].append(pnl)
            # Keep last 100
            if len(self.strategy_performance[strategy]) > 100:
                self.strategy_performance[strategy] = self.strategy_performance[strategy][-100:]
    
    def get_strategy_name(self, choice: StrategyChoice) -> str:
        """Map strategy choice to actual strategy name."""
        mapping = {
            StrategyChoice.EMA_TREND: 'ema_cross_rsi',
            StrategyChoice.MEAN_REVERSION: 'bollinger_rsi',
            StrategyChoice.BREAKOUT: 'breakout',
            StrategyChoice.NO_TRADE: None,
        }
        return mapping.get(choice)
    
    def save(self, path: str) -> None:
        """Save trained model."""
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
                'strategy_performance': self.strategy_performance,
            }, f)
    
    def load(self, path: str) -> 'MetaLearner':
        """Load trained model."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        self.strategy_performance = data.get('strategy_performance', {})
        
        return self
