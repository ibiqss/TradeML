"""
Feature Engineering Pipeline

Creates features for ML models without look-ahead bias.
All features use only past data.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
import pickle


@dataclass
class FeatureConfig:
    """Configuration for feature generation."""
    # Timeframes for multi-TF features
    timeframes: List[str] = None
    
    # Indicator periods
    rsi_period: int = 14
    atr_period: int = 14
    adx_period: int = 14
    ema_periods: List[int] = None
    volatility_window: int = 20
    volume_window: int = 20
    
    def __post_init__(self):
        if self.timeframes is None:
            self.timeframes = ['1m', '5m', '15m']
        if self.ema_periods is None:
            self.ema_periods = [9, 21, 50]


class FeaturePipeline:
    """
    Feature engineering pipeline with no look-ahead bias.
    
    All features are calculated using only historical data.
    Scaler is fitted on training data only.
    """
    
    def __init__(self, config: FeatureConfig = None):
        self.config = config or FeatureConfig()
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.feature_names: List[str] = []
    
    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate all features from OHLCV data.
        
        Args:
            df: DataFrame with columns [open, high, low, close, volume]
            
        Returns:
            DataFrame with feature columns
        """
        features = pd.DataFrame(index=df.index)
        
        # === RETURNS ===
        features['return_1'] = df['close'].pct_change(1)
        features['return_5'] = df['close'].pct_change(5)
        features['return_10'] = df['close'].pct_change(10)
        features['return_20'] = df['close'].pct_change(20)
        
        # Log returns (more stable)
        features['log_return_1'] = np.log(df['close'] / df['close'].shift(1))
        features['log_return_5'] = np.log(df['close'] / df['close'].shift(5))
        
        # === VOLATILITY ===
        features['volatility_10'] = df['close'].pct_change().rolling(10).std()
        features['volatility_20'] = df['close'].pct_change().rolling(20).std()
        features['volatility_50'] = df['close'].pct_change().rolling(50).std()
        
        # ATR (Average True Range)
        features['atr'] = self._calculate_atr(df, self.config.atr_period)
        features['atr_pct'] = features['atr'] / df['close']
        
        # === TREND ===
        # ADX (Average Directional Index)
        features['adx'] = self._calculate_adx(df, self.config.adx_period)
        
        # EMAs and distances
        for period in self.config.ema_periods:
            ema = df['close'].ewm(span=period, adjust=False).mean()
            features[f'ema_{period}'] = ema
            features[f'ema_{period}_dist'] = (df['close'] - ema) / df['close']
        
        # EMA crossover signals
        ema_fast = df['close'].ewm(span=9, adjust=False).mean()
        ema_slow = df['close'].ewm(span=21, adjust=False).mean()
        features['ema_cross'] = (ema_fast - ema_slow) / df['close']
        
        # Trend strength
        features['trend_strength'] = features['ema_cross'].rolling(10).mean()
        
        # === MOMENTUM ===
        # RSI
        features['rsi'] = self._calculate_rsi(df['close'], self.config.rsi_period)
        features['rsi_normalized'] = (features['rsi'] - 50) / 50  # Center at 0
        
        # MACD
        ema_12 = df['close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['close'].ewm(span=26, adjust=False).mean()
        features['macd'] = (ema_12 - ema_26) / df['close']
        features['macd_signal'] = features['macd'].ewm(span=9, adjust=False).mean()
        features['macd_hist'] = features['macd'] - features['macd_signal']
        
        # Rate of Change
        features['roc_5'] = df['close'].pct_change(5)
        features['roc_10'] = df['close'].pct_change(10)
        
        # === VOLUME ===
        features['volume_sma'] = df['volume'].rolling(self.config.volume_window).mean()
        features['volume_ratio'] = df['volume'] / features['volume_sma']
        features['volume_std'] = df['volume'].rolling(20).std() / features['volume_sma']
        
        # On-Balance Volume trend
        obv = ((df['close'] > df['close'].shift(1)).astype(int) * 2 - 1) * df['volume']
        features['obv_change'] = obv.rolling(10).sum() / df['volume'].rolling(10).sum()
        
        # === PRICE STRUCTURE ===
        # Bollinger Band position
        bb_mid = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        features['bb_position'] = (df['close'] - bb_mid) / (2 * bb_std)
        
        # High/Low position
        high_20 = df['high'].rolling(20).max()
        low_20 = df['low'].rolling(20).min()
        features['hl_position'] = (df['close'] - low_20) / (high_20 - low_20 + 1e-10)
        
        # Candle patterns
        features['body_size'] = (df['close'] - df['open']) / df['open']
        features['upper_shadow'] = (df['high'] - df[['close', 'open']].max(axis=1)) / df['close']
        features['lower_shadow'] = (df[['close', 'open']].min(axis=1) - df['low']) / df['close']
        
        # === REGIME INDICATORS ===
        # Volatility regime
        vol_50 = features['volatility_20'].rolling(50).mean()
        features['volatility_regime'] = features['volatility_20'] / vol_50
        
        # Trend regime (ADX based)
        features['trend_regime'] = (features['adx'] > 25).astype(int)
        
        # Store feature names
        self.feature_names = [c for c in features.columns if c not in ['timestamp']]
        
        return features
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high = df['high']
        low = df['low']
        close = df['close'].shift(1)
        
        tr1 = high - low
        tr2 = abs(high - close)
        tr3 = abs(low - close)
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        return atr
    
    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average Directional Index."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        # +DM and -DM
        plus_dm = high.diff()
        minus_dm = -low.diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        # ATR
        atr = self._calculate_atr(df, period)
        
        # +DI and -DI
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
        
        # ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(period).mean()
        
        return adx
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def fit(self, df: pd.DataFrame) -> 'FeaturePipeline':
        """
        Fit scaler on training data.
        
        Args:
            df: Training DataFrame with OHLCV data
            
        Returns:
            self
        """
        features = self.generate_features(df)
        features = features.dropna()
        
        self.scaler.fit(features[self.feature_names])
        self.is_fitted = True
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted scaler.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Scaled feature DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted. Call fit() first.")
        
        features = self.generate_features(df)
        
        # Scale
        scaled = pd.DataFrame(
            self.scaler.transform(features[self.feature_names]),
            index=features.index,
            columns=self.feature_names
        )
        
        return scaled
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)
    
    def save(self, path: str) -> None:
        """Save fitted pipeline to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'config': self.config,
                'feature_names': self.feature_names,
                'is_fitted': self.is_fitted,
            }, f)
    
    def load(self, path: str) -> 'FeaturePipeline':
        """Load fitted pipeline from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.scaler = data['scaler']
        self.config = data['config']
        self.feature_names = data['feature_names']
        self.is_fitted = data['is_fitted']
        
        return self


class TripleBarrierLabeler:
    """
    Triple Barrier Method for labeling trades.
    
    Creates labels based on:
    - Upper barrier: Take profit hit → +1
    - Lower barrier: Stop loss hit → -1
    - Vertical barrier: Time expiry → 0
    """
    
    def __init__(
        self,
        take_profit_pct: float = 0.01,
        stop_loss_pct: float = 0.01,
        max_holding_bars: int = 20
    ):
        self.take_profit = take_profit_pct
        self.stop_loss = stop_loss_pct
        self.max_holding = max_holding_bars
    
    def generate_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate labels using triple barrier method.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            Series with labels (-1, 0, 1)
        """
        labels = pd.Series(index=df.index, dtype=float)
        closes = df['close'].values
        
        for i in range(len(df) - self.max_holding):
            entry_price = closes[i]
            tp_price = entry_price * (1 + self.take_profit)
            sl_price = entry_price * (1 - self.stop_loss)
            
            # Look forward
            label = 0  # Default: time expiry
            
            for j in range(1, self.max_holding + 1):
                future_price = closes[i + j]
                
                if future_price >= tp_price:
                    label = 1  # Take profit hit
                    break
                elif future_price <= sl_price:
                    label = -1  # Stop loss hit
                    break
            
            labels.iloc[i] = label
        
        return labels
    
    def generate_labels_with_returns(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """
        Generate labels and actual returns.
        
        Returns:
            (labels, returns) tuple
        """
        labels = self.generate_labels(df)
        
        # Calculate actual returns at barrier hit
        returns = pd.Series(index=df.index, dtype=float)
        closes = df['close'].values
        
        for i in range(len(df) - self.max_holding):
            entry_price = closes[i]
            label = labels.iloc[i]
            
            if label == 1:
                returns.iloc[i] = self.take_profit
            elif label == -1:
                returns.iloc[i] = -self.stop_loss
            else:
                # Time expiry - actual return
                exit_price = closes[i + self.max_holding]
                returns.iloc[i] = (exit_price - entry_price) / entry_price
        
        return labels, returns
