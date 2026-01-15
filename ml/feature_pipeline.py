"""
Feature Engineering Pipeline

Creates features for ML models without look-ahead bias.
All features use only past data.

Enhanced with:
- SHAP-based feature selection
- RobustScaler (IQR-based, resistant to outliers)
- Correlation-based feature removal
- TimeSeriesSplit validation
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.feature_selection import RFE
import pickle
import logging
import warnings

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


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


class AdvancedFeatureSelector:
    """
    Advanced feature selection with SHAP, robust scaling, and correlation removal.
    
    Features:
    - SHAP-based feature importance
    - RobustScaler (IQR-based, resistant to outliers)
    - IQR-based outlier clipping
    - Correlation-based feature removal (>0.9 threshold)
    - TimeSeriesSplit cross-validation
    """
    
    def __init__(
        self,
        max_features: int = 30,
        correlation_threshold: float = 0.9,
        outlier_multiplier: float = 3.0,
        use_robust_scaling: bool = True,
        cv_splits: int = 5
    ):
        self.max_features = max_features
        self.correlation_threshold = correlation_threshold
        self.outlier_multiplier = outlier_multiplier
        self.use_robust_scaling = use_robust_scaling
        self.cv_splits = cv_splits
        
        self.scaler = RobustScaler() if use_robust_scaling else StandardScaler()
        self.selected_features: List[str] = []
        self.feature_importance: Dict[str, float] = {}
        self.removed_correlated: List[str] = []
        self.is_fitted = False
    
    def clip_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clip outliers using IQR method.
        
        Values outside Q1 - multiplier*IQR and Q3 + multiplier*IQR are clipped.
        """
        df_clipped = df.copy()
        
        for col in df.columns:
            if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - self.outlier_multiplier * IQR
                upper_bound = Q3 + self.outlier_multiplier * IQR
                
                df_clipped[col] = df[col].clip(lower_bound, upper_bound)
        
        return df_clipped
    
    def remove_correlated_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove highly correlated features.
        
        Keeps the first feature in each correlated pair.
        """
        corr_matrix = df.corr().abs()
        
        # Upper triangle
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find columns with correlation > threshold
        to_drop = [
            col for col in upper.columns 
            if any(upper[col] > self.correlation_threshold)
        ]
        
        self.removed_correlated = to_drop
        
        if to_drop:
            logger.info(f"Removed {len(to_drop)} correlated features: {to_drop[:5]}...")
        
        return df.drop(columns=to_drop, errors='ignore')
    
    def calculate_feature_importance(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        model=None
    ) -> Dict[str, float]:
        """
        Calculate feature importance using model-based or correlation methods.
        
        If SHAP is available and model is provided, uses SHAP values.
        Otherwise falls back to correlation-based importance.
        """
        importance = {}
        
        try:
            # Try SHAP-based importance
            import shap
            
            if model is not None:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
                
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # For binary classification
                
                importance = dict(zip(
                    X.columns,
                    np.abs(shap_values).mean(axis=0)
                ))
                logger.info("Feature importance calculated using SHAP")
            else:
                raise ImportError("Model not provided")
                
        except (ImportError, Exception) as e:
            # Fallback: correlation-based importance
            logger.info(f"SHAP not available ({str(e)[:50]}), using correlation method")
            
            for col in X.columns:
                # Absolute correlation with target
                corr = abs(X[col].corr(y))
                importance[col] = corr if not np.isnan(corr) else 0.0
        
        # Normalize to 0-1 range
        max_imp = max(importance.values()) if importance else 1
        importance = {k: v / max_imp for k, v in importance.items()}
        
        self.feature_importance = importance
        return importance
    
    def select_top_features(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        model=None
    ) -> List[str]:
        """
        Select top N features based on importance.
        """
        importance = self.calculate_feature_importance(X, y, model)
        
        # Sort by importance
        sorted_features = sorted(
            importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Select top N
        self.selected_features = [f[0] for f in sorted_features[:self.max_features]]
        
        logger.info(f"Selected {len(self.selected_features)} features")
        logger.info(f"Top 5: {self.selected_features[:5]}")
        
        return self.selected_features
    
    def fit(self, X: pd.DataFrame, y: pd.Series = None, model=None) -> 'AdvancedFeatureSelector':
        """
        Fit the feature selector.
        
        Steps:
        1. Clip outliers
        2. Remove correlated features
        3. Calculate importance and select top features
        4. Fit scaler
        """
        # 1. Clip outliers
        X_clipped = self.clip_outliers(X)
        
        # 2. Remove correlated features
        X_decorr = self.remove_correlated_features(X_clipped)
        
        # 3. Select top features (if y provided)
        if y is not None:
            selected = self.select_top_features(X_decorr, y, model)
            X_selected = X_decorr[selected]
        else:
            self.selected_features = list(X_decorr.columns)
            X_selected = X_decorr
        
        # 4. Fit scaler
        self.scaler.fit(X_selected.dropna())
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted selector.
        """
        if not self.is_fitted:
            raise ValueError("Selector not fitted. Call fit() first.")
        
        # 1. Clip outliers
        X_clipped = self.clip_outliers(X)
        
        # 2. Select features
        available = [f for f in self.selected_features if f in X_clipped.columns]
        X_selected = X_clipped[available]
        
        # 3. Scale
        X_scaled = pd.DataFrame(
            self.scaler.transform(X_selected),
            index=X_selected.index,
            columns=available
        )
        
        return X_scaled
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None, model=None) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(X, y, model)
        return self.transform(X)
    
    def get_feature_report(self) -> str:
        """Get summary report of feature selection."""
        report = """
╔══════════════════════════════════════════════════════════════╗
║              FEATURE SELECTION REPORT                        ║
╠══════════════════════════════════════════════════════════════╣
"""
        report += f"║  Total Features:     {len(self.feature_importance):>10}\n"
        report += f"║  Selected Features:  {len(self.selected_features):>10}\n"
        report += f"║  Removed (Correlated): {len(self.removed_correlated):>8}\n"
        report += f"║  Scaling:            {'Robust (IQR)' if self.use_robust_scaling else 'Standard'}\n"
        report += "╠══════════════════════════════════════════════════════════════╣\n"
        report += "║  TOP 10 FEATURES (by importance)                            ║\n"
        report += "╠══════════════════════════════════════════════════════════════╣\n"
        
        sorted_imp = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        for i, (feat, imp) in enumerate(sorted_imp[:10], 1):
            report += f"║  {i:2}. {feat[:25]:<25} {imp:.4f}\n"
        
        report += "╚══════════════════════════════════════════════════════════════╝"
        
        return report
    
    def cross_validate_features(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        model
    ) -> Dict[str, float]:
        """
        Cross-validate feature selection using TimeSeriesSplit.
        
        Returns stability metrics for each feature.
        """
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        
        feature_counts = {col: 0 for col in X.columns}
        
        for fold, (train_idx, _) in enumerate(tscv.split(X)):
            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            
            # Fit selector on this fold
            fold_selector = AdvancedFeatureSelector(
                max_features=self.max_features,
                correlation_threshold=self.correlation_threshold
            )
            fold_selector.fit(X_train, y_train, model)
            
            # Count selected features
            for feat in fold_selector.selected_features:
                feature_counts[feat] = feature_counts.get(feat, 0) + 1
        
        # Stability = % of folds where feature was selected
        stability = {
            feat: count / self.cv_splits 
            for feat, count in feature_counts.items()
        }
        
        # Only keep features selected in >50% of folds
        stable_features = [f for f, s in stability.items() if s >= 0.5]
        
        logger.info(f"Stable features (>50% folds): {len(stable_features)}")
        
        return stability
    
    def save(self, path: str) -> None:
        """Save fitted selector to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'selected_features': self.selected_features,
                'feature_importance': self.feature_importance,
                'removed_correlated': self.removed_correlated,
                'config': {
                    'max_features': self.max_features,
                    'correlation_threshold': self.correlation_threshold,
                    'outlier_multiplier': self.outlier_multiplier,
                    'use_robust_scaling': self.use_robust_scaling,
                },
                'is_fitted': self.is_fitted,
            }, f)
    
    def load(self, path: str) -> 'AdvancedFeatureSelector':
        """Load fitted selector from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.scaler = data['scaler']
        self.selected_features = data['selected_features']
        self.feature_importance = data['feature_importance']
        self.removed_correlated = data['removed_correlated']
        self.max_features = data['config']['max_features']
        self.correlation_threshold = data['config']['correlation_threshold']
        self.outlier_multiplier = data['config']['outlier_multiplier']
        self.use_robust_scaling = data['config']['use_robust_scaling']
        self.is_fitted = data['is_fitted']
        
        return self

