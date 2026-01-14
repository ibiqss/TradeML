"""
Regime Classifier Training Script

Trains XGBoost model to classify market regimes:
- TREND: Good for breakout
- RANGE: Bad for breakout
- UNCERTAIN: Skip
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import logging
from typing import List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RegimeLabeler:
    """
    Labels each bar based on FUTURE outcome.
    
    TREND: Future 10-bar high > entry + 2*ATR
    RANGE: Future 10-bar range < 0.5*ATR
    UNCERTAIN: Everything else
    """
    
    def __init__(self, forward_bars: int = 10):
        self.forward_bars = forward_bars
    
    def label(self, df: pd.DataFrame) -> pd.Series:
        """Generate regime labels."""
        labels = []
        
        # Calculate ATR
        df = self._add_atr(df)
        
        for i in range(len(df) - self.forward_bars):
            entry = df.iloc[i]['close']
            atr = df.iloc[i]['atr']
            
            future = df.iloc[i+1:i+1+self.forward_bars]
            future_high = future['high'].max()
            future_low = future['low'].min()
            future_range = future_high - future_low
            
            # Upside breakout successful
            if future_high > entry + 2 * atr:
                labels.append('TREND')
            # Downside breakout successful
            elif future_low < entry - 2 * atr:
                labels.append('TREND')
            # Low range = ranging market
            elif future_range < 0.5 * atr:
                labels.append('RANGE')
            else:
                labels.append('UNCERTAIN')
        
        # Pad last bars
        labels += ['UNCERTAIN'] * self.forward_bars
        
        return pd.Series(labels, index=df.index)
    
    def _add_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Add ATR column."""
        if 'atr' in df.columns:
            return df
        
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        df['atr'] = tr.rolling(period).mean()
        return df


class FeatureGenerator:
    """
    Generate features for regime classification.
    
    Features:
    - Trend indicators (EMA, ADX)
    - Volatility (ATR, BB width)
    - Volume profile
    - Price action
    """
    
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate all features."""
        features = pd.DataFrame(index=df.index)
        
        # === TREND ===
        features['ema_20'] = df['close'].ewm(span=20).mean()
        features['ema_50'] = df['close'].ewm(span=50).mean()
        features['ema_200'] = df['close'].ewm(span=200).mean()
        
        # EMA positions
        features['price_vs_ema20'] = (df['close'] - features['ema_20']) / features['ema_20']
        features['price_vs_ema50'] = (df['close'] - features['ema_50']) / features['ema_50']
        features['ema20_vs_ema50'] = (features['ema_20'] - features['ema_50']) / features['ema_50']
        
        # ADX
        features['adx'] = self._calculate_adx(df)
        
        # === VOLATILITY ===
        # ATR
        features['atr'] = self._calculate_atr(df)
        features['atr_pct'] = features['atr'] / df['close']
        features['atr_ratio'] = features['atr'] / features['atr'].rolling(100).mean()
        
        # Bollinger Band width
        bb_ma = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        features['bb_width'] = (bb_std * 2) / bb_ma
        features['bb_width_pct'] = features['bb_width'] / features['bb_width'].rolling(100).mean()
        
        # === VOLUME ===
        features['volume_ma'] = df['volume'].rolling(20).mean()
        features['volume_ratio'] = df['volume'] / features['volume_ma']
        
        # === MOMENTUM ===
        features['rsi'] = self._calculate_rsi(df['close'])
        
        # MACD
        ema12 = df['close'].ewm(span=12).mean()
        ema26 = df['close'].ewm(span=26).mean()
        features['macd'] = ema12 - ema26
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_hist'] = features['macd'] - features['macd_signal']
        
        # === PRICE ACTION ===
        features['body_ratio'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 0.0001)
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        
        # Recent returns
        features['return_1'] = df['close'].pct_change(1)
        features['return_5'] = df['close'].pct_change(5)
        features['return_10'] = df['close'].pct_change(10)
        
        # Drop intermediate columns
        features = features.drop(['ema_20', 'ema_50', 'ema_200', 'atr', 'volume_ma'], axis=1)
        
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
        
        smoothed_tr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / smoothed_tr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / smoothed_tr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        
        return dx.rolling(period).mean()
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ATR."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        return tr.rolling(period).mean()
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))


def train_regime_classifier(data_dir: str = 'data/historical'):
    """Main training function."""
    logger.info("Starting regime classifier training...")
    
    # Load data
    data_path = Path(data_dir)
    dfs = []
    
    for file in data_path.glob("*.csv"):
        df = pd.read_csv(file)
        df['symbol'] = file.stem.split('_')[0]
        dfs.append(df)
        logger.info(f"Loaded {file}: {len(df)} rows")
    
    if not dfs:
        logger.error("No data files found!")
        return
    
    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Total data: {len(df)} rows")
    
    # Generate features
    feature_gen = FeatureGenerator()
    features = feature_gen.generate(df)
    
    # Generate labels
    labeler = RegimeLabeler(forward_bars=10)
    labels = labeler.label(df)
    
    # Drop NaN rows
    valid_idx = features.dropna().index
    X = features.loc[valid_idx]
    y = labels.loc[valid_idx]
    
    logger.info(f"Training data: {len(X)} samples")
    logger.info(f"Label distribution:\n{y.value_counts()}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    logger.info(f"Label classes: {label_encoder.classes_}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, shuffle=False  # Time-based split
    )
    
    # Train model
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
    )
    
    logger.info("Training XGBoost...")
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Convert predictions back to labels for report
    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    logger.info(f"\n=== Results ===")
    logger.info(f"Accuracy: {accuracy:.2%}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test_labels, y_pred_labels)}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\nTop 10 Features:\n{importance.head(10)}")
    
    # Save model
    model_path = Path('models/regime_classifier.pkl')
    model_path.parent.mkdir(exist_ok=True)
    
    joblib.dump({
        'model': model,
        'features': list(X.columns),
        'label_encoder': label_encoder,
    }, model_path)
    
    logger.info(f"\nModel saved: {model_path}")
    
    return model, accuracy


if __name__ == "__main__":
    train_regime_classifier()
