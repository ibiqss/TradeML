"""
Ensemble Model Training Script

Trains XGBoost, LSTM, and Meta-Learner models for signal scoring.

Usage:
    python -m ml.training.train_ensemble --data data/historical.csv
"""

import argparse
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any
import joblib
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_historical_data(data_path: str) -> pd.DataFrame:
    """Load and prepare historical OHLCV data."""
    logger.info(f"Loading data from {data_path}")
    
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    elif data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path)
    else:
        raise ValueError(f"Unsupported format: {data_path}")
    
    # Ensure required columns
    required = ['open', 'high', 'low', 'close', 'volume']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
    
    logger.info(f"Loaded {len(df)} rows")
    return df


def create_labels(df: pd.DataFrame, forward_periods: int = 5, min_return: float = 0.005) -> pd.Series:
    """
    Create binary labels for classification.
    
    Label = 1 if price increases by min_return% in forward_periods
    """
    future_returns = df['close'].shift(-forward_periods) / df['close'] - 1
    labels = (future_returns > min_return).astype(int)
    return labels


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature DataFrame for training."""
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    features = pd.DataFrame(index=df.index)
    
    # Returns
    features['return_1'] = close.pct_change(1)
    features['return_5'] = close.pct_change(5)
    features['return_10'] = close.pct_change(10)
    
    # EMAs
    features['ema8'] = close.ewm(span=8).mean()
    features['ema21'] = close.ewm(span=21).mean()
    features['ema_diff'] = (features['ema8'] - features['ema21']) / close
    
    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    features['rsi'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    features['rsi'] /= 100  # Normalize
    
    # ATR
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    features['atr'] = tr.rolling(14).mean() / close
    
    # Bollinger Bands
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_upper = sma20 + 2 * std20
    bb_lower = sma20 - 2 * std20
    features['bb_pct'] = (close - bb_lower) / (bb_upper - bb_lower + 1e-10)
    
    # MACD
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9).mean()
    features['macd_hist'] = (macd - macd_signal) / close
    
    # Volume
    vol_sma = volume.rolling(20).mean()
    features['vol_ratio'] = volume / (vol_sma + 1e-10)
    
    # Volatility
    features['volatility'] = close.pct_change().rolling(14).std()
    
    # Drop EMAs used for calculation
    features = features.drop(['ema8', 'ema21'], axis=1)
    
    return features


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> Any:
    """Train XGBoost classifier."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        logger.warning("XGBoost not installed, using sklearn")
        from sklearn.ensemble import GradientBoostingClassifier
        
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42
        )
        model.fit(X_train, y_train)
        return model
    
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='auc',
        random_state=42
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Log feature importance
    importance = model.feature_importances_
    logger.info(f"Top features: {np.argsort(importance)[-5:]}")
    
    return model


def train_lstm(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, lookback: int = 30) -> Any:
    """Train LSTM model."""
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError:
        logger.warning("TensorFlow not installed, skipping LSTM")
        return None
    
    # Reshape for LSTM (samples, timesteps, features)
    n_features = X_train.shape[1]
    
    # Create sequences
    def create_sequences(X, y, lookback):
        X_seq, y_seq = [], []
        for i in range(lookback, len(X)):
            X_seq.append(X[i-lookback:i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)
    
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, lookback)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, lookback)
    
    if len(X_train_seq) < 100:
        logger.warning("Not enough data for LSTM training")
        return None
    
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, n_features)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=50,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0
    )
    
    return model


def train_meta_learner(xgb_probs: np.ndarray, lstm_probs: np.ndarray, y_train: np.ndarray) -> Any:
    """Train meta-learner that combines XGBoost and LSTM predictions."""
    from sklearn.linear_model import LogisticRegression
    
    # Stack predictions
    if lstm_probs is None:
        X_meta = xgb_probs.reshape(-1, 1)
    else:
        X_meta = np.column_stack([xgb_probs, lstm_probs])
    
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_meta, y_train)
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train ensemble ML models")
    parser.add_argument('--data', type=str, default='data/historical_btcusdt_1m.csv',
                        help='Path to historical data')
    parser.add_argument('--output', type=str, default='models',
                        help='Output directory for models')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set size')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = load_historical_data(args.data)
    
    # Create features and labels
    features = build_features(df)
    labels = create_labels(df)
    
    # Remove NaN rows
    valid_idx = features.dropna().index.intersection(labels.dropna().index)
    features = features.loc[valid_idx]
    labels = labels.loc[valid_idx]
    
    logger.info(f"Training samples: {len(features)}")
    
    # Time-series split (no shuffling)
    split_idx = int(len(features) * (1 - args.test_size))
    
    X_train = features.iloc[:split_idx].values
    y_train = labels.iloc[:split_idx].values
    X_val = features.iloc[split_idx:].values
    y_val = labels.iloc[split_idx:].values
    
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Train XGBoost
    logger.info("Training XGBoost...")
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
    xgb_train_probs = xgb_model.predict_proba(X_train)[:, 1]
    xgb_val_probs = xgb_model.predict_proba(X_val)[:, 1]
    
    # Evaluate XGBoost
    from sklearn.metrics import roc_auc_score, accuracy_score
    xgb_auc = roc_auc_score(y_val, xgb_val_probs)
    logger.info(f"XGBoost Val AUC: {xgb_auc:.4f}")
    
    # Save XGBoost
    joblib.dump(xgb_model, output_dir / 'ensemble_xgb.pkl')
    logger.info(f"Saved: {output_dir / 'ensemble_xgb.pkl'}")
    
    # Train LSTM
    logger.info("Training LSTM...")
    lstm_model = train_lstm(X_train, y_train, X_val, y_val)
    
    if lstm_model is not None:
        lstm_train_probs = lstm_model.predict(X_train.reshape(-1, 30, X_train.shape[1] // 30), verbose=0)[:, 0]
        lstm_val_probs = lstm_model.predict(X_val.reshape(-1, 30, X_val.shape[1] // 30), verbose=0)[:, 0]
        
        # Save LSTM
        lstm_model.save(output_dir / 'ensemble_lstm.h5')
        logger.info(f"Saved: {output_dir / 'ensemble_lstm.h5'}")
    else:
        lstm_train_probs = None
        lstm_val_probs = None
    
    # Train Meta-Learner
    logger.info("Training Meta-Learner...")
    meta_model = train_meta_learner(xgb_train_probs, lstm_train_probs, y_train)
    
    # Evaluate Meta-Learner
    if lstm_val_probs is not None:
        meta_input = np.column_stack([xgb_val_probs, lstm_val_probs])
    else:
        meta_input = xgb_val_probs.reshape(-1, 1)
    
    meta_probs = meta_model.predict_proba(meta_input)[:, 1]
    meta_auc = roc_auc_score(y_val, meta_probs)
    logger.info(f"Meta-Learner Val AUC: {meta_auc:.4f}")
    
    # Save Meta-Learner
    joblib.dump(meta_model, output_dir / 'ensemble_meta.pkl')
    logger.info(f"Saved: {output_dir / 'ensemble_meta.pkl'}")
    
    # Summary
    logger.info("\n" + "="*50)
    logger.info("TRAINING COMPLETE")
    logger.info(f"XGBoost AUC: {xgb_auc:.4f}")
    logger.info(f"Meta-Learner AUC: {meta_auc:.4f}")
    logger.info("="*50)


if __name__ == '__main__':
    main()
