"""
Train Signal Confidence Scorer

Generates synthetic trades from backtest and trains model.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import logging
from typing import List, Dict, Optional
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradeSimulator:
    """
    Simulates squeeze breakout trades on historical data.
    
    For each potential entry, calculates what the outcome would have been.
    """
    
    def __init__(
        self,
        atr_stop_mult: float = 1.5,
        atr_target_mult: float = 3.0,
        max_bars: int = 20,
    ):
        self.atr_stop_mult = atr_stop_mult
        self.atr_target_mult = atr_target_mult
        self.max_bars = max_bars
    
    def simulate_trades(self, df: pd.DataFrame) -> List[Dict]:
        """
        Simulate trades and collect features + outcomes.
        
        Returns list of trade dicts with features and R achieved.
        """
        trades = []
        
        # Calculate indicators
        df = self._add_indicators(df)
        df = df.dropna().reset_index(drop=True)
        
        logger.info(f"Simulating trades on {len(df)} bars...")
        
        # Find squeeze entries
        for i in range(200, len(df) - self.max_bars - 1):
            if self._is_squeeze_entry(df, i):
                trade = self._simulate_single_trade(df, i)
                if trade:
                    trades.append(trade)
        
        logger.info(f"Generated {len(trades)} trades")
        return trades
    
    def _is_squeeze_entry(self, df: pd.DataFrame, i: int) -> bool:
        """Check if bar i is a valid squeeze entry."""
        # BB width in low percentile
        bb_pct = df.iloc[i]['bb_width_pct']
        
        # ADX showing some trend
        adx = df.iloc[i]['adx']
        
        # Volume spike
        volume_ratio = df.iloc[i]['volume_ratio']
        
        # Squeeze conditions
        is_squeeze = bb_pct < 0.6 and adx > 20 and volume_ratio > 1.2
        
        return is_squeeze
    
    def _simulate_single_trade(self, df: pd.DataFrame, entry_idx: int) -> Optional[Dict]:
        """Simulate a single trade from entry to exit."""
        entry_bar = df.iloc[entry_idx]
        entry_price = entry_bar['close']
        atr = entry_bar['atr']
        
        # Determine direction from trend
        ema_20 = entry_bar['ema_20']
        ema_50 = entry_bar['ema_50']
        
        side = "long" if ema_20 > ema_50 else "short"
        
        # Set stops
        if side == "long":
            stop_loss = entry_price - atr * self.atr_stop_mult
            take_profit = entry_price + atr * self.atr_target_mult
        else:
            stop_loss = entry_price + atr * self.atr_stop_mult
            take_profit = entry_price - atr * self.atr_target_mult
        
        risk = abs(entry_price - stop_loss)
        
        # Simulate forward
        exit_price = None
        exit_reason = None
        bars_held = 0
        
        for j in range(entry_idx + 1, min(entry_idx + self.max_bars + 1, len(df))):
            bar = df.iloc[j]
            bars_held += 1
            
            if side == "long":
                # Check stop
                if bar['low'] <= stop_loss:
                    exit_price = stop_loss
                    exit_reason = "SL"
                    break
                # Check target
                if bar['high'] >= take_profit:
                    exit_price = take_profit
                    exit_reason = "TP"
                    break
            else:
                # Short
                if bar['high'] >= stop_loss:
                    exit_price = stop_loss
                    exit_reason = "SL"
                    break
                if bar['low'] <= take_profit:
                    exit_price = take_profit
                    exit_reason = "TP"
                    break
        
        # Time exit if no SL/TP
        if exit_price is None:
            exit_price = df.iloc[entry_idx + bars_held]['close']
            exit_reason = "TIME"
        
        # Calculate R
        if side == "long":
            pnl = exit_price - entry_price
        else:
            pnl = entry_price - exit_price
        
        pnl_r = pnl / risk if risk > 0 else 0
        
        # Extract features
        features = self._extract_features(df, entry_idx)
        
        return {
            'side': side,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'exit_reason': exit_reason,
            'bars_held': bars_held,
            'pnl_r': pnl_r,
            'features': features,
        }
    
    def _extract_features(self, df: pd.DataFrame, i: int) -> Dict[str, float]:
        """Extract features at entry point."""
        bar = df.iloc[i]
        
        return {
            'squeeze_width': bar['bb_width'] / bar['atr'] * bar['close'],
            'squeeze_duration': 5,  # Simplified
            'volume_ratio': bar['volume_ratio'],
            'adx': bar['adx'],
            'trend_strength': (bar['ema_20'] - bar['ema_50']) / bar['ema_50'] * 100,
            'atr_percentile': bar['atr_ratio'],
            'hour_utc': i % 24,  # Simplified
            'day_of_week': (i // 288) % 7,
            'rsi': bar['rsi'],
            'body_ratio': bar['body_ratio'],
            'bb_width_pct': bar['bb_width_pct'],
        }
    
    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all required indicators."""
        # EMAs
        df['ema_20'] = df['close'].ewm(span=20).mean()
        df['ema_50'] = df['close'].ewm(span=50).mean()
        
        # ATR
        high = df['high']
        low = df['low']
        close = df['close']
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()
        df['atr_ratio'] = df['atr'] / df['atr'].rolling(100).mean()
        
        # BB width
        bb_ma = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_width'] = (bb_std * 2) / bb_ma
        df['bb_width_pct'] = df['bb_width'] / df['bb_width'].rolling(100).mean()
        
        # Volume
        df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        
        # ADX
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        smoothed_tr = tr.rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / smoothed_tr)
        minus_di = 100 * (minus_dm.rolling(14).mean() / smoothed_tr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        df['adx'] = dx.rolling(14).mean()
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Body ratio
        df['body_ratio'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 0.0001)
        
        return df


def train_signal_scorer(data_dir: str = 'data/historical'):
    """Main training function."""
    logger.info("Starting signal confidence scorer training...")
    
    # Load data - use any 5m files available
    data_path = Path(data_dir)
    dfs = []
    
    # Try 180d files first, fallback to any 5m files
    pattern = "*_5m.csv"
    for file in data_path.glob(pattern):
        df = pd.read_csv(file)
        dfs.append(df)
        logger.info(f"Loaded {file}: {len(df)} rows")
    
    if not dfs:
        logger.error("No 5m data files found!")
        return
    
    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Total data: {len(df)} rows")
    
    # Simulate trades
    simulator = TradeSimulator()
    trades = simulator.simulate_trades(df)
    
    if len(trades) < 100:
        logger.warning(f"Only {len(trades)} trades, need more data")
    
    # Prepare training data
    feature_names = list(trades[0]['features'].keys())
    X = np.array([[t['features'][f] for f in feature_names] for t in trades])
    y = np.array([t['pnl_r'] for t in trades])
    
    logger.info(f"Training data: {len(X)} samples")
    logger.info(f"R distribution: mean={y.mean():.2f}, std={y.std():.2f}")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train
    model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    
    logger.info("Training XGBoost regressor...")
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mae = np.abs(y_test - y_pred).mean()
    
    # How good at filtering?
    threshold = 0.5
    above_threshold = y_test >= threshold
    predicted_above = y_pred >= threshold
    
    # Precision: of signals we'd take, how many are actually good?
    if predicted_above.sum() > 0:
        precision = (above_threshold & predicted_above).sum() / predicted_above.sum()
    else:
        precision = 0
    
    # Recall: of good signals, how many do we catch?
    if above_threshold.sum() > 0:
        recall = (above_threshold & predicted_above).sum() / above_threshold.sum()
    else:
        recall = 0
    
    logger.info(f"\n=== Results ===")
    logger.info(f"MAE: {mae:.3f} R")
    logger.info(f"Precision (R>=0.5): {precision:.1%}")
    logger.info(f"Recall (R>=0.5): {recall:.1%}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\nFeature Importance:\n{importance}")
    
    # Save
    model_path = Path('models/signal_scorer.pkl')
    joblib.dump({
        'model': model,
        'features': feature_names,
    }, model_path)
    
    logger.info(f"\nModel saved: {model_path}")
    
    return model


if __name__ == "__main__":
    train_signal_scorer()
