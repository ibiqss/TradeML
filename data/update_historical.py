"""
Update historical data from Binance API.

Enhanced with DataValidator for data quality checks.

Usage:
    python update_historical.py
"""

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def update_historical_data(
    symbol: str = "BTCUSDT",
    intervals: list = ["1m", "3m", "5m"],
    days: int = 7,
    output_dir: str = "data/historical"
):
    """Download recent historical data from Binance."""
    
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'}
    })
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    since = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
    
    for interval in intervals:
        try:
            logger.info(f"Fetching {symbol} {interval}...")
            
            all_candles = []
            current_since = since
            
            while True:
                candles = exchange.fetch_ohlcv(
                    symbol.replace("USDT", "/USDT"),
                    timeframe=interval,
                    since=current_since,
                    limit=1000
                )
                
                if not candles:
                    break
                
                all_candles.extend(candles)
                current_since = candles[-1][0] + 1
                
                if len(candles) < 1000:
                    break
                    
                logger.info(f"  Fetched {len(all_candles)} candles so far...")
            
            # Create DataFrame
            df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
            
            # Validate data
            validator = DataValidator()
            is_valid, issues = validator.validate(df)
            
            if not is_valid:
                logger.warning(f"⚠️ Data validation issues: {issues}")
                df = validator.auto_fix(df)
            
            # Save
            filename = f"{symbol}_{interval}.csv"
            filepath = output_path / filename
            df.to_csv(filepath, index=False)
            
            logger.info(f"✅ Saved {len(df)} candles to {filepath}")
            logger.info(f"   Range: {df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}")
            
        except Exception as e:
            logger.error(f"❌ Error fetching {symbol} {interval}: {e}")


class DataValidator:
    """
    Data quality validation for OHLCV data.
    
    Features:
    - Freshness validation (staleness alerts)
    - Look-ahead bias detection
    - Data integrity checks (OHLC validation)
    - Missing data detection
    - Outlier detection
    """
    
    def __init__(
        self,
        max_stale_minutes: int = 5,
        max_gap_bars: int = 3,
        outlier_std_threshold: float = 5.0
    ):
        self.max_stale_minutes = max_stale_minutes
        self.max_gap_bars = max_gap_bars
        self.outlier_std_threshold = outlier_std_threshold
    
    def check_freshness(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """
        Check if data is fresh (not stale).
        
        Returns:
            (is_fresh, message)
        """
        if df.empty or 'timestamp' not in df.columns:
            return False, "Empty data or no timestamp column"
        
        last_timestamp = pd.to_datetime(df['timestamp'].iloc[-1])
        age_minutes = (datetime.now() - last_timestamp.replace(tzinfo=None)).total_seconds() / 60
        
        if age_minutes > self.max_stale_minutes:
            return False, f"Data is stale: {age_minutes:.1f} min old (max: {self.max_stale_minutes})"
        
        return True, f"Data is fresh: {age_minutes:.1f} min old"
    
    def check_ohlc_integrity(self, df: pd.DataFrame) -> Tuple[bool, List[int]]:
        """
        Check OHLC data integrity.
        
        Rules:
        - high >= max(open, close)
        - low <= min(open, close)
        - high >= low
        
        Returns:
            (is_valid, list of invalid row indices)
        """
        invalid_rows = []
        
        for i, row in df.iterrows():
            issues = []
            
            if row['high'] < row['low']:
                issues.append("high < low")
            
            if row['high'] < max(row['open'], row['close']):
                issues.append("high < max(open, close)")
            
            if row['low'] > min(row['open'], row['close']):
                issues.append("low > min(open, close)")
            
            if issues:
                invalid_rows.append(i)
        
        return len(invalid_rows) == 0, invalid_rows
    
    def check_missing_data(self, df: pd.DataFrame, interval_minutes: int = 5) -> Tuple[bool, List[datetime]]:
        """
        Check for missing bars/gaps in data.
        
        Returns:
            (no_gaps, list of missing timestamps)
        """
        if 'timestamp' not in df.columns or len(df) < 2:
            return True, []
        
        df_sorted = df.sort_values('timestamp')
        timestamps = pd.to_datetime(df_sorted['timestamp'])
        
        expected_gap = timedelta(minutes=interval_minutes)
        max_allowed_gap = expected_gap * self.max_gap_bars
        
        missing = []
        
        for i in range(1, len(timestamps)):
            gap = timestamps.iloc[i] - timestamps.iloc[i-1]
            
            if gap > max_allowed_gap:
                missing.append(timestamps.iloc[i-1])
        
        return len(missing) == 0, missing
    
    def detect_outliers(self, df: pd.DataFrame) -> Tuple[bool, List[int]]:
        """
        Detect price outliers using standard deviation.
        
        Returns:
            (no_outliers, list of outlier row indices)
        """
        outlier_rows = []
        
        # Check price changes
        df_copy = df.copy()
        df_copy['pct_change'] = df_copy['close'].pct_change().abs()
        
        mean_change = df_copy['pct_change'].mean()
        std_change = df_copy['pct_change'].std()
        
        threshold = mean_change + self.outlier_std_threshold * std_change
        
        outliers = df_copy[df_copy['pct_change'] > threshold].index.tolist()
        
        return len(outliers) == 0, outliers
    
    def detect_look_ahead_bias(
        self, 
        features: pd.DataFrame, 
        target: pd.Series,
        max_correlation: float = 0.7
    ) -> Tuple[bool, List[str]]:
        """
        Detect potential look-ahead bias in features.
        
        Checks if features correlate too highly with future target values.
        
        Returns:
            (no_bias, list of suspicious feature names)
        """
        suspicious = []
        
        # Shift target back by 1 (simulating future knowledge)
        future_target = target.shift(-1)
        
        for col in features.columns:
            try:
                corr = features[col].corr(future_target)
                if abs(corr) > max_correlation:
                    suspicious.append(f"{col} (corr={corr:.2f})")
            except:
                pass
        
        return len(suspicious) == 0, suspicious
    
    def validate(self, df: pd.DataFrame) -> Tuple[bool, Dict]:
        """
        Run all validation checks.
        
        Returns:
            (is_valid, dict of issues)
        """
        issues = {}
        is_valid = True
        
        # Freshness
        fresh, msg = self.check_freshness(df)
        if not fresh:
            issues['freshness'] = msg
            is_valid = False
        
        # OHLC integrity
        ohlc_valid, invalid_rows = self.check_ohlc_integrity(df)
        if not ohlc_valid:
            issues['ohlc_integrity'] = f"{len(invalid_rows)} invalid rows"
            is_valid = False
        
        # Missing data
        no_gaps, missing = self.check_missing_data(df)
        if not no_gaps:
            issues['missing_data'] = f"{len(missing)} gaps detected"
            is_valid = False
        
        # Outliers
        no_outliers, outliers = self.detect_outliers(df)
        if not no_outliers:
            issues['outliers'] = f"{len(outliers)} outliers detected"
            is_valid = False
        
        return is_valid, issues
    
    def auto_fix(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Attempt to auto-fix common data issues.
        
        Fixes:
        - Missing OHLC values (forward fill)
        - Outliers (clip to 5σ)
        - OHLC integrity (adjust high/low)
        """
        df_fixed = df.copy()
        
        # Forward fill missing values
        df_fixed = df_fixed.fillna(method='ffill')
        
        # Fix OHLC integrity
        for i in range(len(df_fixed)):
            row = df_fixed.iloc[i]
            
            # Ensure high >= max(open, close)
            if row['high'] < max(row['open'], row['close']):
                df_fixed.iloc[i, df_fixed.columns.get_loc('high')] = max(row['open'], row['close'])
            
            # Ensure low <= min(open, close)
            if row['low'] > min(row['open'], row['close']):
                df_fixed.iloc[i, df_fixed.columns.get_loc('low')] = min(row['open'], row['close'])
        
        # Clip outliers
        for col in ['open', 'high', 'low', 'close']:
            mean_val = df_fixed[col].mean()
            std_val = df_fixed[col].std()
            lower = mean_val - self.outlier_std_threshold * std_val
            upper = mean_val + self.outlier_std_threshold * std_val
            df_fixed[col] = df_fixed[col].clip(lower, upper)
        
        logger.info("✅ Auto-fixed data quality issues")
        
        return df_fixed
    
    def get_validation_report(self, df: pd.DataFrame) -> str:
        """Get detailed validation report."""
        is_valid, issues = self.validate(df)
        
        report = """
╔══════════════════════════════════════════════════════════════╗
║              DATA VALIDATION REPORT                          ║
╠══════════════════════════════════════════════════════════════╣
"""
        report += f"║  Status:           {'✅ VALID' if is_valid else '❌ INVALID'}\n"
        report += f"║  Total Rows:       {len(df):>10}\n"
        
        if 'timestamp' in df.columns:
            report += f"║  First Row:        {df['timestamp'].iloc[0]}\n"
            report += f"║  Last Row:         {df['timestamp'].iloc[-1]}\n"
        
        if issues:
            report += "╠══════════════════════════════════════════════════════════════╣\n"
            report += "║  ISSUES FOUND                                                ║\n"
            report += "╠══════════════════════════════════════════════════════════════╣\n"
            
            for issue_type, description in issues.items():
                report += f"║  • {issue_type}: {description}\n"
        
        report += "╚══════════════════════════════════════════════════════════════╝"
        
        return report


if __name__ == "__main__":
    symbols = ["BTCUSDT", "ETHUSDT"]
    intervals = ["15m", "1h"]  # HTF only
    
    for symbol in symbols:
        update_historical_data(symbol, intervals, days=30)
    
    print("\n✅ Data update complete!")

