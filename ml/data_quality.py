"""
Data Quality & Bias Control

Ensures data integrity and prevents common trading biases.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import warnings


@dataclass
class DataQualityReport:
    """Data quality analysis report."""
    total_rows: int
    missing_count: int
    missing_pct: float
    outlier_count: int
    bad_tick_count: int
    duplicate_count: int
    gaps_detected: int
    is_clean: bool
    issues: List[str]


@dataclass
class BiasCheckResult:
    """Bias detection result."""
    survivorship_bias: bool
    lookahead_bias: bool
    selection_bias: bool
    issues: List[str]
    recommendations: List[str]


class DataQualityChecker:
    """
    Data Quality & Bias Control.
    
    Checks for:
    1. Missing data (NaN, gaps)
    2. Outliers (extreme price moves)
    3. Bad ticks (impossible prices)
    4. Duplicates
    5. Time gaps
    
    Prevents:
    - Survivorship bias
    - Look-ahead bias
    - Selection bias
    """
    
    def __init__(
        self,
        outlier_std: float = 5.0,
        max_gap_minutes: int = 60,
        max_single_move_pct: float = 0.1,  # 10% single bar
        min_price: float = 0.0001,
    ):
        self.outlier_std = outlier_std
        self.max_gap_minutes = max_gap_minutes
        self.max_single_move = max_single_move_pct
        self.min_price = min_price
    
    def check_quality(self, df: pd.DataFrame) -> DataQualityReport:
        """
        Comprehensive data quality check.
        """
        issues = []
        
        # 1. Missing data
        missing_count = df.isnull().sum().sum()
        missing_pct = missing_count / (len(df) * len(df.columns)) * 100
        
        if missing_pct > 1:
            issues.append(f"High missing data: {missing_pct:.2f}%")
        
        # 2. Outliers
        if 'close' in df.columns:
            returns = df['close'].pct_change().dropna()
            mean_ret = returns.mean()
            std_ret = returns.std()
            
            outlier_mask = abs(returns - mean_ret) > self.outlier_std * std_ret
            outlier_count = outlier_mask.sum()
            
            if outlier_count > len(df) * 0.01:
                issues.append(f"Many outliers detected: {outlier_count}")
        else:
            outlier_count = 0
        
        # 3. Bad ticks
        bad_ticks = self._detect_bad_ticks(df)
        if bad_ticks > 0:
            issues.append(f"Bad ticks detected: {bad_ticks}")
        
        # 4. Duplicates
        if isinstance(df.index, pd.DatetimeIndex):
            duplicates = df.index.duplicated().sum()
        else:
            duplicates = 0
        
        if duplicates > 0:
            issues.append(f"Duplicate timestamps: {duplicates}")
        
        # 5. Time gaps
        gaps = self._detect_gaps(df)
        if gaps > 0:
            issues.append(f"Time gaps detected: {gaps}")
        
        is_clean = len(issues) == 0
        
        return DataQualityReport(
            total_rows=len(df),
            missing_count=missing_count,
            missing_pct=missing_pct,
            outlier_count=outlier_count,
            bad_tick_count=bad_ticks,
            duplicate_count=duplicates,
            gaps_detected=gaps,
            is_clean=is_clean,
            issues=issues,
        )
    
    def _detect_bad_ticks(self, df: pd.DataFrame) -> int:
        """Detect impossible price values."""
        bad_count = 0
        
        required_cols = ['open', 'high', 'low', 'close']
        if not all(c in df.columns for c in required_cols):
            return 0
        
        # Price below minimum
        for col in required_cols:
            bad_count += (df[col] < self.min_price).sum()
        
        # High < Low (impossible)
        bad_count += (df['high'] < df['low']).sum()
        
        # Close/Open outside High-Low range
        bad_count += (df['close'] > df['high']).sum()
        bad_count += (df['close'] < df['low']).sum()
        bad_count += (df['open'] > df['high']).sum()
        bad_count += (df['open'] < df['low']).sum()
        
        # Single bar move > threshold
        if 'close' in df.columns:
            pct_change = abs(df['close'].pct_change())
            bad_count += (pct_change > self.max_single_move).sum()
        
        return int(bad_count)
    
    def _detect_gaps(self, df: pd.DataFrame) -> int:
        """Detect time gaps in data."""
        if not isinstance(df.index, pd.DatetimeIndex):
            return 0
        
        time_diffs = df.index.to_series().diff()
        median_diff = time_diffs.median()
        
        if pd.isna(median_diff):
            return 0
        
        max_allowed = pd.Timedelta(minutes=self.max_gap_minutes)
        gaps = (time_diffs > max_allowed).sum()
        
        return int(gaps)
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean data by removing/fixing issues.
        """
        result = df.copy()
        
        # Remove duplicates
        if isinstance(result.index, pd.DatetimeIndex):
            result = result[~result.index.duplicated(keep='first')]
        
        # Forward fill small gaps
        result = result.ffill(limit=5)
        
        # Remove bad ticks
        required_cols = ['open', 'high', 'low', 'close']
        if all(c in result.columns for c in required_cols):
            # Remove impossible OHLC relationships
            valid_mask = (
                (result['high'] >= result['low']) &
                (result['close'] <= result['high']) &
                (result['close'] >= result['low']) &
                (result['open'] <= result['high']) &
                (result['open'] >= result['low'])
            )
            result = result[valid_mask]
        
        # Remove extreme outliers
        if 'close' in result.columns:
            returns = result['close'].pct_change()
            outlier_mask = abs(returns) > self.max_single_move
            result = result[~outlier_mask]
        
        return result
    
    def check_bias(
        self,
        df: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
    ) -> BiasCheckResult:
        """
        Check for common trading biases.
        """
        issues = []
        recommendations = []
        
        survivorship = False
        lookahead = False
        selection = False
        
        # 1. Survivorship bias check
        # (Would need delisted assets info - simplified check)
        if len(df) > 0:
            start_price = df['close'].iloc[0] if 'close' in df.columns else 0
            end_price = df['close'].iloc[-1] if 'close' in df.columns else 0
            
            # If only rising assets, might have survivorship bias
            if end_price > start_price * 3:
                issues.append("Potential survivorship bias: only successful assets")
                recommendations.append("Include delisted/failed assets in backtest")
                survivorship = True
        
        # 2. Look-ahead bias check
        if feature_columns:
            # Check if any feature uses future data
            for col in feature_columns:
                if 'future' in col.lower() or 'forward' in col.lower():
                    issues.append(f"Look-ahead bias: {col} may use future data")
                    lookahead = True
            
            recommendations.append("Verify all features use only past data")
        
        # 3. Selection bias check
        # Check for limited date range
        if isinstance(df.index, pd.DatetimeIndex):
            date_range = (df.index[-1] - df.index[0]).days
            if date_range < 365:
                issues.append("Selection bias: Less than 1 year of data")
                recommendations.append("Use at least 2-3 years of data")
                selection = True
        
        return BiasCheckResult(
            survivorship_bias=survivorship,
            lookahead_bias=lookahead,
            selection_bias=selection,
            issues=issues,
            recommendations=recommendations,
        )


class LiquidityFilter:
    """
    Filter out low-liquidity assets.
    
    Constraints:
    - Minimum daily volume
    - Minimum market cap (if available)
    - Maximum spread
    """
    
    def __init__(
        self,
        min_daily_volume: float = 1_000_000,  # $1M
        max_spread_pct: float = 0.005,        # 0.5%
        min_bars_per_day: int = 1000,         # For 1m data
    ):
        self.min_volume = min_daily_volume
        self.max_spread = max_spread_pct
        self.min_bars = min_bars_per_day
    
    def is_liquid(
        self,
        df: pd.DataFrame,
        price_col: str = 'close',
        volume_col: str = 'volume',
    ) -> Tuple[bool, Dict]:
        """Check if asset meets liquidity requirements."""
        
        if volume_col not in df.columns:
            return True, {'note': 'No volume data'}
        
        # Calculate metrics
        avg_volume = df[volume_col].mean()
        avg_price = df[price_col].mean() if price_col in df.columns else 1
        dollar_volume = avg_volume * avg_price
        
        # Calculate spread proxy (high-low range)
        if 'high' in df.columns and 'low' in df.columns:
            spread = ((df['high'] - df['low']) / df['close']).mean()
        else:
            spread = 0
        
        # Check bars per day
        if isinstance(df.index, pd.DatetimeIndex):
            days = (df.index[-1] - df.index[0]).days + 1
            bars_per_day = len(df) / max(days, 1)
        else:
            bars_per_day = self.min_bars
        
        # Evaluate
        is_liquid = (
            dollar_volume >= self.min_volume and
            spread <= self.max_spread and
            bars_per_day >= self.min_bars * 0.8
        )
        
        metrics = {
            'dollar_volume': dollar_volume,
            'spread_pct': spread,
            'bars_per_day': bars_per_day,
            'meets_volume': dollar_volume >= self.min_volume,
            'meets_spread': spread <= self.max_spread,
            'meets_bars': bars_per_day >= self.min_bars * 0.8,
        }
        
        return is_liquid, metrics
