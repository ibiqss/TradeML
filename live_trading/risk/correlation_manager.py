"""
Correlation Manager - Multi-Asset Correlation Tracking

Tracks rolling correlations between assets to:
- Limit correlated position exposure
- Adjust position sizes for correlated assets
- Prevent risk concentration

Usage:
    manager = CorrelationManager()
    manager.update_prices("BTCUSDT", 42000.0)
    manager.update_prices("ETHUSDT", 2200.0)
    
    can_trade = manager.check_correlation_limit("ETHUSDT", ["BTCUSDT"])
    multiplier = manager.get_correlation_size_multiplier("ETHUSDT", ["BTCUSDT"])
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


@dataclass
class CorrelationConfig:
    """Configuration for correlation management."""
    max_correlated_positions: int = 2  # Max positions with correlation > threshold
    correlation_threshold: float = 0.7  # Correlation threshold for filtering
    lookback_hours: int = 24  # Hours of data for correlation calculation
    min_samples: int = 100  # Minimum samples needed for correlation
    size_reduction_per_correlated: float = 0.15  # 15% size reduction per correlated position


@dataclass
class CorrelationResult:
    """Result of correlation check."""
    can_open_position: bool
    reason: str = ""
    correlation_matrix: Dict[str, Dict[str, float]] = field(default_factory=dict)
    size_multiplier: float = 1.0


class CorrelationManager:
    """
    Multi-asset correlation tracking and position limit enforcement.
    
    Features:
    - Rolling correlation calculation (24-hour window)
    - Correlation-based position limits
    - Size adjustment for correlated assets
    - Real-time correlation matrix
    """
    
    def __init__(self, config: CorrelationConfig = None):
        self.config = config or CorrelationConfig()
        
        # Price history per symbol: timestamp -> price
        self.price_history: Dict[str, List[Tuple[datetime, float]]] = defaultdict(list)
        
        # Cached correlation matrix
        self._correlation_cache: Dict[str, Dict[str, float]] = {}
        self._cache_timestamp: Optional[datetime] = None
        self._cache_ttl = timedelta(minutes=5)  # Recalculate every 5 min
    
    def update_prices(self, symbol: str, price: float, timestamp: datetime = None):
        """Update price for a symbol."""
        if timestamp is None:
            timestamp = datetime.now()
        
        self.price_history[symbol].append((timestamp, price))
        
        # Keep only last 24 hours
        cutoff = timestamp - timedelta(hours=self.config.lookback_hours)
        self.price_history[symbol] = [
            (t, p) for t, p in self.price_history[symbol] if t > cutoff
        ]
    
    def calculate_correlation(self, symbol1: str, symbol2: str) -> Optional[float]:
        """Calculate rolling correlation between two symbols."""
        if symbol1 not in self.price_history or symbol2 not in self.price_history:
            return None
        
        prices1 = self.price_history[symbol1]
        prices2 = self.price_history[symbol2]
        
        if len(prices1) < self.config.min_samples or len(prices2) < self.config.min_samples:
            return None
        
        # Align prices by timestamp (within 1-minute tolerance)
        df1 = pd.DataFrame(prices1, columns=['timestamp', 'price1'])
        df2 = pd.DataFrame(prices2, columns=['timestamp', 'price2'])
        
        df1['timestamp'] = pd.to_datetime(df1['timestamp'])
        df2['timestamp'] = pd.to_datetime(df2['timestamp'])
        
        df1 = df1.set_index('timestamp')
        df2 = df2.set_index('timestamp')
        
        # Resample to 1-minute and merge
        df1_resampled = df1.resample('1min').last()
        df2_resampled = df2.resample('1min').last()
        
        merged = pd.merge(
            df1_resampled, df2_resampled,
            left_index=True, right_index=True,
            how='inner'
        ).dropna()
        
        if len(merged) < self.config.min_samples:
            return None
        
        # Calculate returns
        returns1 = merged['price1'].pct_change().dropna()
        returns2 = merged['price2'].pct_change().dropna()
        
        if len(returns1) < 2:
            return None
        
        # Calculate correlation
        correlation = returns1.corr(returns2)
        
        return float(correlation) if not np.isnan(correlation) else None
    
    def get_correlation_matrix(self, symbols: List[str]) -> Dict[str, Dict[str, float]]:
        """Get correlation matrix for given symbols."""
        now = datetime.now()
        
        # Use cache if valid
        if (self._cache_timestamp and 
            now - self._cache_timestamp < self._cache_ttl and
            all(s in self._correlation_cache for s in symbols)):
            return self._correlation_cache
        
        # Calculate fresh
        matrix = {}
        for s1 in symbols:
            matrix[s1] = {}
            for s2 in symbols:
                if s1 == s2:
                    matrix[s1][s2] = 1.0
                elif s2 in matrix and s1 in matrix[s2]:
                    matrix[s1][s2] = matrix[s2][s1]
                else:
                    corr = self.calculate_correlation(s1, s2)
                    matrix[s1][s2] = corr if corr is not None else 0.0
        
        # Update cache
        self._correlation_cache = matrix
        self._cache_timestamp = now
        
        return matrix
    
    def check_correlation_limit(
        self,
        new_symbol: str,
        open_positions: List[str]
    ) -> CorrelationResult:
        """
        Check if opening a position would exceed correlation limits.
        
        Args:
            new_symbol: Symbol to potentially open
            open_positions: List of symbols with open positions
            
        Returns:
            CorrelationResult with decision and details
        """
        if not open_positions:
            return CorrelationResult(
                can_open_position=True,
                reason="No open positions",
                size_multiplier=1.0
            )
        
        if new_symbol in open_positions:
            return CorrelationResult(
                can_open_position=False,
                reason=f"Already have position in {new_symbol}",
                size_multiplier=0.0
            )
        
        # Count highly correlated positions
        correlated_count = 0
        all_symbols = open_positions + [new_symbol]
        matrix = self.get_correlation_matrix(all_symbols)
        
        for open_sym in open_positions:
            corr = matrix.get(new_symbol, {}).get(open_sym, 0.0)
            if abs(corr) > self.config.correlation_threshold:
                correlated_count += 1
        
        # Check limit
        if correlated_count >= self.config.max_correlated_positions:
            return CorrelationResult(
                can_open_position=False,
                reason=f"Correlation limit: {correlated_count} correlated positions (max: {self.config.max_correlated_positions})",
                correlation_matrix=matrix,
                size_multiplier=0.0
            )
        
        # Calculate size multiplier
        size_multiplier = 1.0 - (correlated_count * self.config.size_reduction_per_correlated)
        size_multiplier = max(0.5, size_multiplier)  # Minimum 50% size
        
        return CorrelationResult(
            can_open_position=True,
            reason=f"Correlation OK: {correlated_count} correlated positions",
            correlation_matrix=matrix,
            size_multiplier=size_multiplier
        )
    
    def get_correlation_size_multiplier(
        self,
        symbol: str,
        open_positions: List[str]
    ) -> float:
        """Get position size multiplier based on correlation."""
        result = self.check_correlation_limit(symbol, open_positions)
        return result.size_multiplier
    
    def get_most_correlated(self, symbol: str, candidates: List[str]) -> Optional[Tuple[str, float]]:
        """Find the most correlated symbol from candidates."""
        if not candidates:
            return None
        
        max_corr = 0.0
        most_correlated = None
        
        for candidate in candidates:
            corr = self.calculate_correlation(symbol, candidate)
            if corr is not None and abs(corr) > abs(max_corr):
                max_corr = corr
                most_correlated = candidate
        
        if most_correlated:
            return (most_correlated, max_corr)
        return None
    
    def get_status(self) -> Dict:
        """Get current correlation status."""
        symbols = list(self.price_history.keys())
        
        return {
            'tracked_symbols': symbols,
            'samples_per_symbol': {s: len(self.price_history[s]) for s in symbols},
            'correlation_matrix': self.get_correlation_matrix(symbols) if len(symbols) > 1 else {},
            'config': {
                'max_correlated_positions': self.config.max_correlated_positions,
                'correlation_threshold': self.config.correlation_threshold,
                'lookback_hours': self.config.lookback_hours
            }
        }


# Pre-configured correlation pairs for common crypto assets
KNOWN_CORRELATIONS = {
    # These are ballpark values, actual correlations are calculated dynamically
    ('BTCUSDT', 'ETHUSDT'): 0.85,
    ('BTCUSDT', 'BNBUSDT'): 0.75,
    ('BTCUSDT', 'SOLUSDT'): 0.80,
    ('ETHUSDT', 'BNBUSDT'): 0.70,
    ('ETHUSDT', 'SOLUSDT'): 0.75,
}


def get_default_correlation(symbol1: str, symbol2: str) -> float:
    """Get default correlation for a pair (used before enough data is collected)."""
    pair = tuple(sorted([symbol1, symbol2]))
    return KNOWN_CORRELATIONS.get(pair, 0.5)  # Default moderate correlation
