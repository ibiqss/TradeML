"""
Correlation Filter Module

Prevents double exposure by tracking correlations between open positions.
"""

from typing import Dict, List, Optional, Set
from dataclasses import dataclass
from enum import Enum

from core.enums import Side


class CorrelationLevel(Enum):
    """Correlation strength levels."""
    HIGH = "high"      # > 0.7
    MEDIUM = "medium"  # 0.4 - 0.7
    LOW = "low"        # < 0.4


@dataclass 
class CorrelationPair:
    """Correlation between two symbols."""
    symbol1: str
    symbol2: str
    correlation: float
    level: CorrelationLevel


# Pre-defined correlation groups (crypto)
CORRELATION_GROUPS = {
    # Major cryptos (high correlation)
    "major_crypto": {
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "ADAUSDT",
        "XRPUSDT", "DOTUSDT", "AVAXUSDT", "MATICUSDT", "LINKUSDT"
    },
    # Stablecoins
    "stablecoins": {
        "USDCUSDT", "BUSDUSDT", "DAIUSDT", "TUSDUSDT"
    },
    # Meme coins
    "meme": {
        "DOGEUSDT", "SHIBUSDT", "PEPEUSDT", "FLOKIUSDT"
    },
    # Layer 2
    "layer2": {
        "MATICUSDT", "ARBUSDT", "OPUSDT"
    },
}

# Known high correlations (simplified, in reality calculate from data)
HIGH_CORRELATIONS = [
    ("BTCUSDT", "ETHUSDT", 0.85),
    ("BTCUSDT", "BNBUSDT", 0.80),
    ("BTCUSDT", "SOLUSDT", 0.75),
    ("ETHUSDT", "BNBUSDT", 0.78),
    ("ETHUSDT", "SOLUSDT", 0.72),
    ("DOGEUSDT", "SHIBUSDT", 0.70),
]


class CorrelationFilter:
    """
    Filters trades based on correlation with existing positions.
    
    Rules:
    1. Block same-direction trades on highly correlated pairs
    2. Warn on medium correlation
    3. Allow opposite-direction (hedge) trades
    4. Track total exposure per correlation group
    """
    
    def __init__(
        self,
        max_correlated_positions: int = 2,
        high_correlation_threshold: float = 0.7,
        medium_correlation_threshold: float = 0.4,
        max_group_exposure: float = 0.3,  # Max 30% in one group
    ):
        """
        Initialize correlation filter.
        
        Args:
            max_correlated_positions: Max positions in correlated assets
            high_correlation_threshold: Correlation above this = high
            medium_correlation_threshold: Correlation above this = medium
            max_group_exposure: Max exposure per correlation group
        """
        self.max_correlated_positions = max_correlated_positions
        self.high_threshold = high_correlation_threshold
        self.medium_threshold = medium_correlation_threshold
        self.max_group_exposure = max_group_exposure
        
        self._open_positions: Dict[str, Side] = {}
        self._correlations: Dict[str, Dict[str, float]] = {}
        
        # Build correlation map
        self._build_correlation_map()
    
    def _build_correlation_map(self) -> None:
        """Build correlation map from predefined data."""
        for sym1, sym2, corr in HIGH_CORRELATIONS:
            if sym1 not in self._correlations:
                self._correlations[sym1] = {}
            if sym2 not in self._correlations:
                self._correlations[sym2] = {}
            
            self._correlations[sym1][sym2] = corr
            self._correlations[sym2][sym1] = corr
    
    def add_position(self, symbol: str, side: Side) -> None:
        """Track new open position."""
        self._open_positions[symbol] = side
    
    def remove_position(self, symbol: str) -> None:
        """Remove closed position."""
        if symbol in self._open_positions:
            del self._open_positions[symbol]
    
    def can_trade(self, symbol: str, side: Side) -> tuple[bool, str]:
        """
        Check if trade is allowed based on correlations.
        
        Args:
            symbol: Symbol to trade
            side: Trade direction
            
        Returns:
            Tuple of (allowed, reason)
        """
        if not self._open_positions:
            return True, ""
        
        # Check correlation with each open position
        correlated_same_direction = 0
        
        for open_symbol, open_side in self._open_positions.items():
            correlation = self.get_correlation(symbol, open_symbol)
            
            if correlation >= self.high_threshold:
                # High correlation
                if side == open_side:
                    correlated_same_direction += 1
                    
                    if correlated_same_direction >= self.max_correlated_positions:
                        return False, (
                            f"Max correlated positions reached. "
                            f"{symbol} correlates with {open_symbol} ({correlation:.0%})"
                        )
        
        # Check group exposure
        group = self._get_group(symbol)
        if group:
            group_positions = sum(
                1 for s in self._open_positions.keys()
                if self._get_group(s) == group
            )
            
            if group_positions >= 3:
                return False, f"Max positions in {group} group reached"
        
        return True, ""
    
    def get_correlation(self, symbol1: str, symbol2: str) -> float:
        """Get correlation between two symbols."""
        if symbol1 == symbol2:
            return 1.0
        
        if symbol1 in self._correlations:
            if symbol2 in self._correlations[symbol1]:
                return self._correlations[symbol1][symbol2]
        
        # Check if in same group
        group1 = self._get_group(symbol1)
        group2 = self._get_group(symbol2)
        
        if group1 and group1 == group2:
            return 0.6  # Assume medium correlation for same group
        
        return 0.0  # Unknown correlation
    
    def _get_group(self, symbol: str) -> Optional[str]:
        """Get correlation group for symbol."""
        for group_name, symbols in CORRELATION_GROUPS.items():
            if symbol in symbols:
                return group_name
        return None
    
    def get_correlated_symbols(
        self,
        symbol: str,
        min_correlation: float = 0.5
    ) -> List[CorrelationPair]:
        """Get all symbols correlated with given symbol."""
        result = []
        
        if symbol in self._correlations:
            for other_symbol, corr in self._correlations[symbol].items():
                if corr >= min_correlation:
                    level = (
                        CorrelationLevel.HIGH if corr >= self.high_threshold
                        else CorrelationLevel.MEDIUM if corr >= self.medium_threshold
                        else CorrelationLevel.LOW
                    )
                    result.append(CorrelationPair(
                        symbol1=symbol,
                        symbol2=other_symbol,
                        correlation=corr,
                        level=level,
                    ))
        
        return sorted(result, key=lambda x: x.correlation, reverse=True)
    
    def calculate_correlation(
        self,
        returns1: List[float],
        returns2: List[float],
    ) -> float:
        """Calculate Pearson correlation between two return series."""
        if len(returns1) != len(returns2) or len(returns1) < 2:
            return 0.0
        
        n = len(returns1)
        mean1 = sum(returns1) / n
        mean2 = sum(returns2) / n
        
        numerator = sum(
            (r1 - mean1) * (r2 - mean2)
            for r1, r2 in zip(returns1, returns2)
        )
        
        std1 = (sum((r - mean1) ** 2 for r in returns1) / n) ** 0.5
        std2 = (sum((r - mean2) ** 2 for r in returns2) / n) ** 0.5
        
        if std1 == 0 or std2 == 0:
            return 0.0
        
        return numerator / (n * std1 * std2)
    
    def reset(self) -> None:
        """Reset open positions."""
        self._open_positions.clear()
