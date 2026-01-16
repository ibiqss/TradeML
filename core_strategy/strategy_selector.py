"""
Strategy Selector

Selects the best strategy based on market regime and timeframe.
"""

import pandas as pd
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
import logging

from .strategies import (
    StrategyBase, TradeSetup, TradeSignal,
    get_momentum_for_tf,
    get_mean_reversion_for_tf,
    get_breakout_for_tf,
)
from .strategy_tracker import get_strategy_tracker

logger = logging.getLogger(__name__)


@dataclass
class StrategyScore:
    """Score for a strategy in current conditions."""
    strategy_name: str
    score: float
    reason: str


class StrategySelector:
    """
    Intelligently selects the best strategy based on:
    - Market regime (TREND, RANGE, UNCERTAIN)
    - Current volatility
    - Recent performance
    """
    
    # Regime -> Strategy priority mapping (comprehensive coverage)
    REGIME_STRATEGY_MAP = {
        # Standard regimes (uppercase)
        "TREND": ["momentum", "breakout"],
        "RANGE": ["mean_reversion", "breakout"],
        "UNCERTAIN": ["breakout", "momentum", "mean_reversion"],
        # Standard regimes (lowercase)
        "trend": ["momentum", "breakout"],
        "range": ["mean_reversion", "breakout"],
        "uncertain": ["breakout", "momentum", "mean_reversion"],
        # RegimeDetector specific outputs
        "strong_trend": ["momentum", "breakout"],
        "STRONG_TREND": ["momentum", "breakout"],
        "weak_trend": ["momentum", "mean_reversion"],
        "WEAK_TREND": ["momentum", "mean_reversion"],
        "dead": ["mean_reversion", "breakout"],
        "DEAD": ["mean_reversion", "breakout"],
        "volatile": ["breakout", "momentum"],
        "VOLATILE": ["breakout", "momentum"],
        "consolidation": ["mean_reversion", "breakout"],
        "CONSOLIDATION": ["mean_reversion", "breakout"],
    }
    
    def __init__(self, intervals: List[str] = ["1m", "3m", "5m"]):
        self.intervals = intervals
        
        # Pre-load strategies for each interval
        self.strategies: Dict[str, Dict[str, StrategyBase]] = {}
        for interval in intervals:
            self.strategies[interval] = {
                "momentum": get_momentum_for_tf(interval),
                "mean_reversion": get_mean_reversion_for_tf(interval),
                "breakout": get_breakout_for_tf(interval),
            }
        
        logger.info(f"✅ StrategySelector: {len(intervals)} TFs × 3 strategies")
    
    def select_strategy(
        self,
        df: pd.DataFrame,
        interval: str,
        regime: str = "UNCERTAIN",
        volatility: float = 0.5,
    ) -> Tuple[Optional[StrategyBase], List[StrategyScore]]:
        """
        Select the best strategy for current conditions.
        
        Returns:
            Tuple of (selected_strategy, all_scores)
        """
        if interval not in self.strategies:
            return None, []
        
        available = self.strategies[interval]
        preferred = self.REGIME_STRATEGY_MAP.get(regime, ["breakout"])
        
        scores = []
        
        for name, strategy in available.items():
            score = self._score_strategy(
                strategy, name, df, regime, volatility, preferred
            )
            scores.append(score)
        
        # Sort by score descending
        scores.sort(key=lambda s: s.score, reverse=True)
        
        if scores and scores[0].score > 0.3:
            best_name = scores[0].strategy_name
            logger.debug(f"📊 {interval} → Selected: {best_name} (score={scores[0].score:.2f})")
            return available[best_name], scores
        
        # Fallback: if no strategy scores > 0.3, use the best one anyway
        if scores:
            best_name = scores[0].strategy_name
            logger.debug(f"📊 {interval} → Fallback: {best_name} (score={scores[0].score:.2f})")
            return available[best_name], scores
        
        return None, scores
    
    def _score_strategy(
        self,
        strategy: StrategyBase,
        name: str,
        df: pd.DataFrame,
        regime: str,
        volatility: float,
        preferred: List[str],
    ) -> StrategyScore:
        """Score a strategy based on current conditions."""
        
        score = 0.5  # Base score
        reasons = []
        
        # Regime match bonus
        if name in preferred:
            priority_bonus = 0.2 * (len(preferred) - preferred.index(name))
            score += priority_bonus
            reasons.append(f"regime_match +{priority_bonus:.2f}")
        
        # Volatility adjustments
        if name == "momentum" and volatility > 0.6:
            score += 0.1
            reasons.append("high_vol +0.10")
        elif name == "mean_reversion" and volatility < 0.4:
            score += 0.1
            reasons.append("low_vol +0.10")
        elif name == "breakout" and 0.3 < volatility < 0.7:
            score += 0.1
            reasons.append("mid_vol +0.10")
        
        # Penalize mismatched strategies
        if regime == "RANGE" and name == "momentum":
            score -= 0.2
            reasons.append("range_momentum -0.20")
        
        if regime == "TREND" and name == "mean_reversion":
            score -= 0.2
            reasons.append("trend_mr -0.20")
        
        # === PHASE 7: Apply performance-based weight from tracker ===
        try:
            tracker = get_strategy_tracker()
            strategy_key = f"{name}_ema"  # Match live_bot naming convention
            
            # Check if strategy is disabled
            if not tracker.is_enabled(strategy_key):
                score = 0.0
                reasons.append("DISABLED")
            else:
                # Apply performance weight (0.5 to 1.5 multiplier)
                perf_weight = tracker.get_weight(strategy_key)
                if perf_weight > 0:
                    weight_multiplier = 0.5 + perf_weight  # Range: 0.5 to 1.5
                    score *= weight_multiplier
                    reasons.append(f"perf_weight x{weight_multiplier:.2f}")
        except Exception:
            pass  # Tracker not available, use base score
        
        return StrategyScore(
            strategy_name=name,
            score=min(1.0, max(0.0, score)),
            reason=", ".join(reasons) if reasons else "base"
        )
    
    def generate_signals_all(
        self,
        dfs: Dict[str, pd.DataFrame],
        balance: float,
        regime: str = "UNCERTAIN",
        symbol: str = "BTCUSDT",
    ) -> List[Tuple[str, TradeSetup]]:
        """
        Generate signals from all intervals using best strategy for each.
        
        Returns:
            List of (interval, TradeSetup) tuples
        """
        signals = []
        
        for interval in self.intervals:
            if interval not in dfs:
                continue
            
            df = dfs[interval]
            if df is None or len(df) < 30:
                continue
            
            # Calculate volatility
            if 'close' in df.columns:
                returns = df['close'].pct_change().dropna()
                volatility = returns.std() * 100 if len(returns) > 5 else 0.5
            else:
                volatility = 0.5
            
            # Select best strategy
            strategy, scores = self.select_strategy(
                df, interval, regime, volatility
            )
            
            if strategy is None:
                continue
            
            # Generate signal
            setup = strategy.generate_signal(df, balance, symbol)
            
            if setup:
                setup.metadata["interval"] = interval
                setup.metadata["strategy_scores"] = [
                    {"name": s.strategy_name, "score": s.score} for s in scores
                ]
                signals.append((interval, setup))
                logger.info(
                    f"📊 {interval} | {strategy.get_name()} → "
                    f"{setup.signal.value.upper()} @ {setup.entry_price:.2f}"
                )
        
        return signals
    
    def consensus_signal(
        self,
        signals: List[Tuple[str, TradeSetup]],
        min_agreement: int = 2,
    ) -> Optional[TradeSetup]:
        """
        Get consensus signal when multiple TFs agree.
        
        Args:
            signals: List of (interval, setup) from generate_signals_all
            min_agreement: Minimum TFs that must agree
            
        Returns:
            Aggregated TradeSetup if consensus reached
        """
        if len(signals) < min_agreement:
            return None
        
        # Count signal directions
        longs = [s for i, s in signals if s.signal == TradeSignal.LONG]
        shorts = [s for i, s in signals if s.signal == TradeSignal.SHORT]
        
        consensus_setups = None
        direction = None
        
        if len(longs) >= min_agreement:
            consensus_setups = longs
            direction = TradeSignal.LONG
        elif len(shorts) >= min_agreement:
            consensus_setups = shorts
            direction = TradeSignal.SHORT
        
        if consensus_setups is None:
            return None
        
        # Use the setup from largest TF (most reliable)
        # Sort by interval size (5m > 3m > 1m)
        tf_order = {"5m": 3, "3m": 2, "1m": 1}
        best_setup = max(
            [(i, s) for i, s in signals if s.signal == direction],
            key=lambda x: tf_order.get(x[0], 0)
        )[1]
        
        # Average confidence
        avg_confidence = sum(s.confidence for s in consensus_setups) / len(consensus_setups)
        best_setup.confidence = avg_confidence
        best_setup.metadata["consensus_count"] = len(consensus_setups)
        best_setup.metadata["consensus_intervals"] = [
            i for i, s in signals if s.signal == direction
        ]
        
        logger.info(
            f"🎯 CONSENSUS {direction.value.upper()} | "
            f"{len(consensus_setups)} TFs agree | conf={avg_confidence:.2f}"
        )
        
        return best_setup


# Factory function
def create_strategy_selector(intervals: List[str] = None) -> StrategySelector:
    """Create strategy selector with default intervals."""
    if intervals is None:
        intervals = ["1m", "3m", "5m"]
    return StrategySelector(intervals)
