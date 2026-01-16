"""
Strategy Performance Tracker

Tracks real-time performance metrics for each strategy
and provides dynamic strategy weighting based on recent performance.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from collections import defaultdict
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class StrategyMetrics:
    """Performance metrics for a single strategy."""
    strategy_name: str
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    total_r: float = 0.0
    max_win: float = 0.0
    max_loss: float = 0.0
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    last_trade_time: Optional[datetime] = None
    
    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades
    
    @property
    def avg_r(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.total_r / self.total_trades
    
    @property
    def profit_factor(self) -> float:
        wins = sum(1 for _ in range(self.winning_trades))
        losses = sum(1 for _ in range(self.losing_trades))
        if losses == 0:
            return float('inf') if wins > 0 else 0.0
        return abs(self.total_pnl) / (abs(self.max_loss) * losses + 0.001)
    
    @property
    def expectancy(self) -> float:
        """Expected R per trade."""
        if self.total_trades == 0:
            return 0.0
        return self.avg_r
    
    def to_dict(self) -> dict:
        return {
            'strategy': self.strategy_name,
            'trades': self.total_trades,
            'win_rate': f"{self.win_rate:.1%}",
            'avg_r': f"{self.avg_r:.2f}",
            'total_pnl': f"${self.total_pnl:,.2f}",
            'max_win_streak': self.max_consecutive_wins,
            'max_loss_streak': self.max_consecutive_losses,
        }


class StrategyPerformanceTracker:
    """
    Tracks and manages strategy performance for dynamic weighting.
    
    Features:
    - Real-time metrics per strategy
    - Rolling window performance (last 20 trades)
    - Dynamic weight calculation based on performance
    - Automatic strategy disabling when underperforming
    """
    
    MIN_TRADES_FOR_WEIGHT = 5  # Minimum trades before weighting applies
    DISABLE_WIN_RATE_THRESHOLD = 0.40  # Disable if win rate below this
    LOOKBACK_TRADES = 20  # Rolling window for recent performance
    
    def __init__(self):
        self.strategies: Dict[str, StrategyMetrics] = {}
        self.trade_history: Dict[str, List[dict]] = defaultdict(list)
        self.disabled_strategies: set = set()
        self._weights: Dict[str, float] = {}
        
    def record_trade(
        self,
        strategy_name: str,
        pnl: float,
        r_multiple: float,
        entry_time: datetime,
        exit_time: datetime,
        side: str,
        symbol: str,
    ):
        """Record a completed trade for a strategy."""
        if strategy_name not in self.strategies:
            self.strategies[strategy_name] = StrategyMetrics(strategy_name=strategy_name)
        
        metrics = self.strategies[strategy_name]
        metrics.total_trades += 1
        metrics.total_pnl += pnl
        metrics.total_r += r_multiple
        metrics.last_trade_time = exit_time
        
        is_win = r_multiple > 0
        
        if is_win:
            metrics.winning_trades += 1
            metrics.max_win = max(metrics.max_win, pnl)
            metrics.consecutive_wins += 1
            metrics.consecutive_losses = 0
            metrics.max_consecutive_wins = max(metrics.max_consecutive_wins, metrics.consecutive_wins)
        else:
            metrics.losing_trades += 1
            metrics.max_loss = min(metrics.max_loss, pnl)
            metrics.consecutive_losses += 1
            metrics.consecutive_wins = 0
            metrics.max_consecutive_losses = max(metrics.max_consecutive_losses, metrics.consecutive_losses)
        
        # Record to history
        self.trade_history[strategy_name].append({
            'pnl': pnl,
            'r': r_multiple,
            'entry_time': entry_time,
            'exit_time': exit_time,
            'side': side,
            'symbol': symbol,
            'is_win': is_win,
        })
        
        # Keep only last N trades
        if len(self.trade_history[strategy_name]) > 100:
            self.trade_history[strategy_name] = self.trade_history[strategy_name][-100:]
        
        # Update weights
        self._update_weights()
        
        # Check for disable conditions
        self._check_disable_conditions(strategy_name)
        
        logger.info(f"📊 {strategy_name}: Trade recorded | R={r_multiple:.2f} | WR={metrics.win_rate:.1%}")
    
    def _update_weights(self):
        """Calculate dynamic weights based on recent performance."""
        weights = {}
        total_score = 0
        
        for name, metrics in self.strategies.items():
            if name in self.disabled_strategies:
                weights[name] = 0.0
                continue
                
            if metrics.total_trades < self.MIN_TRADES_FOR_WEIGHT:
                # Not enough trades, use default weight
                weights[name] = 1.0
                total_score += 1.0
                continue
            
            # Get recent performance
            recent_trades = self.trade_history[name][-self.LOOKBACK_TRADES:]
            if len(recent_trades) < 3:
                weights[name] = 1.0
                total_score += 1.0
                continue
            
            # Calculate rolling metrics
            recent_wins = sum(1 for t in recent_trades if t['is_win'])
            recent_r = sum(t['r'] for t in recent_trades)
            recent_wr = recent_wins / len(recent_trades)
            recent_avg_r = recent_r / len(recent_trades)
            
            # Score based on: win_rate * avg_r (expectancy proxy)
            score = max(0.1, recent_wr * max(0.5, 1 + recent_avg_r))
            weights[name] = score
            total_score += score
        
        # Normalize weights
        if total_score > 0:
            for name in weights:
                weights[name] = weights[name] / total_score
        
        self._weights = weights
    
    def _check_disable_conditions(self, strategy_name: str):
        """Check if strategy should be disabled due to poor performance."""
        metrics = self.strategies[strategy_name]
        
        # Need minimum trades
        if metrics.total_trades < 10:
            return
        
        # Check recent win rate
        recent_trades = self.trade_history[strategy_name][-self.LOOKBACK_TRADES:]
        if len(recent_trades) >= 10:
            recent_wins = sum(1 for t in recent_trades if t['is_win'])
            recent_wr = recent_wins / len(recent_trades)
            
            if recent_wr < self.DISABLE_WIN_RATE_THRESHOLD:
                if strategy_name not in self.disabled_strategies:
                    self.disabled_strategies.add(strategy_name)
                    logger.warning(f"⚠️ {strategy_name} DISABLED: Win rate {recent_wr:.1%} < {self.DISABLE_WIN_RATE_THRESHOLD:.0%}")
            else:
                # Re-enable if performance improved
                if strategy_name in self.disabled_strategies:
                    self.disabled_strategies.remove(strategy_name)
                    logger.info(f"✅ {strategy_name} RE-ENABLED: Win rate improved to {recent_wr:.1%}")
    
    def get_weight(self, strategy_name: str) -> float:
        """Get the dynamic weight for a strategy."""
        if strategy_name in self.disabled_strategies:
            return 0.0
        return self._weights.get(strategy_name, 1.0)
    
    def is_enabled(self, strategy_name: str) -> bool:
        """Check if strategy is enabled."""
        return strategy_name not in self.disabled_strategies
    
    def get_all_metrics(self) -> List[dict]:
        """Get metrics for all strategies."""
        return [m.to_dict() for m in self.strategies.values()]
    
    def get_summary(self) -> dict:
        """Get overall performance summary."""
        total_trades = sum(m.total_trades for m in self.strategies.values())
        total_pnl = sum(m.total_pnl for m in self.strategies.values())
        total_wins = sum(m.winning_trades for m in self.strategies.values())
        
        return {
            'total_strategies': len(self.strategies),
            'disabled_strategies': len(self.disabled_strategies),
            'total_trades': total_trades,
            'overall_win_rate': f"{total_wins/total_trades:.1%}" if total_trades > 0 else "N/A",
            'total_pnl': f"${total_pnl:,.2f}",
            'weights': {k: f"{v:.1%}" for k, v in self._weights.items()},
        }
    
    def enable_strategy(self, strategy_name: str):
        """Manually enable a disabled strategy."""
        if strategy_name in self.disabled_strategies:
            self.disabled_strategies.remove(strategy_name)
            self._update_weights()
            logger.info(f"✅ {strategy_name} manually enabled")
    
    def disable_strategy(self, strategy_name: str):
        """Manually disable a strategy."""
        self.disabled_strategies.add(strategy_name)
        self._update_weights()
        logger.info(f"🚫 {strategy_name} manually disabled")
    
    def save_state(self, filepath: str = 'data/strategy_performance.json'):
        """Save tracker state to file."""
        state = {
            'strategies': {name: m.to_dict() for name, m in self.strategies.items()},
            'disabled': list(self.disabled_strategies),
            'weights': self._weights,
            'updated_at': datetime.now().isoformat(),
        }
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        logger.info(f"💾 Strategy performance saved to {filepath}")
    
    def get_best_strategy(self) -> Optional[str]:
        """Get the currently best performing strategy."""
        if not self._weights:
            return None
        enabled_weights = {k: v for k, v in self._weights.items() if k not in self.disabled_strategies}
        if not enabled_weights:
            return None
        return max(enabled_weights, key=enabled_weights.get)


# Singleton instance for global access
_tracker: Optional[StrategyPerformanceTracker] = None

def get_strategy_tracker() -> StrategyPerformanceTracker:
    """Get the global strategy performance tracker."""
    global _tracker
    if _tracker is None:
        _tracker = StrategyPerformanceTracker()
    return _tracker
