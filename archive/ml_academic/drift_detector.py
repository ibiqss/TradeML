"""
Concept Drift Detection

Detects when market dynamics change and model performance degrades.
Triggers retraining when necessary.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from scipy import stats
import warnings


@dataclass
class DriftStatus:
    """Concept drift detection status."""
    drift_detected: bool
    drift_type: str  # 'performance', 'distribution', 'both', 'none'
    confidence: float
    days_since_baseline: int
    performance_decay: float
    distribution_shift: float
    recommendation: str


class ConceptDriftDetector:
    """
    Concept Drift Detection for Trading Models.
    
    Mathematical Definition:
    Concept drift occurs when: P(Y|X)_t ≠ P(Y|X)_{t-k}
    The relationship between features and outcomes changes over time.
    
    Detection Methods:
    1. Performance Monitoring: Rolling Sharpe/win rate tracking
    2. Statistical Tests: Kolmogorov-Smirnov for distribution shift
    3. Model Output Analysis: Prediction confidence decay
    
    Retrain Protocol:
    1. Drift detected → Flag strategy
    2. Collect validation data
    3. Retrain on rolling window
    4. Validate improvement
    5. Deploy or pause
    """
    
    def __init__(
        self,
        performance_window: int = 30,
        baseline_window: int = 90,
        decay_threshold: float = 1.5,  # Std devs
        ks_threshold: float = 0.05,    # p-value
        min_trades: int = 20,
    ):
        self.performance_window = performance_window
        self.baseline_window = baseline_window
        self.decay_threshold = decay_threshold
        self.ks_threshold = ks_threshold
        self.min_trades = min_trades
        
        # Historical data storage
        self.trade_history: List[Dict] = []
        self.performance_history: List[Dict] = []
        self.baseline_metrics: Optional[Dict] = None
        self.baseline_date: Optional[datetime] = None
    
    def record_trade(
        self,
        timestamp: datetime,
        pnl: float,
        pnl_pct: float,
        strategy: str,
        features: Optional[Dict] = None,
    ) -> None:
        """Record a completed trade."""
        self.trade_history.append({
            'timestamp': timestamp,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'strategy': strategy,
            'features': features or {},
        })
        
        # Keep reasonable history
        if len(self.trade_history) > 1000:
            self.trade_history = self.trade_history[-500:]
    
    def set_baseline(self, trades: Optional[List[Dict]] = None) -> Dict:
        """
        Set performance baseline from recent trades.
        
        This should be called after initial training/validation.
        """
        if trades:
            self.trade_history = trades
        
        if len(self.trade_history) < self.min_trades:
            return {'error': 'Not enough trades for baseline'}
        
        recent = self.trade_history[-self.baseline_window:]
        returns = [t['pnl_pct'] for t in recent]
        
        self.baseline_metrics = {
            'sharpe': self._calculate_sharpe(returns),
            'win_rate': sum(1 for r in returns if r > 0) / len(returns),
            'avg_return': np.mean(returns),
            'std_return': np.std(returns),
            'return_distribution': returns,
        }
        self.baseline_date = datetime.now()
        
        return self.baseline_metrics
    
    def _calculate_sharpe(self, returns: List[float], annualize: bool = True) -> float:
        """Calculate Sharpe ratio."""
        if len(returns) < 2:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        if std_return == 0:
            return 0.0
        
        sharpe = mean_return / std_return
        
        if annualize:
            # Assume daily returns
            sharpe *= np.sqrt(252)
        
        return sharpe
    
    def detect_drift(self) -> DriftStatus:
        """
        Detect concept drift using multiple methods.
        
        Returns comprehensive drift status.
        """
        if self.baseline_metrics is None:
            return DriftStatus(
                drift_detected=False,
                drift_type='none',
                confidence=0.0,
                days_since_baseline=0,
                performance_decay=0.0,
                distribution_shift=0.0,
                recommendation='Set baseline first',
            )
        
        if len(self.trade_history) < self.performance_window:
            return DriftStatus(
                drift_detected=False,
                drift_type='none',
                confidence=0.0,
                days_since_baseline=0,
                performance_decay=0.0,
                distribution_shift=0.0,
                recommendation='Not enough recent trades',
            )
        
        # Get recent trades
        recent = self.trade_history[-self.performance_window:]
        recent_returns = [t['pnl_pct'] for t in recent]
        
        # 1. Performance drift detection
        performance_drift, perf_decay = self._detect_performance_drift(recent_returns)
        
        # 2. Distribution drift detection
        distribution_drift, dist_shift = self._detect_distribution_drift(recent_returns)
        
        # 3. Combine results
        drift_detected = performance_drift or distribution_drift
        
        if performance_drift and distribution_drift:
            drift_type = 'both'
            confidence = 0.9
        elif performance_drift:
            drift_type = 'performance'
            confidence = 0.7
        elif distribution_drift:
            drift_type = 'distribution'
            confidence = 0.6
        else:
            drift_type = 'none'
            confidence = 0.0
        
        # Days since baseline
        days = (datetime.now() - self.baseline_date).days if self.baseline_date else 0
        
        # Recommendation
        if drift_detected and confidence > 0.7:
            recommendation = 'RETRAIN: Significant drift detected'
        elif drift_detected:
            recommendation = 'MONITOR: Possible drift, continue monitoring'
        else:
            recommendation = 'OK: No significant drift'
        
        return DriftStatus(
            drift_detected=drift_detected,
            drift_type=drift_type,
            confidence=confidence,
            days_since_baseline=days,
            performance_decay=perf_decay,
            distribution_shift=dist_shift,
            recommendation=recommendation,
        )
    
    def _detect_performance_drift(self, recent_returns: List[float]) -> Tuple[bool, float]:
        """
        Detect performance-based drift.
        
        Compares recent performance to baseline.
        """
        baseline_sharpe = self.baseline_metrics['sharpe']
        baseline_win_rate = self.baseline_metrics['win_rate']
        baseline_std = self.baseline_metrics['std_return']
        
        # Recent metrics
        recent_sharpe = self._calculate_sharpe(recent_returns)
        recent_win_rate = sum(1 for r in recent_returns if r > 0) / len(recent_returns)
        
        # Performance decay (in std units)
        sharpe_decay = (baseline_sharpe - recent_sharpe) / (baseline_std + 1e-10)
        win_rate_decay = (baseline_win_rate - recent_win_rate) / 0.1  # Normalize
        
        total_decay = (sharpe_decay + win_rate_decay) / 2
        
        drift = total_decay > self.decay_threshold
        
        return drift, total_decay
    
    def _detect_distribution_drift(self, recent_returns: List[float]) -> Tuple[bool, float]:
        """
        Detect distribution-based drift using Kolmogorov-Smirnov test.
        
        Tests if recent return distribution differs from baseline.
        """
        baseline_returns = self.baseline_metrics['return_distribution']
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            statistic, p_value = stats.ks_2samp(baseline_returns, recent_returns)
        
        drift = p_value < self.ks_threshold
        
        return drift, statistic
    
    def get_retrain_window(self) -> Tuple[datetime, datetime]:
        """
        Get recommended data window for retraining.
        
        Returns (start_date, end_date) for training data.
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.baseline_window)
        
        return start_date, end_date
    
    def get_rolling_metrics(self, window: int = 30) -> pd.DataFrame:
        """
        Get rolling performance metrics.
        
        Useful for visualization and monitoring.
        """
        if len(self.trade_history) < window:
            return pd.DataFrame()
        
        data = []
        
        for i in range(window, len(self.trade_history) + 1):
            recent = self.trade_history[i-window:i]
            returns = [t['pnl_pct'] for t in recent]
            
            data.append({
                'timestamp': recent[-1]['timestamp'],
                'sharpe': self._calculate_sharpe(returns),
                'win_rate': sum(1 for r in returns if r > 0) / len(returns),
                'avg_return': np.mean(returns),
                'volatility': np.std(returns),
                'trade_count': len(returns),
            })
        
        return pd.DataFrame(data)
    
    def should_retrain(self) -> Tuple[bool, str]:
        """
        Simple decision on whether to retrain.
        
        Returns (should_retrain, reason).
        """
        status = self.detect_drift()
        
        if not status.drift_detected:
            return False, "No drift detected"
        
        if status.confidence > 0.7:
            return True, f"High confidence drift: {status.drift_type}"
        
        if status.days_since_baseline > 30 and status.confidence > 0.5:
            return True, "Moderate drift + time elapsed"
        
        return False, f"Monitoring: {status.drift_type} (confidence: {status.confidence:.2f})"
