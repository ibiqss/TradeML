"""
Slippage Tracker

Tracks actual vs expected fill prices to:
- Monitor execution quality
- Detect degradation
- Alert on excessive slippage
- Provide feedback for backtest calibration
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from datetime import datetime, timedelta
from collections import deque
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class SlippageRecord:
    """Record of a single trade's slippage."""
    symbol: str
    side: str
    expected_price: float
    actual_price: float
    slippage_pct: float
    slippage_direction: str  # 'favorable' or 'adverse'
    order_size: float
    timestamp: datetime


@dataclass
class SlippageSummary:
    """Summary of slippage statistics."""
    total_trades: int
    avg_slippage_pct: float
    max_adverse_slippage: float
    favorable_count: int
    adverse_count: int
    total_slippage_cost: float
    alert_level: str  # 'normal', 'elevated', 'critical'


class SlippageTracker:
    """
    Tracks and analyzes trade slippage.
    
    Features:
    - Real-time slippage monitoring
    - Rolling statistics (last 50 trades)
    - Alerts for excessive slippage
    - Cost analysis
    """
    
    ALERT_THRESHOLD_ELEVATED = 0.05  # 0.05% avg slippage
    ALERT_THRESHOLD_CRITICAL = 0.10  # 0.10% avg slippage
    MAX_HISTORY = 100
    
    def __init__(self):
        self.records: deque = deque(maxlen=self.MAX_HISTORY)
        self.total_slippage_cost = 0.0
        self.alert_callback = None
    
    def record_trade(
        self,
        symbol: str,
        side: str,
        expected_price: float,
        actual_price: float,
        order_size: float,
    ) -> SlippageRecord:
        """
        Record a trade execution and calculate slippage.
        
        Args:
            symbol: Trading pair
            side: 'buy' or 'sell'
            expected_price: Price at signal generation
            actual_price: Actual fill price
            order_size: Size of order in base currency
            
        Returns:
            SlippageRecord with calculated slippage
        """
        # Calculate slippage percentage
        slippage_pct = (actual_price - expected_price) / expected_price * 100
        
        # Determine if favorable or adverse
        if side.lower() == 'buy':
            # For buys, lower actual price is favorable
            is_favorable = actual_price < expected_price
        else:
            # For sells, higher actual price is favorable
            is_favorable = actual_price > expected_price
        
        direction = 'favorable' if is_favorable else 'adverse'
        
        # Calculate cost in quote currency
        slippage_cost = abs(actual_price - expected_price) * order_size
        if not is_favorable:
            self.total_slippage_cost += slippage_cost
        
        record = SlippageRecord(
            symbol=symbol,
            side=side,
            expected_price=expected_price,
            actual_price=actual_price,
            slippage_pct=abs(slippage_pct),
            slippage_direction=direction,
            order_size=order_size,
            timestamp=datetime.utcnow(),
        )
        
        self.records.append(record)
        
        # Check for alerts
        self._check_alerts(record)
        
        logger.info(
            f"📊 Slippage: {symbol} {side.upper()} | "
            f"Expected: {expected_price:.2f} → Actual: {actual_price:.2f} | "
            f"{record.slippage_pct:.3f}% ({direction})"
        )
        
        return record
    
    def _check_alerts(self, record: SlippageRecord):
        """Check if slippage warrants an alert."""
        # Single trade alert
        if record.slippage_pct > 0.20 and record.slippage_direction == 'adverse':
            logger.warning(f"⚠️ HIGH SLIPPAGE: {record.symbol} {record.slippage_pct:.2f}%")
            if self.alert_callback:
                self.alert_callback(
                    f"⚠️ High slippage detected: {record.symbol} {record.slippage_pct:.2f}%"
                )
        
        # Rolling average alert
        summary = self.get_summary()
        if summary.alert_level == 'critical':
            logger.error(f"🚨 CRITICAL: Average slippage at {summary.avg_slippage_pct:.3f}%")
    
    def get_summary(self, window: int = 50) -> SlippageSummary:
        """Get summary statistics for recent trades."""
        if not self.records:
            return SlippageSummary(
                total_trades=0,
                avg_slippage_pct=0.0,
                max_adverse_slippage=0.0,
                favorable_count=0,
                adverse_count=0,
                total_slippage_cost=0.0,
                alert_level='normal'
            )
        
        recent = list(self.records)[-window:]
        
        favorable = [r for r in recent if r.slippage_direction == 'favorable']
        adverse = [r for r in recent if r.slippage_direction == 'adverse']
        
        avg_slip = np.mean([r.slippage_pct for r in recent])
        max_adverse = max([r.slippage_pct for r in adverse]) if adverse else 0.0
        
        # Determine alert level
        if avg_slip >= self.ALERT_THRESHOLD_CRITICAL:
            alert_level = 'critical'
        elif avg_slip >= self.ALERT_THRESHOLD_ELEVATED:
            alert_level = 'elevated'
        else:
            alert_level = 'normal'
        
        return SlippageSummary(
            total_trades=len(recent),
            avg_slippage_pct=avg_slip,
            max_adverse_slippage=max_adverse,
            favorable_count=len(favorable),
            adverse_count=len(adverse),
            total_slippage_cost=self.total_slippage_cost,
            alert_level=alert_level
        )
    
    def get_by_symbol(self, symbol: str) -> List[SlippageRecord]:
        """Get slippage records for a specific symbol."""
        return [r for r in self.records if r.symbol == symbol]
    
    def set_alert_callback(self, callback):
        """Set callback function for slippage alerts."""
        self.alert_callback = callback
    
    def save_report(self, filepath: str = 'data/slippage_report.json'):
        """Save slippage report to file."""
        summary = self.get_summary()
        report = {
            'generated_at': datetime.utcnow().isoformat(),
            'summary': {
                'total_trades': summary.total_trades,
                'avg_slippage_pct': f"{summary.avg_slippage_pct:.4f}%",
                'max_adverse': f"{summary.max_adverse_slippage:.4f}%",
                'favorable_ratio': f"{summary.favorable_count}/{summary.total_trades}",
                'total_cost': f"${summary.total_slippage_cost:.2f}",
                'alert_level': summary.alert_level,
            },
            'recent_records': [
                {
                    'symbol': r.symbol,
                    'side': r.side,
                    'slippage_pct': f"{r.slippage_pct:.4f}%",
                    'direction': r.slippage_direction,
                    'timestamp': r.timestamp.isoformat(),
                }
                for r in list(self.records)[-20:]
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"📊 Slippage report saved to {filepath}")


# Singleton
_tracker: Optional[SlippageTracker] = None

def get_slippage_tracker() -> SlippageTracker:
    """Get global slippage tracker."""
    global _tracker
    if _tracker is None:
        _tracker = SlippageTracker()
    return _tracker
