"""
NO-TRADE Analysis Module

Analyzes when and why the system decides NOT to trade.
Validates filter effectiveness and calibrates thresholds.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from collections import defaultdict
import json


class NoTradeReason(Enum):
    """Single reason for NO-TRADE decision."""
    REGIME_FILTER = "regime_filter"       # Not in TREND regime
    WEAK_SQUEEZE = "weak_squeeze"         # Squeeze not strong enough
    POOR_BREAKOUT = "poor_breakout"       # Breakout quality low
    RR_TOO_LOW = "rr_too_low"             # Risk-reward below minimum
    RISK_LIMIT = "risk_limit"             # Daily/drawdown limit hit
    NO_SIGNAL = "no_signal"               # No setup detected


@dataclass
class NoTradeLog:
    """Single NO-TRADE decision record."""
    timestamp: datetime
    symbol: str
    reason: NoTradeReason
    price: float
    
    # Context metrics
    adx: float = 0.0
    bb_width_pct: float = 0.0
    squeeze_bars: int = 0
    volume_ratio: float = 0.0
    atr: float = 0.0
    
    # For opportunity cost analysis
    price_1r_later: Optional[float] = None
    price_2r_later: Optional[float] = None
    would_have_profited: Optional[bool] = None


@dataclass
class NoTradeStats:
    """Aggregated NO-TRADE statistics."""
    total_decisions: int
    no_trade_count: int
    trade_count: int
    no_trade_ratio: float
    
    reason_distribution: Dict[str, int]
    reason_percentages: Dict[str, float]
    
    daily_avg_no_trades: float
    weekly_avg_no_trades: float
    
    # Opportunity cost
    missed_winners: int
    avoided_losers: int
    opportunity_cost_pnl: float
    saved_drawdown: float


class NoTradeAnalyzer:
    """
    NO-TRADE Decision Analyzer.
    
    Purpose:
    - Log every NO-TRADE decision with reason
    - Calculate NO-TRADE vs TRADE ratio
    - Analyze opportunity cost
    - Calibrate filter thresholds
    
    Key Metrics:
    - NO-TRADE rate (target: 60-75%)
    - Missed opportunities vs avoided losses
    - Filter-specific performance
    """
    
    def __init__(
        self,
        atr_multiplier: float = 1.5,  # For R calculation
        lookforward_bars: int = 20,    # Bars to check after NO-TRADE
    ):
        self.atr_mult = atr_multiplier
        self.lookforward = lookforward_bars
        
        # Logs
        self.no_trade_logs: List[NoTradeLog] = []
        self.trade_logs: List[Dict] = []
        
        # Daily tracking
        self.daily_counts: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {'no_trade': 0, 'trade': 0}
        )
    
    def log_no_trade(
        self,
        symbol: str,
        reason: NoTradeReason,
        price: float,
        indicators: Dict,
    ) -> NoTradeLog:
        """
        Log a NO-TRADE decision.
        
        Format: [NO-TRADE] timestamp symbol | reason | key metrics
        """
        log = NoTradeLog(
            timestamp=datetime.now(),
            symbol=symbol,
            reason=reason,
            price=price,
            adx=indicators.get('adx', 0),
            bb_width_pct=indicators.get('bb_width_pct', 0),
            squeeze_bars=indicators.get('squeeze_bars', 0),
            volume_ratio=indicators.get('volume_ratio', 0),
            atr=indicators.get('atr', 0),
        )
        
        self.no_trade_logs.append(log)
        
        # Update daily count
        date_key = log.timestamp.strftime('%Y-%m-%d')
        self.daily_counts[date_key]['no_trade'] += 1
        
        # Print log line
        print(
            f"[NO-TRADE] {log.timestamp.strftime('%H:%M:%S')} {symbol} | "
            f"{reason.value:15} | ADX:{log.adx:.1f} BB:{log.bb_width_pct:.2f} "
            f"Vol:{log.volume_ratio:.2f}"
        )
        
        return log
    
    def log_trade(
        self,
        symbol: str,
        entry_price: float,
        side: str,
        indicators: Dict,
    ) -> None:
        """Log a TRADE decision."""
        self.trade_logs.append({
            'timestamp': datetime.now(),
            'symbol': symbol,
            'entry_price': entry_price,
            'side': side,
            'indicators': indicators,
        })
        
        date_key = datetime.now().strftime('%Y-%m-%d')
        self.daily_counts[date_key]['trade'] += 1
    
    def update_opportunity_cost(
        self,
        log: NoTradeLog,
        future_prices: pd.Series,
    ) -> None:
        """
        Update NO-TRADE log with what happened after.
        
        Checks if price moved 1R or 2R in either direction.
        """
        if log.atr == 0:
            return
        
        r_distance = log.atr * self.atr_mult
        
        # 1R and 2R targets
        target_1r_long = log.price + r_distance
        target_1r_short = log.price - r_distance
        target_2r_long = log.price + 2 * r_distance
        target_2r_short = log.price - 2 * r_distance
        
        # Check future prices
        max_price = future_prices.max()
        min_price = future_prices.min()
        
        # Would long have worked?
        long_1r = max_price >= target_1r_long
        long_2r = max_price >= target_2r_long
        
        # Would short have worked?
        short_1r = min_price <= target_1r_short
        short_2r = min_price <= target_2r_short
        
        # Update log
        log.price_1r_later = max_price if long_1r else (min_price if short_1r else None)
        log.price_2r_later = max_price if long_2r else (min_price if short_2r else None)
        log.would_have_profited = long_1r or short_1r
    
    def get_statistics(self) -> NoTradeStats:
        """
        Calculate comprehensive NO-TRADE statistics.
        """
        total_no_trade = len(self.no_trade_logs)
        total_trade = len(self.trade_logs)
        total = total_no_trade + total_trade
        
        if total == 0:
            return NoTradeStats(
                total_decisions=0,
                no_trade_count=0,
                trade_count=0,
                no_trade_ratio=0,
                reason_distribution={},
                reason_percentages={},
                daily_avg_no_trades=0,
                weekly_avg_no_trades=0,
                missed_winners=0,
                avoided_losers=0,
                opportunity_cost_pnl=0,
                saved_drawdown=0,
            )
        
        # Reason distribution
        reason_counts = defaultdict(int)
        for log in self.no_trade_logs:
            reason_counts[log.reason.value] += 1
        
        reason_pcts = {
            k: v / total_no_trade * 100 
            for k, v in reason_counts.items()
        } if total_no_trade > 0 else {}
        
        # Daily/weekly averages
        n_days = len(self.daily_counts)
        daily_avg = total_no_trade / max(n_days, 1)
        weekly_avg = daily_avg * 7
        
        # Opportunity cost analysis
        missed_winners = sum(
            1 for log in self.no_trade_logs 
            if log.would_have_profited is True
        )
        avoided_losers = sum(
            1 for log in self.no_trade_logs 
            if log.would_have_profited is False
        )
        
        # Estimate PnL impact (simplified)
        # Missed winners cost us potential profit
        # Avoided losers saved us from losses
        avg_atr = np.mean([log.atr for log in self.no_trade_logs if log.atr > 0]) if self.no_trade_logs else 0
        opportunity_cost = missed_winners * avg_atr * self.atr_mult * 0.5  # Assume 50% win rate on missed
        saved_drawdown = avoided_losers * avg_atr * self.atr_mult
        
        return NoTradeStats(
            total_decisions=total,
            no_trade_count=total_no_trade,
            trade_count=total_trade,
            no_trade_ratio=total_no_trade / total * 100,
            reason_distribution=dict(reason_counts),
            reason_percentages=reason_pcts,
            daily_avg_no_trades=daily_avg,
            weekly_avg_no_trades=weekly_avg,
            missed_winners=missed_winners,
            avoided_losers=avoided_losers,
            opportunity_cost_pnl=opportunity_cost,
            saved_drawdown=saved_drawdown,
        )
    
    def analyze_filter_effectiveness(self) -> Dict:
        """
        Analyze each filter's contribution to avoiding losses.
        """
        results = {}
        
        for reason in NoTradeReason:
            reason_logs = [
                log for log in self.no_trade_logs 
                if log.reason == reason
            ]
            
            if not reason_logs:
                continue
            
            total = len(reason_logs)
            with_outcome = [log for log in reason_logs if log.would_have_profited is not None]
            
            if with_outcome:
                would_profit = sum(1 for log in with_outcome if log.would_have_profited)
                would_lose = len(with_outcome) - would_profit
                
                effectiveness = would_lose / len(with_outcome) * 100  # % of losses avoided
            else:
                would_profit = 0
                would_lose = 0
                effectiveness = 0
            
            results[reason.value] = {
                'count': total,
                'percentage_of_no_trades': total / len(self.no_trade_logs) * 100 if self.no_trade_logs else 0,
                'would_have_won': would_profit,
                'would_have_lost': would_lose,
                'loss_avoidance_rate': effectiveness,
                'is_effective': effectiveness > 50,  # More than half would have been losses
            }
        
        return results
    
    def get_calibration_recommendations(self) -> Dict:
        """
        Recommend threshold adjustments based on analysis.
        """
        stats = self.get_statistics()
        filter_analysis = self.analyze_filter_effectiveness()
        
        recommendations = {
            'overall_assessment': '',
            'adjustments': [],
            'warnings': [],
        }
        
        # Check NO-TRADE ratio
        if stats.no_trade_ratio < 60:
            recommendations['warnings'].append(
                f"NO-TRADE ratio {stats.no_trade_ratio:.1f}% is below target (60-75%). "
                "Consider tightening filters to reduce overtrading."
            )
        elif stats.no_trade_ratio > 75:
            recommendations['warnings'].append(
                f"NO-TRADE ratio {stats.no_trade_ratio:.1f}% is above target (60-75%). "
                "Filters may be too restrictive."
            )
        else:
            recommendations['overall_assessment'] = (
                f"NO-TRADE ratio {stats.no_trade_ratio:.1f}% is in optimal range."
            )
        
        # Analyze each filter
        for reason, data in filter_analysis.items():
            if not data['is_effective']:
                if data['count'] > 10:  # Enough samples
                    recommendations['adjustments'].append({
                        'filter': reason,
                        'issue': f"Only {data['loss_avoidance_rate']:.1f}% loss avoidance",
                        'action': "Consider loosening this filter - it's blocking profitable trades",
                    })
            elif data['loss_avoidance_rate'] > 80:
                recommendations['adjustments'].append({
                    'filter': reason,
                    'issue': f"High {data['loss_avoidance_rate']:.1f}% loss avoidance",
                    'action': "Filter is effective - keep or tighten slightly",
                })
        
        # Compare missed vs saved
        if stats.missed_winners > stats.avoided_losers * 1.5:
            recommendations['warnings'].append(
                f"Missed {stats.missed_winners} winners vs avoided {stats.avoided_losers} losers. "
                "Filters may be too aggressive."
            )
        elif stats.avoided_losers > stats.missed_winners * 1.5:
            recommendations['overall_assessment'] += (
                f" Avoided {stats.avoided_losers} losers vs missed {stats.missed_winners} winners - "
                "filters are protecting capital well."
            )
        
        return recommendations
    
    def print_report(self) -> None:
        """Print comprehensive NO-TRADE analysis report."""
        stats = self.get_statistics()
        filter_analysis = self.analyze_filter_effectiveness()
        recommendations = self.get_calibration_recommendations()
        
        print("\n" + "=" * 70)
        print("NO-TRADE ANALYSIS REPORT")
        print("=" * 70)
        
        # Overview
        print("\n[OVERVIEW]")
        print("-" * 40)
        print(f"Total Decisions: {stats.total_decisions}")
        print(f"NO-TRADE: {stats.no_trade_count} ({stats.no_trade_ratio:.1f}%)")
        print(f"TRADE: {stats.trade_count} ({100 - stats.no_trade_ratio:.1f}%)")
        
        target_status = "OK" if 60 <= stats.no_trade_ratio <= 75 else "WARNING"
        print(f"Target (60-75%): {target_status}")
        
        # Reason breakdown
        print("\n[REASON DISTRIBUTION]")
        print("-" * 40)
        for reason, count in sorted(stats.reason_distribution.items(), key=lambda x: -x[1]):
            pct = stats.reason_percentages.get(reason, 0)
            bar = "#" * int(pct / 5)
            print(f"{reason:18} {count:4} ({pct:5.1f}%) {bar}")
        
        # Filter effectiveness
        print("\n[FILTER EFFECTIVENESS]")
        print("-" * 40)
        for reason, data in filter_analysis.items():
            status = "OK" if data['is_effective'] else "WARN"
            print(
                f"[{status:4}] {reason:18} | "
                f"Avoided: {data['would_have_lost']:3} | "
                f"Missed: {data['would_have_won']:3} | "
                f"Effectiveness: {data['loss_avoidance_rate']:.0f}%"
            )
        
        # Opportunity cost
        print("\n[OPPORTUNITY COST]")
        print("-" * 40)
        print(f"Missed Winners: {stats.missed_winners}")
        print(f"Avoided Losers: {stats.avoided_losers}")
        print(f"Est. Opportunity Cost: ${stats.opportunity_cost_pnl:.2f}")
        print(f"Est. Saved Drawdown: ${stats.saved_drawdown:.2f}")
        
        net = stats.saved_drawdown - stats.opportunity_cost_pnl
        net_status = "Net Positive" if net > 0 else "Net Negative"
        print(f"Net Impact: ${net:+.2f} ({net_status})")
        
        # Recommendations
        print("\n[RECOMMENDATIONS]")
        print("-" * 40)
        if recommendations['overall_assessment']:
            print(f"[OK] {recommendations['overall_assessment']}")
        
        for warning in recommendations['warnings']:
            print(f"[WARN] {warning}")
        
        for adj in recommendations['adjustments']:
            print(f"[ADJ] {adj['filter']}: {adj['action']}")
        
        print("\n" + "=" * 70)
    
    def save_logs(self, path: str) -> None:
        """Save logs to JSON."""
        data = {
            'no_trade_logs': [
                {
                    'timestamp': log.timestamp.isoformat(),
                    'symbol': log.symbol,
                    'reason': log.reason.value,
                    'price': log.price,
                    'adx': log.adx,
                    'bb_width_pct': log.bb_width_pct,
                    'would_have_profited': log.would_have_profited,
                }
                for log in self.no_trade_logs
            ],
            'trade_count': len(self.trade_logs),
            'stats': self.get_statistics().__dict__ if self.no_trade_logs else {},
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
