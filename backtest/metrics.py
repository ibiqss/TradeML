"""
Backtest Metrics Module

Performance metrics calculation for backtesting.
"""

from typing import List, Optional
import math
from dataclasses import dataclass

from core.models import Trade
from portfolio import PortfolioSnapshot


@dataclass
class PerformanceMetrics:
    """Backtest performance metrics."""
    total_return: float = 0.0
    total_return_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_trade_pnl: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    expectancy: float = 0.0
    calmar_ratio: float = 0.0
    avg_trade_duration: float = 0.0


class MetricsCalculator:
    """
    Calculates performance metrics from trades and equity curve.
    """
    
    def __init__(self, risk_free_rate: float = 0.02):
        """
        Initialize metrics calculator.
        
        Args:
            risk_free_rate: Annual risk-free rate for Sharpe calculation
        """
        self.risk_free_rate = risk_free_rate
    
    def calculate(
        self,
        trades: List[Trade],
        equity_curve: List[PortfolioSnapshot],
        initial_capital: float = 10000.0,
    ) -> PerformanceMetrics:
        """
        Calculate all performance metrics.
        
        Args:
            trades: List of completed trades
            equity_curve: List of portfolio snapshots
            initial_capital: Starting capital
            
        Returns:
            PerformanceMetrics object
        """
        metrics = PerformanceMetrics()
        
        if not trades:
            return metrics
        
        # Basic stats
        metrics.total_trades = len(trades)
        
        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        
        metrics.winning_trades = len(wins)
        metrics.losing_trades = len(losses)
        metrics.win_rate = metrics.winning_trades / metrics.total_trades if metrics.total_trades > 0 else 0
        
        # PnL stats
        metrics.avg_trade_pnl = sum(pnls) / len(pnls) if pnls else 0
        metrics.avg_win = sum(wins) / len(wins) if wins else 0
        metrics.avg_loss = abs(sum(losses) / len(losses)) if losses else 0
        
        # Profit factor
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        metrics.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Total return
        final_equity = equity_curve[-1].equity if equity_curve else initial_capital
        metrics.total_return = final_equity - initial_capital
        metrics.total_return_pct = (metrics.total_return / initial_capital) * 100
        
        # Drawdown
        metrics.max_drawdown, metrics.max_drawdown_pct = self._calculate_max_drawdown(equity_curve)
        
        # Sharpe & Sortino ratios
        returns = self._calculate_returns(equity_curve)
        metrics.sharpe_ratio = self._calculate_sharpe(returns)
        metrics.sortino_ratio = self._calculate_sortino(returns)
        
        # Expectancy
        metrics.expectancy = (
            metrics.win_rate * metrics.avg_win - 
            (1 - metrics.win_rate) * metrics.avg_loss
        )
        
        # Calmar ratio (Annual Return / Max Drawdown)
        if metrics.max_drawdown_pct > 0:
            annualized_return = metrics.total_return_pct  # Simplified
            metrics.calmar_ratio = annualized_return / metrics.max_drawdown_pct
        
        # Average trade duration
        durations = [t.duration for t in trades if t.duration is not None]
        if durations:
            metrics.avg_trade_duration = sum(durations) / len(durations) / 3600  # In hours
        
        return metrics
    
    def _calculate_max_drawdown(
        self,
        equity_curve: List[PortfolioSnapshot]
    ) -> tuple[float, float]:
        """Calculate maximum drawdown."""
        if not equity_curve:
            return 0.0, 0.0
        
        peak = equity_curve[0].equity
        max_dd = 0.0
        max_dd_pct = 0.0
        
        for snapshot in equity_curve:
            if snapshot.equity > peak:
                peak = snapshot.equity
            
            dd = peak - snapshot.equity
            dd_pct = dd / peak if peak > 0 else 0
            
            if dd > max_dd:
                max_dd = dd
                max_dd_pct = dd_pct
        
        return max_dd, max_dd_pct * 100
    
    def _calculate_returns(
        self,
        equity_curve: List[PortfolioSnapshot]
    ) -> List[float]:
        """Calculate period returns from equity curve."""
        if len(equity_curve) < 2:
            return []
        
        returns = []
        for i in range(1, len(equity_curve)):
            prev = equity_curve[i-1].equity
            curr = equity_curve[i].equity
            if prev > 0:
                ret = (curr - prev) / prev
                returns.append(ret)
        
        return returns
    
    def _calculate_sharpe(self, returns: List[float], periods_per_year: int = 252) -> float:
        """
        Calculate Sharpe ratio (annualized).
        
        Sharpe = (Mean Return - Risk Free) / Std Dev
        """
        if len(returns) < 2:
            return 0.0
        
        mean_return = sum(returns) / len(returns)
        
        # Standard deviation
        variance = sum((r - mean_return) ** 2 for r in returns) / (len(returns) - 1)
        std_dev = math.sqrt(variance)
        
        if std_dev == 0:
            return 0.0
        
        # Annualize
        daily_rf = self.risk_free_rate / periods_per_year
        sharpe = (mean_return - daily_rf) / std_dev
        
        # Annualize Sharpe
        return sharpe * math.sqrt(periods_per_year)
    
    def _calculate_sortino(self, returns: List[float], periods_per_year: int = 252) -> float:
        """
        Calculate Sortino ratio (only considers downside volatility).
        
        Sortino = (Mean Return - Risk Free) / Downside Deviation
        """
        if len(returns) < 2:
            return 0.0
        
        mean_return = sum(returns) / len(returns)
        
        # Downside deviation (only negative returns)
        target = 0  # MAR (Minimum Acceptable Return)
        downside_returns = [r - target for r in returns if r < target]
        
        if not downside_returns:
            return float('inf')  # No downside risk
        
        downside_variance = sum(r ** 2 for r in downside_returns) / len(downside_returns)
        downside_std = math.sqrt(downside_variance)
        
        if downside_std == 0:
            return 0.0
        
        # Annualize
        daily_rf = self.risk_free_rate / periods_per_year
        sortino = (mean_return - daily_rf) / downside_std
        
        return sortino * math.sqrt(periods_per_year)
