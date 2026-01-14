"""
Backtest Analyzer Module

Analyzes backtest results and generates reports.
"""

from typing import List, Dict, Any
from datetime import datetime

from core.models import Trade
from portfolio import Portfolio
from backtest.metrics import MetricsCalculator, PerformanceMetrics


class BacktestAnalyzer:
    """
    Analyzes backtest results and generates performance reports.
    """
    
    def __init__(self):
        """Initialize analyzer."""
        self.metrics_calculator = MetricsCalculator()
    
    def analyze(
        self,
        portfolio: Portfolio,
        trades: List[Trade],
    ) -> Dict[str, Any]:
        """
        Analyze backtest results.
        
        Args:
            portfolio: Portfolio after backtest
            trades: List of completed trades
            
        Returns:
            Results dictionary
        """
        # Calculate metrics
        metrics = self.metrics_calculator.calculate(
            trades=trades,
            equity_curve=portfolio.get_equity_curve(),
            initial_capital=portfolio.initial_capital,
        )
        
        # Build results
        results = {
            'summary': self._build_summary(portfolio, metrics),
            'metrics': self._metrics_to_dict(metrics),
            'trades': self._analyze_trades(trades),
            'equity_curve': self._build_equity_curve(portfolio),
            'monthly_returns': self._calculate_monthly_returns(portfolio),
        }
        
        return results
    
    def _build_summary(
        self,
        portfolio: Portfolio,
        metrics: PerformanceMetrics
    ) -> Dict[str, Any]:
        """Build summary section."""
        return {
            'initial_capital': portfolio.initial_capital,
            'final_equity': portfolio.equity,
            'total_return': metrics.total_return,
            'total_return_pct': round(metrics.total_return_pct, 2),
            'total_trades': metrics.total_trades,
            'winning_trades': metrics.winning_trades,
            'losing_trades': metrics.losing_trades,
            'win_rate': round(metrics.win_rate * 100, 2),
            'profit_factor': round(metrics.profit_factor, 2),
            'max_drawdown_pct': round(metrics.max_drawdown_pct, 2),
            'sharpe_ratio': round(metrics.sharpe_ratio, 2),
            'sortino_ratio': round(metrics.sortino_ratio, 2),
        }
    
    def _metrics_to_dict(self, metrics: PerformanceMetrics) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            'total_return': round(metrics.total_return, 2),
            'total_return_pct': round(metrics.total_return_pct, 2),
            'sharpe_ratio': round(metrics.sharpe_ratio, 2),
            'sortino_ratio': round(metrics.sortino_ratio, 2),
            'max_drawdown': round(metrics.max_drawdown, 2),
            'max_drawdown_pct': round(metrics.max_drawdown_pct, 2),
            'win_rate': round(metrics.win_rate * 100, 2),
            'profit_factor': round(metrics.profit_factor, 2),
            'avg_trade_pnl': round(metrics.avg_trade_pnl, 2),
            'avg_win': round(metrics.avg_win, 2),
            'avg_loss': round(metrics.avg_loss, 2),
            'total_trades': metrics.total_trades,
            'winning_trades': metrics.winning_trades,
            'losing_trades': metrics.losing_trades,
            'expectancy': round(metrics.expectancy, 2),
            'calmar_ratio': round(metrics.calmar_ratio, 2),
            'avg_trade_duration_hours': round(metrics.avg_trade_duration, 2),
        }
    
    def _analyze_trades(self, trades: List[Trade]) -> Dict[str, Any]:
        """Analyze trades in detail."""
        if not trades:
            return {'count': 0}
        
        pnls = [t.pnl for t in trades]
        
        # Consecutive wins/losses
        max_consecutive_wins = 0
        max_consecutive_losses = 0
        current_wins = 0
        current_losses = 0
        
        for pnl in pnls:
            if pnl > 0:
                current_wins += 1
                current_losses = 0
                max_consecutive_wins = max(max_consecutive_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_consecutive_losses = max(max_consecutive_losses, current_losses)
        
        # Best and worst trades
        best_trade = max(trades, key=lambda t: t.pnl)
        worst_trade = min(trades, key=lambda t: t.pnl)
        
        return {
            'count': len(trades),
            'max_consecutive_wins': max_consecutive_wins,
            'max_consecutive_losses': max_consecutive_losses,
            'best_trade': {
                'symbol': best_trade.symbol,
                'pnl': round(best_trade.pnl, 2),
                'pnl_pct': round(best_trade.pnl_pct, 2),
            },
            'worst_trade': {
                'symbol': worst_trade.symbol,
                'pnl': round(worst_trade.pnl, 2),
                'pnl_pct': round(worst_trade.pnl_pct, 2),
            },
        }
    
    def _build_equity_curve(self, portfolio: Portfolio) -> List[Dict[str, Any]]:
        """Build equity curve data."""
        curve = []
        for snapshot in portfolio.get_equity_curve():
            curve.append({
                'timestamp': snapshot.timestamp.isoformat(),
                'equity': round(snapshot.equity, 2),
                'cash': round(snapshot.cash, 2),
                'unrealized_pnl': round(snapshot.unrealized_pnl, 2),
                'realized_pnl': round(snapshot.realized_pnl, 2),
            })
        return curve
    
    def _calculate_monthly_returns(self, portfolio: Portfolio) -> Dict[str, float]:
        """Calculate monthly returns."""
        equity_curve = portfolio.get_equity_curve()
        if not equity_curve:
            return {}
        
        monthly = {}
        prev_month_equity = portfolio.initial_capital
        current_month = None
        
        for snapshot in equity_curve:
            month_key = snapshot.timestamp.strftime('%Y-%m')
            
            if current_month != month_key:
                if current_month is not None:
                    # Calculate return for previous month
                    ret = (snapshot.equity - prev_month_equity) / prev_month_equity * 100
                    monthly[current_month] = round(ret, 2)
                
                current_month = month_key
                prev_month_equity = snapshot.equity
        
        return monthly
    
    def print_report(self, results: Dict[str, Any]) -> None:
        """Print formatted report to console."""
        summary = results['summary']
        
        print("\n" + "=" * 60)
        print(" BACKTEST RESULTS")
        print("=" * 60)
        
        print(f"\n📊 SUMMARY")
        print(f"   Initial Capital:  ${summary['initial_capital']:,.2f}")
        print(f"   Final Equity:     ${summary['final_equity']:,.2f}")
        print(f"   Total Return:     ${summary['total_return']:,.2f} ({summary['total_return_pct']}%)")
        
        print(f"\n📈 PERFORMANCE")
        print(f"   Sharpe Ratio:     {summary['sharpe_ratio']}")
        print(f"   Sortino Ratio:    {summary['sortino_ratio']}")
        print(f"   Max Drawdown:     {summary['max_drawdown_pct']}%")
        print(f"   Profit Factor:    {summary['profit_factor']}")
        
        print(f"\n🎯 TRADES")
        print(f"   Total Trades:     {summary['total_trades']}")
        print(f"   Win Rate:         {summary['win_rate']}%")
        print(f"   Wins/Losses:      {summary['winning_trades']}/{summary['losing_trades']}")
        
        print("\n" + "=" * 60 + "\n")
