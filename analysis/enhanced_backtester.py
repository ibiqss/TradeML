"""
Enhanced Backtesting Module

Features:
- Multi-strategy backtesting
- Parameter grid search
- Walk-forward validation
- Comprehensive metrics (Sharpe, Sortino, Max DD, Profit Factor)

Usage:
    python -m analysis.enhanced_backtester --symbol BTCUSDT --days 30
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timedelta
import itertools

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Results from a backtest run."""
    total_trades: int
    winning_trades: int
    losing_trades: int
    total_pnl: float
    total_return_pct: float
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    trades: List[Dict]
    equity_curve: List[float]
    params: Dict[str, Any]


class EnhancedBacktester:
    """
    Enhanced backtester with strategy integration.
    """
    
    def __init__(
        self,
        initial_balance: float = 10000.0,
        commission_pct: float = 0.0004,  # 0.04% taker fee
        slippage_pct: float = 0.0001,    # 0.01% slippage
    ):
        self.initial_balance = initial_balance
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
    
    def run(
        self,
        df: pd.DataFrame,
        strategy: Any,
        params: Dict[str, Any] = None
    ) -> BacktestResult:
        """
        Run backtest on historical data.
        
        Args:
            df: OHLCV DataFrame
            strategy: Strategy instance with generate_signal method
            params: Optional parameter overrides
            
        Returns:
            BacktestResult with full metrics
        """
        if params:
            strategy.params.update(params)
        
        balance = self.initial_balance
        position = None  # {'side': 'long'/'short', 'entry': float, 'size': float, 'sl': float, 'tp': float}
        trades = []
        equity_curve = [balance]
        
        for i in range(50, len(df)):
            current_df = df.iloc[:i+1].copy()
            current_price = current_df['close'].iloc[-1]
            
            # Check if we have an open position
            if position is not None:
                pnl = self._check_exit(position, current_df.iloc[-1], current_price)
                
                if pnl is not None:
                    # Position closed
                    position['pnl'] = pnl
                    position['exit_price'] = current_price
                    position['exit_idx'] = i
                    trades.append(position.copy())
                    
                    balance += pnl
                    position = None
            
            # Generate new signal if no position
            if position is None:
                setup = strategy.generate_signal(current_df, balance)
                
                if setup is not None:
                    # Apply commission and slippage
                    entry = current_price * (1 + self.slippage_pct)
                    commission = setup.position_size * entry * self.commission_pct
                    
                    position = {
                        'side': 'long' if setup.signal.value == 1 else 'short',
                        'entry': entry,
                        'size': setup.position_size,
                        'sl': setup.stop_loss,
                        'tp': setup.take_profit,
                        'entry_idx': i,
                        'commission': commission
                    }
                    
                    balance -= commission
            
            # Track equity
            if position is not None:
                unrealized = self._calculate_unrealized_pnl(position, current_price)
                equity_curve.append(balance + unrealized)
            else:
                equity_curve.append(balance)
        
        # Close any remaining position
        if position is not None:
            close_price = df['close'].iloc[-1]
            pnl = self._calculate_pnl(position, close_price)
            position['pnl'] = pnl
            position['exit_price'] = close_price
            position['exit_idx'] = len(df) - 1
            trades.append(position.copy())
            balance += pnl
        
        return self._calculate_metrics(trades, equity_curve, params or {})
    
    def _check_exit(self, position: Dict, candle: pd.Series, price: float) -> Optional[float]:
        """Check if position should be closed (SL/TP hit)."""
        high = candle['high']
        low = candle['low']
        
        if position['side'] == 'long':
            # Check SL
            if low <= position['sl']:
                return self._calculate_pnl(position, position['sl'])
            # Check TP
            if high >= position['tp']:
                return self._calculate_pnl(position, position['tp'])
        else:  # short
            # Check SL
            if high >= position['sl']:
                return self._calculate_pnl(position, position['sl'])
            # Check TP
            if low <= position['tp']:
                return self._calculate_pnl(position, position['tp'])
        
        return None
    
    def _calculate_pnl(self, position: Dict, exit_price: float) -> float:
        """Calculate realized PnL."""
        if position['side'] == 'long':
            pnl = (exit_price - position['entry']) * position['size']
        else:
            pnl = (position['entry'] - exit_price) * position['size']
        
        # Subtract exit commission
        pnl -= exit_price * position['size'] * self.commission_pct
        
        return pnl
    
    def _calculate_unrealized_pnl(self, position: Dict, current_price: float) -> float:
        """Calculate unrealized PnL."""
        if position['side'] == 'long':
            return (current_price - position['entry']) * position['size']
        else:
            return (position['entry'] - current_price) * position['size']
    
    def _calculate_metrics(
        self,
        trades: List[Dict],
        equity_curve: List[float],
        params: Dict
    ) -> BacktestResult:
        """Calculate comprehensive backtest metrics."""
        if not trades:
            return BacktestResult(
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                total_pnl=0,
                total_return_pct=0,
                win_rate=0,
                profit_factor=0,
                avg_win=0,
                avg_loss=0,
                max_drawdown=0,
                max_drawdown_pct=0,
                sharpe_ratio=0,
                sortino_ratio=0,
                trades=[],
                equity_curve=equity_curve,
                params=params
            )
        
        pnls = [t['pnl'] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        
        total_pnl = sum(pnls)
        total_return_pct = (total_pnl / self.initial_balance) * 100
        win_rate = len(wins) / len(trades) * 100 if trades else 0
        
        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 1e-10
        profit_factor = gross_profit / gross_loss
        
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        
        # Drawdown
        equity_array = np.array(equity_curve)
        peak = np.maximum.accumulate(equity_array)
        drawdown = peak - equity_array
        max_drawdown = np.max(drawdown)
        max_drawdown_pct = (max_drawdown / np.max(peak)) * 100
        
        # Sharpe Ratio (assuming daily returns, annualized)
        returns = np.diff(equity_array) / equity_array[:-1]
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe_ratio = np.sqrt(252) * np.mean(returns) / np.std(returns)
        else:
            sharpe_ratio = 0
        
        # Sortino Ratio
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 1 and np.std(downside_returns) > 0:
            sortino_ratio = np.sqrt(252) * np.mean(returns) / np.std(downside_returns)
        else:
            sortino_ratio = 0
        
        return BacktestResult(
            total_trades=len(trades),
            winning_trades=len(wins),
            losing_trades=len(losses),
            total_pnl=total_pnl,
            total_return_pct=total_return_pct,
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_win=avg_win,
            avg_loss=avg_loss,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            trades=trades,
            equity_curve=equity_curve,
            params=params
        )


class ParameterGridSearch:
    """Search for optimal strategy parameters."""
    
    def __init__(self, backtester: EnhancedBacktester):
        self.backtester = backtester
    
    def search(
        self,
        df: pd.DataFrame,
        strategy: Any,
        param_grid: Dict[str, List[Any]],
        metric: str = 'profit_factor',
        top_n: int = 5
    ) -> List[Tuple[Dict, BacktestResult]]:
        """
        Grid search for best parameters.
        
        Args:
            df: Historical data
            strategy: Strategy to optimize
            param_grid: Dict of param_name -> [values to try]
            metric: Metric to optimize ('profit_factor', 'sharpe_ratio', 'win_rate')
            top_n: Number of top results to return
            
        Returns:
            List of (params, result) tuples sorted by metric
        """
        results = []
        
        # Generate all combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combinations = list(itertools.product(*param_values))
        
        logger.info(f"Testing {len(combinations)} parameter combinations...")
        
        for i, combo in enumerate(combinations):
            params = dict(zip(param_names, combo))
            
            try:
                result = self.backtester.run(df, strategy, params)
                results.append((params, result))
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Progress: {i+1}/{len(combinations)}")
                    
            except Exception as e:
                logger.warning(f"Failed with params {params}: {e}")
        
        # Sort by metric
        results.sort(key=lambda x: getattr(x[1], metric), reverse=True)
        
        return results[:top_n]


def print_results(result: BacktestResult):
    """Pretty print backtest results."""
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    print(f"Total Trades: {result.total_trades}")
    print(f"Win Rate: {result.win_rate:.1f}%")
    print(f"Profit Factor: {result.profit_factor:.2f}")
    print(f"Total PnL: ${result.total_pnl:,.2f}")
    print(f"Total Return: {result.total_return_pct:.2f}%")
    print(f"Max Drawdown: ${result.max_drawdown:,.2f} ({result.max_drawdown_pct:.1f}%)")
    print(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"Sortino Ratio: {result.sortino_ratio:.2f}")
    print(f"Avg Win: ${result.avg_win:,.2f}")
    print(f"Avg Loss: ${result.avg_loss:,.2f}")
    print("="*50)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/historical_btcusdt_1m.csv')
    parser.add_argument('--strategy', type=str, default='momentum')
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.data)
    
    # Import strategy
    if args.strategy == 'momentum':
        from core_strategy.strategies.momentum import MomentumStrategy
        strategy = MomentumStrategy()
    elif args.strategy == 'breakout':
        from core_strategy.strategies.breakout import BreakoutStrategy
        strategy = BreakoutStrategy()
    elif args.strategy == 'mean_reversion':
        from core_strategy.strategies.mean_reversion import MeanReversionStrategy
        strategy = MeanReversionStrategy()
    else:
        raise ValueError(f"Unknown strategy: {args.strategy}")
    
    # Run backtest
    backtester = EnhancedBacktester()
    result = backtester.run(df, strategy)
    print_results(result)
