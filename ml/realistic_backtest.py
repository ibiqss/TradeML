"""
Realistic Backtest Engine

Production-grade backtesting with:
- Slippage modeling
- Spread & commission costs
- Walk-forward analysis
- Monte Carlo stress testing
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import random


@dataclass
class TradingCosts:
    """Exchange trading costs configuration."""
    spread_pct: float = 0.0001      # 0.01% (1 pip)
    commission_pct: float = 0.0004  # 0.04% Binance spot
    slippage_base_pct: float = 0.0002  # Base slippage
    slippage_vol_factor: float = 0.5   # Slippage increases with volatility
    
    def total_cost(self, volatility_ratio: float = 1.0) -> float:
        """Calculate total trading cost as percentage."""
        slippage = self.slippage_base_pct * (1 + self.slippage_vol_factor * (volatility_ratio - 1))
        return self.spread_pct + self.commission_pct + slippage
    
    def apply_entry_cost(self, price: float, side: str, volatility_ratio: float = 1.0) -> float:
        """Apply costs to entry price."""
        cost = self.total_cost(volatility_ratio)
        if side == 'buy':
            return price * (1 + cost)
        else:
            return price * (1 - cost)
    
    def apply_exit_cost(self, price: float, side: str, volatility_ratio: float = 1.0) -> float:
        """Apply costs to exit price."""
        cost = self.total_cost(volatility_ratio)
        if side == 'buy':  # Closing a short
            return price * (1 + cost)
        else:  # Closing a long
            return price * (1 - cost)


@dataclass
class BacktestTrade:
    """Single trade record."""
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    side: str
    quantity: float
    pnl: float
    pnl_pct: float
    costs: float
    exit_reason: str


@dataclass 
class BacktestResult:
    """Complete backtest results."""
    trades: List[BacktestTrade]
    equity_curve: pd.Series
    
    # Performance metrics
    total_return: float = 0.0
    total_return_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_trade: float = 0.0
    trade_count: int = 0
    
    # Additional metrics
    calmar_ratio: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0


class RealisticBacktest:
    """
    Realistic backtest engine with proper cost modeling.
    """
    
    def __init__(
        self,
        initial_capital: float = 10000.0,
        costs: Optional[TradingCosts] = None,
    ):
        self.initial_capital = initial_capital
        self.costs = costs or TradingCosts()
    
    def run(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        stop_loss_pct: float = 0.01,
        take_profit_pct: float = 0.02,
    ) -> BacktestResult:
        """
        Run backtest on price data with signals.
        
        Args:
            df: OHLCV DataFrame
            signals: Series with 1 (buy), -1 (sell), 0 (hold)
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
            
        Returns:
            BacktestResult with all metrics
        """
        capital = self.initial_capital
        position = None
        trades = []
        equity = [capital]
        
        # Calculate volatility for slippage
        volatility = df['close'].pct_change().rolling(20).std()
        vol_mean = volatility.mean()
        
        for i in range(len(df)):
            current_time = df.index[i]
            price = df['close'].iloc[i]
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            
            vol_ratio = volatility.iloc[i] / vol_mean if pd.notna(volatility.iloc[i]) else 1.0
            
            # Check position SL/TP
            if position:
                entry = position['entry']
                sl = position['sl']
                tp = position['tp']
                
                exit_price = None
                exit_reason = None
                
                if position['side'] == 'long':
                    if low <= sl:
                        exit_price = sl
                        exit_reason = 'stop_loss'
                    elif high >= tp:
                        exit_price = tp
                        exit_reason = 'take_profit'
                
                if exit_price:
                    # Apply exit costs
                    exit_price_with_costs = self.costs.apply_exit_cost(
                        exit_price, 'sell', vol_ratio
                    )
                    
                    pnl = (exit_price_with_costs - entry) * position['qty']
                    pnl_pct = (exit_price_with_costs - entry) / entry
                    costs_paid = (exit_price - exit_price_with_costs) * position['qty']
                    
                    trades.append(BacktestTrade(
                        entry_time=position['entry_time'],
                        exit_time=current_time,
                        entry_price=position['entry_raw'],
                        exit_price=exit_price,
                        side=position['side'],
                        quantity=position['qty'],
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        costs=position['costs'] + costs_paid,
                        exit_reason=exit_reason
                    ))
                    
                    capital += exit_price_with_costs * position['qty']
                    position = None
            
            # Check for new signal
            if position is None and i < len(signals):
                signal = signals.iloc[i] if hasattr(signals, 'iloc') else signals[i]
                
                if signal == 1:  # Buy
                    entry_with_costs = self.costs.apply_entry_cost(price, 'buy', vol_ratio)
                    qty = capital / entry_with_costs
                    costs_paid = (entry_with_costs - price) * qty
                    
                    position = {
                        'side': 'long',
                        'entry': entry_with_costs,
                        'entry_raw': price,
                        'entry_time': current_time,
                        'qty': qty,
                        'sl': price * (1 - stop_loss_pct),
                        'tp': price * (1 + take_profit_pct),
                        'costs': costs_paid,
                    }
                    capital = 0
            
            # Update equity
            if position:
                current_value = position['qty'] * price
                equity.append(current_value)
            else:
                equity.append(capital)
        
        # Close remaining position
        if position:
            final_price = df['close'].iloc[-1]
            exit_price_with_costs = self.costs.apply_exit_cost(final_price, 'sell', 1.0)
            
            pnl = (exit_price_with_costs - position['entry']) * position['qty']
            
            trades.append(BacktestTrade(
                entry_time=position['entry_time'],
                exit_time=df.index[-1],
                entry_price=position['entry_raw'],
                exit_price=final_price,
                side=position['side'],
                quantity=position['qty'],
                pnl=pnl,
                pnl_pct=(exit_price_with_costs - position['entry']) / position['entry'],
                costs=position['costs'] + (final_price - exit_price_with_costs) * position['qty'],
                exit_reason='end_of_data'
            ))
            
            capital = exit_price_with_costs * position['qty']
            equity[-1] = capital
        
        # Calculate metrics
        equity_series = pd.Series(equity)
        result = self._calculate_metrics(trades, equity_series)
        
        return result
    
    def _calculate_metrics(
        self,
        trades: List[BacktestTrade],
        equity_curve: pd.Series,
    ) -> BacktestResult:
        """Calculate comprehensive performance metrics."""
        
        if not trades:
            return BacktestResult(
                trades=[],
                equity_curve=equity_curve,
            )
        
        # Basic metrics
        final_equity = equity_curve.iloc[-1]
        total_return = final_equity - self.initial_capital
        total_return_pct = total_return / self.initial_capital * 100
        
        # Win/loss analysis
        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        
        win_rate = len(wins) / len(trades) if trades else 0
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        avg_trade = np.mean(pnls)
        
        # Profit factor
        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # Drawdown
        running_max = equity_curve.cummax()
        drawdown = (running_max - equity_curve) / running_max
        max_dd_pct = drawdown.max()
        max_dd = (running_max - equity_curve).max()
        
        # Sharpe & Sortino
        returns = equity_curve.pct_change().dropna()
        if len(returns) > 1 and returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(252 * 24 * 60)  # Annualized for 1m
        else:
            sharpe = 0
        
        negative_returns = returns[returns < 0]
        if len(negative_returns) > 0:
            downside_std = np.sqrt((negative_returns ** 2).mean())
            sortino = returns.mean() / downside_std * np.sqrt(252 * 24 * 60) if downside_std > 0 else 0
        else:
            sortino = sharpe
        
        # Calmar ratio
        calmar = (total_return_pct / 100) / max_dd_pct if max_dd_pct > 0 else 0
        
        # Consecutive wins/losses
        max_cons_wins, max_cons_losses = self._consecutive_wins_losses(pnls)
        
        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            total_return=total_return,
            total_return_pct=total_return_pct,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            max_drawdown_pct=max_dd_pct * 100,
            win_rate=win_rate * 100,
            profit_factor=profit_factor,
            avg_trade=avg_trade,
            trade_count=len(trades),
            calmar_ratio=calmar,
            avg_win=avg_win,
            avg_loss=avg_loss,
            max_consecutive_wins=max_cons_wins,
            max_consecutive_losses=max_cons_losses,
        )
    
    def _consecutive_wins_losses(self, pnls: List[float]) -> Tuple[int, int]:
        """Calculate max consecutive wins and losses."""
        max_wins = 0
        max_losses = 0
        current_wins = 0
        current_losses = 0
        
        for pnl in pnls:
            if pnl > 0:
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)
        
        return max_wins, max_losses


class WalkForwardAnalyzer:
    """
    Walk-forward analysis for robust strategy validation.
    
    Splits data into multiple train/test periods and
    validates out-of-sample performance.
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        train_pct: float = 0.7,
    ):
        self.n_splits = n_splits
        self.train_pct = train_pct
    
    def analyze(
        self,
        df: pd.DataFrame,
        strategy_func,  # Function that returns signals given data
        backtest_engine: RealisticBacktest,
    ) -> Dict:
        """
        Run walk-forward analysis.
        
        Args:
            df: Full OHLCV data
            strategy_func: Function(train_data) -> signals for test
            backtest_engine: RealisticBacktest instance
            
        Returns:
            Dict with all period results and aggregate metrics
        """
        total_len = len(df)
        period_len = total_len // self.n_splits
        
        results = []
        
        for i in range(self.n_splits):
            # Define train/test split
            start_idx = i * period_len
            end_idx = min((i + 2) * period_len, total_len)
            
            if end_idx > total_len:
                break
            
            train_end = start_idx + int(period_len * self.train_pct)
            
            train_data = df.iloc[start_idx:train_end]
            test_data = df.iloc[train_end:end_idx]
            
            if len(train_data) < 50 or len(test_data) < 10:
                continue
            
            # Train strategy and get signals for test period
            signals = strategy_func(train_data, test_data)
            
            # Backtest on test period
            result = backtest_engine.run(test_data, signals)
            
            results.append({
                'period': i + 1,
                'train_start': train_data.index[0],
                'train_end': train_data.index[-1],
                'test_start': test_data.index[0],
                'test_end': test_data.index[-1],
                'return_pct': result.total_return_pct,
                'sharpe': result.sharpe_ratio,
                'max_dd': result.max_drawdown_pct,
                'trades': result.trade_count,
                'win_rate': result.win_rate,
            })
        
        # Aggregate
        if results:
            avg_return = np.mean([r['return_pct'] for r in results])
            avg_sharpe = np.mean([r['sharpe'] for r in results])
            avg_dd = np.mean([r['max_dd'] for r in results])
            consistency = sum(1 for r in results if r['return_pct'] > 0) / len(results)
        else:
            avg_return = avg_sharpe = avg_dd = consistency = 0
        
        return {
            'periods': results,
            'avg_return': avg_return,
            'avg_sharpe': avg_sharpe,
            'avg_max_dd': avg_dd,
            'consistency': consistency,
            'n_periods': len(results),
        }


class MonteCarloSimulator:
    """
    Monte Carlo simulation for equity curve stress testing.
    
    Randomizes trade order and adds noise to estimate
    worst-case scenarios.
    """
    
    def __init__(self, n_simulations: int = 1000):
        self.n_simulations = n_simulations
    
    def simulate(
        self,
        trades: List[BacktestTrade],
        initial_capital: float = 10000.0,
    ) -> Dict:
        """
        Run Monte Carlo simulation on trade results.
        
        Args:
            trades: List of BacktestTrade from backtest
            initial_capital: Starting capital
            
        Returns:
            Dict with simulation results
        """
        if not trades:
            return {'error': 'No trades to simulate'}
        
        pnls = [t.pnl for t in trades]
        final_equities = []
        max_drawdowns = []
        
        for _ in range(self.n_simulations):
            # Shuffle trade order
            shuffled = pnls.copy()
            random.shuffle(shuffled)
            
            # Add random noise (±10% to each PnL)
            noisy = [p * (1 + random.uniform(-0.1, 0.1)) for p in shuffled]
            
            # Calculate equity curve
            equity = [initial_capital]
            for pnl in noisy:
                equity.append(equity[-1] + pnl)
            
            final_equities.append(equity[-1])
            
            # Max drawdown
            peak = initial_capital
            max_dd = 0
            for e in equity:
                if e > peak:
                    peak = e
                dd = (peak - e) / peak
                if dd > max_dd:
                    max_dd = dd
            max_drawdowns.append(max_dd)
        
        # Statistics
        return {
            'mean_final_equity': np.mean(final_equities),
            'median_final_equity': np.median(final_equities),
            'std_final_equity': np.std(final_equities),
            'percentile_5': np.percentile(final_equities, 5),
            'percentile_95': np.percentile(final_equities, 95),
            'worst_case': min(final_equities),
            'best_case': max(final_equities),
            'mean_max_dd': np.mean(max_drawdowns) * 100,
            'worst_max_dd': max(max_drawdowns) * 100,
            'probability_profit': sum(1 for e in final_equities if e > initial_capital) / len(final_equities),
        }
