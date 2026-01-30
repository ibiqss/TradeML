# -*- coding: utf-8 -*-
"""
Strategy Individual Backtest Script

Tests each strategy individually to find which ones are profitable.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional
import glob
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from analysis.backtester import EnhancedBacktester, BacktestConfig, print_backtest_results
from core_strategy.strategies.momentum import MomentumStrategy
from core_strategy.strategies.breakout import BreakoutStrategy
from core_strategy.strategies.mean_reversion import MeanReversionStrategy
from core_strategy.strategies.scalping import ScalpingStrategy


def load_historical_data(symbol: str = "BTCUSDT", interval: str = "5m") -> pd.DataFrame:
    """Load historical data from CSV files."""
    pattern = f"data/historical/{symbol}_{interval}*.csv"
    files = glob.glob(pattern)
    
    if not files:
        # Try alternative pattern
        pattern = f"data/historical/*{symbol}*{interval}*.csv"
        files = glob.glob(pattern)
    
    if not files:
        print(f"No data files found for {symbol} {interval}")
        return None
    
    # Load most recent file
    df = pd.read_csv(files[0])
    
    # Ensure proper column names
    df.columns = [c.lower() for c in df.columns]
    
    # Parse timestamp if exists
    if 'timestamp' in df.columns:
        try:
            # Try numeric ms first
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        except:
            # Fallback to string parsing
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
    elif 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
    
    return df


def create_strategy_signal_fn(strategy, balance=10000):
    """Create a backtester-compatible signal function from a strategy."""
    
    def signal_fn(df: pd.DataFrame, idx: int) -> Optional[Dict]:
        if idx < 50:  # Need enough history
            return None
        
        # Get slice of data up to current bar
        data_slice = df.iloc[:idx+1].copy()
        
        # Generate signal
        setup = strategy.generate_signal(data_slice, balance, "BTCUSDT")
        
        if setup is None:
            return None
        
        return {
            'side': 'long' if setup.signal.value == 'long' else 'short',
            'stop_loss': setup.stop_loss,
            'take_profit': setup.take_profit,
            'confidence': setup.confidence,
        }
    
    return signal_fn


def backtest_single_strategy(strategy, strategy_name: str, df: pd.DataFrame, interval: str):
    """Backtest a single strategy and return results."""
    
    print(f"\n{'='*60}")
    print(f"TESTING: {strategy_name} on {interval}")
    print(f"{'='*60}")
    
    config = BacktestConfig(
        initial_capital=10000.0,
        commission_pct=0.0004,  # 0.04% Binance fee
        slippage_pct=0.0003,    # 0.03% slippage
        risk_per_trade_pct=0.01,  # 1% risk
    )
    
    backtester = EnhancedBacktester(config)
    signal_fn = create_strategy_signal_fn(strategy)
    
    result = backtester.run_backtest(df, signal_fn)
    
    return result


def main():
    print("[BACKTEST] Strategy Individual Testing")
    print("=" * 60)
    
    # Load data for multiple timeframes
    intervals = ['1m', '5m']
    
    for interval in intervals:
        df = load_historical_data("BTCUSDT", interval)
        
        if df is None or len(df) < 500:
            print(f"[SKIP] Not enough data for {interval}")
            continue
        
        print(f"\n[DATA] Loaded {len(df)} bars for {interval}")
        
        # Test each strategy
        strategies = {
            "Momentum": MomentumStrategy(),
            "Breakout": BreakoutStrategy(),
            "MeanReversion": MeanReversionStrategy(),
        }
        
        # Add scalping only for 1m
        if interval == "1m":
            strategies["Scalping"] = ScalpingStrategy()
        
        results = {}
        
        for name, strategy in strategies.items():
            try:
                result = backtest_single_strategy(strategy, name, df, interval)
                results[name] = result
                
                # Print summary
                print(f"\n  Trades: {result.total_trades}")
                print(f"  Win Rate: {result.win_rate:.1f}%")
                print(f"  Profit Factor: {result.profit_factor:.2f}")
                print(f"  Total PnL: ${result.total_pnl:.2f}")
                print(f"  Max Drawdown: {result.max_drawdown_pct:.1f}%")
                print(f"  Sharpe Ratio: {result.sharpe_ratio:.2f}")
                
                if result.win_rate > 50 and result.profit_factor > 1.0:
                    print(f"  >>> [PROFITABLE] <<<")
                else:
                    print(f"  >>> [NOT PROFITABLE] <<<")
                    
            except Exception as e:
                print(f"  [ERROR] {name}: {e}")
        
        # Summary table
        print(f"\n\n{'='*80}")
        print(f"SUMMARY: {interval} Timeframe")
        print(f"{'='*80}")
        print(f"{'Strategy':<20} {'Trades':<10} {'Win%':<10} {'PF':<10} {'PnL':<15} {'Verdict'}")
        print("-" * 80)
        
        for name, result in results.items():
            verdict = "GOOD" if result.win_rate > 50 and result.profit_factor > 1.0 else "BAD"
            print(f"{name:<20} {result.total_trades:<10} {result.win_rate:<10.1f} {result.profit_factor:<10.2f} ${result.total_pnl:<14.2f} {verdict}")


if __name__ == "__main__":
    main()
