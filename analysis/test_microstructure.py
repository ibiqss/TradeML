# -*- coding: utf-8 -*-
"""
Microstructure Strategy Backtest

Tests the new Order Flow, Liquidity Grab, and Volume Profile strategies.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional
import glob
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.backtester import EnhancedBacktester, BacktestConfig
from core_strategy.strategies.order_flow import OrderFlowStrategy
from core_strategy.strategies.liquidity_grab import LiquidityGrabStrategy
from core_strategy.strategies.volume_profile import VolumeProfileStrategy


def load_data(symbol: str = "BTCUSDT", interval: str = "5m") -> pd.DataFrame:
    """Load historical data."""
    pattern = f"data/historical/{symbol}_{interval}*.csv"
    files = glob.glob(pattern)
    if not files:
        pattern = f"data/historical/*{symbol}*{interval}*.csv"
        files = glob.glob(pattern)
    if not files:
        return None
    
    df = pd.read_csv(files[0])
    df.columns = [c.lower() for c in df.columns]
    
    if 'timestamp' in df.columns:
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        except:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
    
    return df


def create_signal_fn(strategy, balance=10000):
    """Create backtester-compatible signal function."""
    
    def signal_fn(df: pd.DataFrame, idx: int) -> Optional[Dict]:
        if idx < 120:
            return None
        
        data_slice = df.iloc[:idx+1].copy()
        setup = strategy.generate_signal(data_slice, balance, "BTCUSDT")
        
        if setup is None:
            return None
        
        return {
            'side': 'long' if setup.signal.value == 'long' else 'short',
            'stop_loss': setup.stop_loss,
            'take_profit': setup.take_profit,
        }
    
    return signal_fn


def backtest_strategy(name: str, strategy, df: pd.DataFrame) -> Dict:
    """Run backtest on a single strategy."""
    
    print(f"\n{'='*60}")
    print(f"TESTING: {name}")
    print(f"{'='*60}")
    
    config = BacktestConfig(
        initial_capital=10000.0,
        commission_pct=0.0004,
        slippage_pct=0.0003,
        risk_per_trade_pct=0.01,
    )
    
    backtester = EnhancedBacktester(config)
    result = backtester.run_backtest(df, create_signal_fn(strategy))
    
    return {
        'name': name,
        'trades': result.total_trades,
        'win_rate': result.win_rate,
        'profit_factor': result.profit_factor,
        'pnl': result.total_pnl,
        'max_dd': result.max_drawdown_pct,
        'sharpe': result.sharpe_ratio,
    }


def main():
    print("[BACKTEST] Microstructure Strategy Testing")
    print("=" * 60)
    
    # Test on multiple timeframes
    for interval in ['1m', '5m']:
        df = load_data("BTCUSDT", interval)
        
        if df is None or len(df) < 500:
            print(f"[SKIP] Not enough data for {interval}")
            continue
        
        print(f"\n[DATA] {interval}: {len(df)} bars")
        
        strategies = {
            "OrderFlow": OrderFlowStrategy(),
            "LiquidityGrab": LiquidityGrabStrategy(),
            "VolumeProfile": VolumeProfileStrategy(),
        }
        
        results = []
        
        for name, strategy in strategies.items():
            try:
                r = backtest_strategy(name, strategy, df)
                results.append(r)
                
                print(f"  Trades: {r['trades']}")
                print(f"  Win Rate: {r['win_rate']:.1f}%")
                print(f"  Profit Factor: {r['profit_factor']:.2f}")
                print(f"  PnL: ${r['pnl']:.2f}")
                print(f"  Max DD: {r['max_dd']:.1f}%")
                
                if r['profit_factor'] > 1.0 and r['win_rate'] > 45:
                    print(f"  >>> [PROFITABLE] <<<")
                else:
                    print(f"  >>> [NOT PROFITABLE] <<<")
                    
            except Exception as e:
                print(f"  [ERROR] {name}: {e}")
                import traceback
                traceback.print_exc()
        
        # Summary
        print(f"\n\n{'='*80}")
        print(f"SUMMARY: {interval}")
        print(f"{'='*80}")
        print(f"{'Strategy':<20} {'Trades':<10} {'Win%':<10} {'PF':<10} {'PnL':<15} {'Verdict'}")
        print("-" * 80)
        
        for r in results:
            verdict = "GOOD" if r['profit_factor'] > 1.0 and r['win_rate'] > 45 else "BAD"
            print(f"{r['name']:<20} {r['trades']:<10} {r['win_rate']:<10.1f} {r['profit_factor']:<10.2f} ${r['pnl']:<14.2f} {verdict}")


if __name__ == "__main__":
    main()
