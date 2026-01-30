# -*- coding: utf-8 -*-
"""
Backtest HTF Strategies (15m, 1h)

Test the new trend following and pullback strategies.
"""

import pandas as pd
import numpy as np
import glob
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.backtester import EnhancedBacktester, BacktestConfig
from core_strategy.strategies.trend_following import TrendFollowingStrategy, PullbackStrategy


def load_data(symbol="BTCUSDT", interval="15m"):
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
    
    def signal_fn(df, idx):
        if idx < 70:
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


def backtest_strategy(name, strategy, df, interval):
    """Run backtest on a strategy."""
    
    print(f"\n{'='*60}")
    print(f"TESTING: {name} on {interval}")
    print(f"{'='*60}")
    
    config = BacktestConfig(
        initial_capital=10000.0,
        commission_pct=0.0004,  # 0.04%
        slippage_pct=0.0002,   # Less slippage on HTF
        risk_per_trade_pct=0.01,
    )
    
    backtester = EnhancedBacktester(config)
    result = backtester.run_backtest(df, create_signal_fn(strategy))
    
    return {
        'name': name,
        'trades': result.total_trades,
        'win_rate': result.win_rate,
        'pf': result.profit_factor,
        'pnl': result.total_pnl,
        'max_dd': result.max_drawdown_pct,
        'sharpe': result.sharpe_ratio,
    }


def main():
    print("[BACKTEST] Higher Timeframe Strategies")
    print("=" * 60)
    
    # Test on 15m (main entry)
    for interval in ['15m', '1h']:
        df = load_data("BTCUSDT", interval)
        
        if df is None or len(df) < 200:
            print(f"[SKIP] No data for {interval}")
            continue
        
        print(f"\n[DATA] {interval}: {len(df)} bars")
        
        strategies = {
            "TrendFollowing": TrendFollowingStrategy(),
            "Pullback": PullbackStrategy(),
        }
        
        results = []
        
        for name, strategy in strategies.items():
            try:
                r = backtest_strategy(name, strategy, df, interval)
                results.append(r)
                
                print(f"  Trades: {r['trades']}")
                print(f"  Win Rate: {r['win_rate']:.1f}%")
                print(f"  Profit Factor: {r['pf']:.2f}")
                print(f"  PnL: ${r['pnl']:.2f}")
                print(f"  Max DD: {r['max_dd']:.1f}%")
                
                if r['pf'] > 1.0 and r['win_rate'] > 45:
                    print(f"  >>> [PROFITABLE] <<<")
                else:
                    print(f"  >>> [NOT YET PROFITABLE] <<<")
                    
            except Exception as e:
                print(f"  [ERROR] {name}: {e}")
                import traceback
                traceback.print_exc()
        
        # Summary
        print(f"\n{'='*70}")
        print(f"SUMMARY: {interval}")
        print(f"{'='*70}")
        print(f"{'Strategy':<20} {'Trades':<8} {'Win%':<8} {'PF':<8} {'PnL':<12} {'Status'}")
        print("-" * 70)
        
        for r in results:
            status = "GOOD!" if r['pf'] > 1.0 and r['win_rate'] > 45 else "NEEDS WORK"
            print(f"{r['name']:<20} {r['trades']:<8} {r['win_rate']:<8.1f} {r['pf']:<8.2f} ${r['pnl']:<11.2f} {status}")


if __name__ == "__main__":
    main()
