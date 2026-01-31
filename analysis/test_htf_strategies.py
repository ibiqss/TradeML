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
    print("[BACKTEST] 1h Timeframe Strategies - BTC Only")
    print("=" * 60)
    
    # BTC only (ETH needs separate optimization)
    symbols = ['BTCUSDT']
    
    for symbol in symbols:
        print(f"\n{'='*60}")
        print(f"SYMBOL: {symbol}")
        print(f"{'='*60}")
        
        df = load_data(symbol, "1h")
        
        if df is None or len(df) < 200:
            print(f"[SKIP] No data for {symbol}")
            continue
        
        print(f"[DATA] 1h: {len(df)} bars")
        
        strategies = {
            "TrendFollowing": TrendFollowingStrategy(),
            "Pullback": PullbackStrategy(),
        }
        
        results = []
        
        for name, strategy in strategies.items():
            try:
                r = backtest_strategy(name, strategy, df, "1h")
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
        print(f"\n{'-'*70}")
        print(f"{'Strategy':<20} {'Trades':<8} {'Win%':<8} {'PF':<8} {'PnL':<12} {'Status'}")
        print("-" * 70)
        
        for r in results:
            status = "GOOD!" if r['pf'] > 1.0 and r['win_rate'] > 45 else "NEEDS WORK"
            print(f"{r['name']:<20} {r['trades']:<8} {r['win_rate']:<8.1f} {r['pf']:<8.2f} ${r['pnl']:<11.2f} {status}")


def grid_search():
    """Grid search for optimal ATR multiplier and R:R ratio."""
    print("\n" + "=" * 70)
    print("GRID SEARCH: ATR Multiplier & Risk/Reward")
    print("=" * 70)
    
    df = load_data("BTCUSDT", "1h")
    if df is None or len(df) < 200:
        print("[ERROR] No data")
        return
    
    print(f"[DATA] 1h: {len(df)} bars")
    
    # Grid
    atr_values = [0.8, 1.0, 1.2, 1.5, 1.8]
    rr_values = [1.5, 2.0, 2.5, 3.0]
    
    results = []
    
    for atr_mult in atr_values:
        for rr in rr_values:
            params = {
                "atr_sl_mult": atr_mult,
                "risk_reward": rr,
                "rsi_filter_enabled": True,
                "rsi_long_max": 80,
                "rsi_short_min": 20,
            }
            
            strategy = TrendFollowingStrategy(params)
            
            config = BacktestConfig(
                initial_capital=10000.0,
                commission_pct=0.0004,
                slippage_pct=0.0002,
                risk_per_trade_pct=0.005,
            )
            
            backtester = EnhancedBacktester(config)
            result = backtester.run_backtest(df, create_signal_fn(strategy))
            
            if result.total_trades >= 10:
                results.append({
                    'atr': atr_mult,
                    'rr': rr,
                    'trades': result.total_trades,
                    'win_rate': result.win_rate,
                    'pf': result.profit_factor,
                    'pnl': result.total_pnl,
                    'max_dd': result.max_drawdown_pct,
                })
    
    # Sort by PF
    results.sort(key=lambda x: x['pf'], reverse=True)
    
    print(f"\n{'ATR':<6} {'R:R':<6} {'Trades':<8} {'Win%':<8} {'PF':<8} {'PnL':<12} {'MaxDD':<8}")
    print("-" * 70)
    
    for r in results[:10]:
        print(f"{r['atr']:<6.1f} {r['rr']:<6.1f} {r['trades']:<8} {r['win_rate']:<8.1f} {r['pf']:<8.2f} ${r['pnl']:<11.2f} {r['max_dd']:<8.1f}")
    
    if results:
        best = results[0]
        print(f"\nBEST: ATR={best['atr']}, R:R={best['rr']} → PF={best['pf']:.2f}, Win={best['win_rate']:.1f}%")
        return best
    return None


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "grid":
        grid_search()
    else:
        main()
