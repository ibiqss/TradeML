# -*- coding: utf-8 -*-
"""
Strategy Parameter Optimizer - Grid Search

Finds optimal parameters for each strategy via grid search.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from itertools import product
import glob
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.backtester import EnhancedBacktester, BacktestConfig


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


class MomentumOptimizer:
    """Grid search for Momentum strategy."""
    
    PARAM_GRID = {
        'fast_period': [5, 8, 12, 20],
        'slow_period': [21, 34, 55, 89],
        'atr_multiplier': [1.5, 2.0, 2.5, 3.0],
        'min_trend_strength': [0.001, 0.002, 0.003, 0.005],
    }
    
    @staticmethod
    def signal_fn(df: pd.DataFrame, idx: int, params: Dict) -> Optional[Dict]:
        if idx < params['slow_period'] + 10:
            return None
        
        data = df.iloc[:idx+1]
        close = data['close']
        
        fast = close.ewm(span=params['fast_period'], adjust=False).mean()
        slow = close.ewm(span=params['slow_period'], adjust=False).mean()
        
        fast_curr = fast.iloc[-1]
        slow_curr = slow.iloc[-1]
        current_price = close.iloc[-1]
        
        # ATR
        high = data['high']
        low = data['low']
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        
        separation = abs(fast_curr - slow_curr) / current_price
        
        if separation < params['min_trend_strength']:
            return None
        
        if fast_curr > slow_curr:
            side = 'long'
            stop_loss = current_price - atr * params['atr_multiplier']
            take_profit = current_price + atr * params['atr_multiplier'] * 2
        else:
            side = 'short'
            stop_loss = current_price + atr * params['atr_multiplier']
            take_profit = current_price - atr * params['atr_multiplier'] * 2
        
        return {'side': side, 'stop_loss': stop_loss, 'take_profit': take_profit}


class BreakoutOptimizer:
    """Grid search for Breakout strategy."""
    
    PARAM_GRID = {
        'bb_period': [15, 20, 25],
        'keltner_mult': [1.0, 1.5, 2.0],
        'min_squeeze_bars': [3, 5, 8],
        'atr_multiplier': [1.5, 2.0, 2.5],
    }
    
    @staticmethod
    def signal_fn(df: pd.DataFrame, idx: int, params: Dict) -> Optional[Dict]:
        if idx < params['bb_period'] + 15:
            return None
        
        data = df.iloc[:idx+1]
        close = data['close']
        high = data['high']
        low = data['low']
        current_price = close.iloc[-1]
        
        # Bollinger
        bb_sma = close.rolling(params['bb_period']).mean()
        bb_std = close.rolling(params['bb_period']).std()
        bb_upper = bb_sma + bb_std * 2
        bb_lower = bb_sma - bb_std * 2
        
        # Keltner
        tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
        atr = tr.rolling(params['bb_period']).mean()
        kc_upper = bb_sma + atr * params['keltner_mult']
        kc_lower = bb_sma - atr * params['keltner_mult']
        
        # Squeeze
        squeeze = (bb_lower > kc_lower) & (bb_upper < kc_upper)
        recent = squeeze.iloc[-(params['min_squeeze_bars']+1):-1]
        
        if recent.sum() < params['min_squeeze_bars'] or squeeze.iloc[-1]:
            return None
        
        momentum = close.iloc[-1] - bb_sma.iloc[-1]
        
        if momentum > 0:
            side = 'long'
            stop_loss = current_price - atr.iloc[-1] * params['atr_multiplier']
            take_profit = current_price + atr.iloc[-1] * params['atr_multiplier'] * 2
        else:
            side = 'short'
            stop_loss = current_price + atr.iloc[-1] * params['atr_multiplier']
            take_profit = current_price - atr.iloc[-1] * params['atr_multiplier'] * 2
        
        return {'side': side, 'stop_loss': stop_loss, 'take_profit': take_profit}


def run_optimization(optimizer_class, df: pd.DataFrame, max_combos: int = 100):
    """Run grid search optimization."""
    
    config = BacktestConfig(
        initial_capital=10000.0,
        commission_pct=0.0004,
        slippage_pct=0.0003,
        risk_per_trade_pct=0.01,
    )
    
    param_grid = optimizer_class.PARAM_GRID
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    
    all_combos = list(product(*values))
    if len(all_combos) > max_combos:
        np.random.shuffle(all_combos)
        all_combos = all_combos[:max_combos]
    
    print(f"Testing {len(all_combos)} parameter combinations...")
    
    results = []
    
    for i, combo in enumerate(all_combos):
        params = dict(zip(keys, combo))
        
        def signal_fn(df, idx):
            return optimizer_class.signal_fn(df, idx, params)
        
        backtester = EnhancedBacktester(config)
        result = backtester.run_backtest(df, signal_fn)
        
        results.append({
            'params': params,
            'trades': result.total_trades,
            'win_rate': result.win_rate,
            'profit_factor': result.profit_factor,
            'pnl': result.total_pnl,
            'max_dd': result.max_drawdown_pct,
            'sharpe': result.sharpe_ratio,
        })
        
        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{len(all_combos)}")
    
    # Sort by profit factor
    results.sort(key=lambda x: x['profit_factor'], reverse=True)
    
    return results


def main():
    print("[OPTIMIZER] Strategy Parameter Optimization")
    print("=" * 60)
    
    # Load 5m data (less noise)
    df = load_data("BTCUSDT", "5m")
    if df is None or len(df) < 1000:
        print("[ERROR] Not enough data")
        return
    
    print(f"[DATA] Loaded {len(df)} bars")
    
    # Optimize Momentum
    print("\n" + "=" * 60)
    print("OPTIMIZING: Momentum Strategy")
    print("=" * 60)
    
    momentum_results = run_optimization(MomentumOptimizer, df, max_combos=80)
    
    print("\nTOP 5 Momentum Configs:")
    print("-" * 80)
    for i, r in enumerate(momentum_results[:5]):
        print(f"{i+1}. PF={r['profit_factor']:.2f} Win={r['win_rate']:.1f}% PnL=${r['pnl']:.0f} Trades={r['trades']}")
        print(f"   Params: {r['params']}")
    
    # Optimize Breakout
    print("\n" + "=" * 60)
    print("OPTIMIZING: Breakout Strategy")
    print("=" * 60)
    
    breakout_results = run_optimization(BreakoutOptimizer, df, max_combos=50)
    
    print("\nTOP 5 Breakout Configs:")
    print("-" * 80)
    for i, r in enumerate(breakout_results[:5]):
        print(f"{i+1}. PF={r['profit_factor']:.2f} Win={r['win_rate']:.1f}% PnL=${r['pnl']:.0f} Trades={r['trades']}")
        print(f"   Params: {r['params']}")
    
    # Best overall
    print("\n" + "=" * 60)
    print("BEST CONFIGURATIONS")
    print("=" * 60)
    
    all_results = [('Momentum', r) for r in momentum_results[:3]] + [('Breakout', r) for r in breakout_results[:3]]
    all_results.sort(key=lambda x: x[1]['profit_factor'], reverse=True)
    
    for name, r in all_results:
        profitable = "PROFITABLE" if r['profit_factor'] > 1.0 and r['win_rate'] > 45 else "NOT PROFITABLE"
        print(f"\n{name}: {profitable}")
        print(f"  PF={r['profit_factor']:.2f} Win={r['win_rate']:.1f}% PnL=${r['pnl']:.0f}")
        print(f"  Params: {r['params']}")


if __name__ == "__main__":
    main()
