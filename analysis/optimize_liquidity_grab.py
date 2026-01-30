# -*- coding: utf-8 -*-
"""
FAST LiquidityGrab Optimizer - Simplified version
"""

import pandas as pd
import numpy as np
import glob
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_data():
    files = glob.glob("data/historical/BTCUSDT_5m*.csv")
    if not files:
        return None
    df = pd.read_csv(files[0])
    df.columns = [c.lower() for c in df.columns]
    return df


def backtest_params(df, tp_pct, sl_pct, swing_lb=20, vol_spike=2.0):
    """Simple vectorized backtest."""
    
    trades = []
    capital = 10000
    position = None
    
    # Precompute
    swing_low = df['low'].rolling(swing_lb).min().shift(1)
    swing_high = df['high'].rolling(swing_lb).max().shift(1)
    vol_avg = df['volume'].rolling(20).mean()
    vol_ratio = df['volume'] / vol_avg
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / loss.replace(0, 0.001)))
    
    for i in range(swing_lb + 20, len(df) - 1):
        if position is None:
            # Check entry
            low = df['low'].iloc[i]
            high = df['high'].iloc[i]
            close = df['close'].iloc[i]
            sw_low = swing_low.iloc[i]
            sw_high = swing_high.iloc[i]
            
            # Long: grab below + reverse
            if low < sw_low * 0.999 and close > sw_low and vol_ratio.iloc[i] > vol_spike and rsi.iloc[i] < 35:
                position = {
                    'side': 'long',
                    'entry': close,
                    'sl': close * (1 - sl_pct),
                    'tp': close * (1 + tp_pct),
                    'entry_bar': i
                }
            # Short: grab above + reverse
            elif high > sw_high * 1.001 and close < sw_high and vol_ratio.iloc[i] > vol_spike and rsi.iloc[i] > 65:
                position = {
                    'side': 'short',
                    'entry': close,
                    'sl': close * (1 + sl_pct),
                    'tp': close * (1 - tp_pct),
                    'entry_bar': i
                }
        else:
            # Check exit
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            
            if position['side'] == 'long':
                if low <= position['sl']:
                    pnl = -sl_pct * capital * 0.01
                    trades.append({'pnl': pnl, 'win': False})
                    position = None
                elif high >= position['tp']:
                    pnl = tp_pct * capital * 0.01
                    trades.append({'pnl': pnl, 'win': True})
                    position = None
            else:
                if high >= position['sl']:
                    pnl = -sl_pct * capital * 0.01
                    trades.append({'pnl': pnl, 'win': False})
                    position = None
                elif low <= position['tp']:
                    pnl = tp_pct * capital * 0.01
                    trades.append({'pnl': pnl, 'win': True})
                    position = None
            
            # Time exit (max 50 bars)
            if position and (i - position['entry_bar']) > 50:
                close = df['close'].iloc[i]
                if position['side'] == 'long':
                    pnl = (close - position['entry']) / position['entry'] * capital * 0.01
                else:
                    pnl = (position['entry'] - close) / position['entry'] * capital * 0.01
                trades.append({'pnl': pnl, 'win': pnl > 0})
                position = None
    
    if not trades:
        return {'trades': 0, 'win_rate': 0, 'pnl': 0, 'pf': 0}
    
    wins = sum(1 for t in trades if t['win'])
    total_pnl = sum(t['pnl'] for t in trades)
    gross_profit = sum(t['pnl'] for t in trades if t['pnl'] > 0)
    gross_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
    
    return {
        'trades': len(trades),
        'win_rate': wins / len(trades) * 100,
        'pnl': total_pnl,
        'pf': gross_profit / gross_loss if gross_loss > 0 else 0
    }


def main():
    print("[FAST OPTIMIZER] LiquidityGrab")
    print("=" * 60)
    
    df = load_data()
    if df is None:
        print("[ERROR] No data")
        return
    
    print(f"[DATA] {len(df)} bars")
    
    # Focused grid - TP/SL combinations
    tp_values = [0.003, 0.004, 0.005, 0.006, 0.008, 0.01]
    sl_values = [0.001, 0.0015, 0.002, 0.0025, 0.003]
    
    results = []
    total = len(tp_values) * len(sl_values)
    
    print(f"Testing {total} combinations...")
    
    for tp in tp_values:
        for sl in sl_values:
            r = backtest_params(df, tp, sl)
            if r['trades'] >= 5:
                results.append({
                    'tp': tp, 'sl': sl,
                    **r
                })
    
    # Sort by PF
    results.sort(key=lambda x: x['pf'], reverse=True)
    
    print("\n" + "=" * 70)
    print("TOP 10 RESULTS")
    print("=" * 70)
    print(f"{'TP%':<8} {'SL%':<8} {'Trades':<8} {'Win%':<10} {'PF':<8} {'PnL':<12} {'Status'}")
    print("-" * 70)
    
    for r in results[:10]:
        status = "GOOD!" if r['pf'] > 1.0 and r['win_rate'] > 50 else ""
        print(f"{r['tp']*100:<8.2f} {r['sl']*100:<8.2f} {r['trades']:<8} {r['win_rate']:<10.1f} {r['pf']:<8.2f} ${r['pnl']:<11.2f} {status}")
    
    # Best profitable
    profitable = [r for r in results if r['pf'] > 1.0 and r['win_rate'] > 50]
    if profitable:
        print("\n" + "=" * 70)
        print("BEST PROFITABLE CONFIG:")
        best = profitable[0]
        print(f"  TP = {best['tp']*100:.2f}%")
        print(f"  SL = {best['sl']*100:.2f}%")
        print(f"  Trades: {best['trades']}, Win Rate: {best['win_rate']:.1f}%")
        print(f"  Profit Factor: {best['pf']:.2f}")
        print(f"  Total PnL: ${best['pnl']:.2f}")
    else:
        print("\n[WARNING] No profitable config found")


if __name__ == "__main__":
    main()
