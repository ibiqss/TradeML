# -*- coding: utf-8 -*-
"""
Simple BTC 1H Strategy

Rules:
- LONG: EMA20 > EMA50, price > EMA20
- SHORT: EMA20 < EMA50, price < EMA20
- SL: 1.5 ATR
- TP: 3 ATR (2:1 R:R)
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum


class Signal(Enum):
    LONG = "long"
    SHORT = "short"


@dataclass
class TradeSetup:
    signal: Signal
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    atr: float


class SimpleStrategy:
    """
    Simple EMA Crossover Strategy for BTC 1H
    
    No complex filters. Just trend + pullback.
    """
    
    def __init__(
        self,
        ema_fast: int = 20,
        ema_slow: int = 50,
        atr_period: int = 14,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        risk_pct: float = 0.01,  # 1% risk per trade
    ):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.risk_pct = risk_pct
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
    ) -> Optional[TradeSetup]:
        """Generate trading signal from OHLCV data."""
        
        if len(df) < self.ema_slow + 10:
            return None
        
        # Calculate indicators
        close = df['close']
        high = df['high']
        low = df['low']
        
        ema_fast = close.ewm(span=self.ema_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.ema_slow, adjust=False).mean()
        
        # ATR
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(self.atr_period).mean().iloc[-1]
        
        # Current values
        current_price = close.iloc[-1]
        ema_f = ema_fast.iloc[-1]
        ema_s = ema_slow.iloc[-1]
        
        signal = None
        
        # LONG: Uptrend + price above fast EMA
        if ema_f > ema_s and current_price > ema_f:
            signal = Signal.LONG
        
        # SHORT: Downtrend + price below fast EMA  
        elif ema_f < ema_s and current_price < ema_f:
            signal = Signal.SHORT
        
        if signal is None:
            return None
        
        # Calculate SL/TP
        if signal == Signal.LONG:
            stop_loss = current_price - (atr * self.sl_atr_mult)
            take_profit = current_price + (atr * self.tp_atr_mult)
        else:
            stop_loss = current_price + (atr * self.sl_atr_mult)
            take_profit = current_price - (atr * self.tp_atr_mult)
        
        # Position sizing (risk-based)
        risk_amount = balance * self.risk_pct
        sl_distance = abs(current_price - stop_loss)
        position_size = risk_amount / sl_distance if sl_distance > 0 else 0
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            atr=atr,
        )


def backtest_simple(df: pd.DataFrame, strategy: SimpleStrategy, initial_balance: float = 10000) -> Dict:
    """Quick backtest for the simple strategy."""
    
    balance = initial_balance
    position = None
    trades = []
    
    for i in range(60, len(df)):
        current_df = df.iloc[:i+1]
        bar = df.iloc[i]
        high, low, close = bar['high'], bar['low'], bar['close']
        
        # Check exit
        if position is not None:
            exit_price = None
            exit_reason = None
            
            if position['side'] == 'long':
                if low <= position['sl']:
                    exit_price = position['sl']
                    exit_reason = 'SL'
                elif high >= position['tp']:
                    exit_price = position['tp']
                    exit_reason = 'TP'
            else:
                if high >= position['sl']:
                    exit_price = position['sl']
                    exit_reason = 'SL'
                elif low <= position['tp']:
                    exit_price = position['tp']
                    exit_reason = 'TP'
            
            if exit_price:
                if position['side'] == 'long':
                    pnl = (exit_price - position['entry']) * position['size']
                else:
                    pnl = (position['entry'] - exit_price) * position['size']
                
                balance += pnl
                trades.append({
                    'entry': position['entry'],
                    'exit': exit_price,
                    'pnl': pnl,
                    'reason': exit_reason,
                })
                position = None
        
        # Check entry
        if position is None:
            setup = strategy.generate_signal(current_df, balance)
            
            if setup:
                position = {
                    'side': setup.signal.value,
                    'entry': setup.entry_price,
                    'size': setup.position_size,
                    'sl': setup.stop_loss,
                    'tp': setup.take_profit,
                }
    
    # Calculate metrics
    if not trades:
        return {'trades': 0, 'pnl': 0, 'win_rate': 0, 'pf': 0}
    
    wins = [t['pnl'] for t in trades if t['pnl'] > 0]
    losses = [t['pnl'] for t in trades if t['pnl'] <= 0]
    
    return {
        'trades': len(trades),
        'pnl': sum(t['pnl'] for t in trades),
        'win_rate': len(wins) / len(trades) * 100 if trades else 0,
        'pf': sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else 0,
        'final_balance': balance,
    }


if __name__ == "__main__":
    # Quick test
    df = pd.read_csv('data/historical/BTCUSDT_1h.csv')
    df.columns = [c.lower() for c in df.columns]
    
    strategy = SimpleStrategy()
    result = backtest_simple(df, strategy)
    
    print(f"Trades: {result['trades']}")
    print(f"Win Rate: {result['win_rate']:.1f}%")
    print(f"PF: {result['pf']:.2f}")
    print(f"PnL: ${result['pnl']:.2f}")
    print(f"Final: ${result['final_balance']:.2f}")
