"""
Simple EMA + RSI Trading Bot
A quantitative trading script for cryptocurrency backtesting

Strategy:
- BUY: EMA9 > EMA21 AND RSI < 40
- SELL: EMA9 < EMA21 OR RSI > 60
- Take Profit: 0.5%
- Stop Loss: 0.3%
"""

import ccxt
import pandas as pd
import numpy as np
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator
from datetime import datetime


# ==================== CONFIGURATION ====================
SYMBOL = 'BTC/USDT'
TIMEFRAME = '5m'
LIMIT = 1000  # Number of candles to fetch
INITIAL_CAPITAL = 10000  # USDT

# Strategy parameters
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 7
RSI_BUY_THRESHOLD = 40
RSI_SELL_THRESHOLD = 60

# Risk management
TAKE_PROFIT_PCT = 0.005  # 0.5%
STOP_LOSS_PCT = 0.003    # 0.3%


# ==================== DATA FETCHING ====================
def fetch_ohlcv(symbol=SYMBOL, timeframe=TIMEFRAME, limit=LIMIT):
    """
    Fetch historical OHLCV data from Binance.
    
    Args:
        symbol: Trading pair (e.g., 'BTC/USDT')
        timeframe: Candlestick interval (e.g., '5m', '1h')
        limit: Number of candles to fetch
        
    Returns:
        pandas.DataFrame with OHLCV data
    """
    print(f"Fetching {limit} {timeframe} candles for {symbol}...")
    
    # Initialize Binance exchange (no auth needed for public data)
    exchange = ccxt.binance({
        'enableRateLimit': True,
    })
    
    # Fetch data
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    
    # Convert to DataFrame
    df = pd.DataFrame(
        ohlcv, 
        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
    )
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    
    print(f"✓ Fetched {len(df)} candles")
    print(f"  Period: {df.index[0]} to {df.index[-1]}")
    
    return df


# ==================== INDICATOR CALCULATION ====================
def calculate_indicators(df):
    """
    Calculate EMA and RSI indicators.
    
    Args:
        df: DataFrame with OHLCV data
        
    Returns:
        DataFrame with added indicator columns
    """
    print(f"\nCalculating indicators...")
    
    # Create a copy to avoid warnings
    df = df.copy()
    
    # Calculate EMAs
    ema_fast = EMAIndicator(close=df['close'], window=EMA_FAST)
    ema_slow = EMAIndicator(close=df['close'], window=EMA_SLOW)
    
    df['ema_fast'] = ema_fast.ema_indicator()
    df['ema_slow'] = ema_slow.ema_indicator()
    
    # Calculate RSI
    rsi = RSIIndicator(close=df['close'], window=RSI_PERIOD)
    df['rsi'] = rsi.rsi()
    
    # Remove NaN rows (from indicator calculation)
    df.dropna(inplace=True)
    
    print(f"✓ Indicators calculated ({len(df)} valid candles)")
    
    return df


# ==================== STRATEGY LOGIC ====================
def generate_signals(df):
    """
    Generate BUY/SELL signals based on strategy rules.
    
    Args:
        df: DataFrame with OHLCV and indicators
        
    Returns:
        DataFrame with 'signal' column (1=BUY, -1=SELL, 0=HOLD)
    """
    print(f"\nGenerating trading signals...")
    
    df = df.copy()
    df['signal'] = 0
    
    # BUY signal: EMA9 > EMA21 AND RSI < 40
    buy_condition = (df['ema_fast'] > df['ema_slow']) & (df['rsi'] < RSI_BUY_THRESHOLD)
    
    # SELL signal: EMA9 < EMA21 OR RSI > 60
    sell_condition = (df['ema_fast'] < df['ema_slow']) | (df['rsi'] > RSI_SELL_THRESHOLD)
    
    df.loc[buy_condition, 'signal'] = 1   # BUY
    df.loc[sell_condition, 'signal'] = -1  # SELL
    
    buy_signals = (df['signal'] == 1).sum()
    sell_signals = (df['signal'] == -1).sum()
    
    print(f"✓ Signals generated:")
    print(f"  BUY signals: {buy_signals}")
    print(f"  SELL signals: {sell_signals}")
    
    return df


# ==================== BACKTEST ENGINE ====================
def backtest(df, initial_capital=INITIAL_CAPITAL):
    """
    Backtest the strategy on historical data.
    
    Args:
        df: DataFrame with signals
        initial_capital: Starting capital in USDT
        
    Returns:
        dict with trades and performance metrics
    """
    print(f"\n{'='*60}")
    print(f"BACKTESTING")
    print(f"{'='*60}")
    print(f"Initial Capital: ${initial_capital:,.2f}")
    
    # Trading state
    capital = initial_capital
    position = None  # {'entry_price': float, 'quantity': float, 'entry_time': datetime}
    trades = []
    
    # Iterate through each candle
    for i in range(len(df)):
        row = df.iloc[i]
        current_price = row['close']
        signal = row['signal']
        
        # Check if we have an open position
        if position:
            entry_price = position['entry_price']
            quantity = position['quantity']
            
            # Calculate current P&L
            pnl_pct = (current_price - entry_price) / entry_price
            
            # Check Stop Loss
            if pnl_pct <= -STOP_LOSS_PCT:
                # Stop Loss hit
                exit_price = entry_price * (1 - STOP_LOSS_PCT)
                pnl = (exit_price - entry_price) * quantity
                capital += (exit_price * quantity)
                
                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': row.name,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'quantity': quantity,
                    'pnl': pnl,
                    'pnl_pct': -STOP_LOSS_PCT * 100,
                    'exit_reason': 'Stop Loss'
                })
                
                position = None
                continue
            
            # Check Take Profit
            if pnl_pct >= TAKE_PROFIT_PCT:
                # Take Profit hit
                exit_price = entry_price * (1 + TAKE_PROFIT_PCT)
                pnl = (exit_price - entry_price) * quantity
                capital += (exit_price * quantity)
                
                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': row.name,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'quantity': quantity,
                    'pnl': pnl,
                    'pnl_pct': TAKE_PROFIT_PCT * 100,
                    'exit_reason': 'Take Profit'
                })
                
                position = None
                continue
            
            # Check SELL signal
            if signal == -1:
                # Exit at current price
                pnl = (current_price - entry_price) * quantity
                capital += (current_price * quantity)
                
                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': row.name,
                    'entry_price': entry_price,
                    'exit_price': current_price,
                    'quantity': quantity,
                    'pnl': pnl,
                    'pnl_pct': pnl_pct * 100,
                    'exit_reason': 'Signal'
                })
                
                position = None
        
        # Check BUY signal (only if no position)
        elif signal == 1 and capital > 0:
            # Open new position with all available capital
            quantity = capital / current_price
            
            position = {
                'entry_price': current_price,
                'quantity': quantity,
                'entry_time': row.name
            }
            
            capital = 0  # All capital in position
    
    # Close any remaining position at last price
    if position:
        exit_price = df.iloc[-1]['close']
        pnl = (exit_price - position['entry_price']) * position['quantity']
        capital += (exit_price * position['quantity'])
        
        trades.append({
            'entry_time': position['entry_time'],
            'exit_time': df.index[-1],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'quantity': position['quantity'],
            'pnl': pnl,
            'pnl_pct': ((exit_price - position['entry_price']) / position['entry_price']) * 100,
            'exit_reason': 'End of Data'
        })
    
    return {
        'trades': trades,
        'final_capital': capital,
        'initial_capital': initial_capital
    }


# ==================== PERFORMANCE METRICS ====================
def calculate_metrics(backtest_results):
    """
    Calculate performance metrics from backtest results.
    
    Args:
        backtest_results: dict from backtest()
        
    Returns:
        dict with performance metrics
    """
    trades = backtest_results['trades']
    final_capital = backtest_results['final_capital']
    initial_capital = backtest_results['initial_capital']
    
    if not trades:
        return {
            'total_trades': 0,
            'total_return': 0,
            'total_return_pct': 0,
            'win_rate': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'profit_factor': 0,
            'max_drawdown': 0,
        }
    
    # Basic metrics
    total_return = final_capital - initial_capital
    total_return_pct = (total_return / initial_capital) * 100
    
    # Win/Loss analysis
    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]
    
    win_rate = (len(wins) / len(trades)) * 100 if trades else 0
    avg_win = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loss = np.mean([t['pnl'] for t in losses]) if losses else 0
    
    # Profit factor
    gross_profit = sum([t['pnl'] for t in wins]) if wins else 0
    gross_loss = abs(sum([t['pnl'] for t in losses])) if losses else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
    
    # Max drawdown
    equity_curve = [initial_capital]
    for trade in trades:
        equity_curve.append(equity_curve[-1] + trade['pnl'])
    
    peak = equity_curve[0]
    max_dd = 0
    for equity in equity_curve:
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak
        if dd > max_dd:
            max_dd = dd
    
    return {
        'total_trades': len(trades),
        'winning_trades': len(wins),
        'losing_trades': len(losses),
        'total_return': total_return,
        'total_return_pct': total_return_pct,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'max_drawdown_pct': max_dd * 100,
        'final_capital': final_capital,
    }


def print_performance(metrics):
    """Print performance metrics in a formatted table."""
    print(f"\n{'='*60}")
    print(f"PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    
    print(f"\n📊 Returns:")
    print(f"   Final Capital:     ${metrics['final_capital']:,.2f}")
    print(f"   Total Return:      ${metrics['total_return']:,.2f}")
    print(f"   Return %:          {metrics['total_return_pct']:.2f}%")
    
    print(f"\n📈 Trade Statistics:")
    print(f"   Total Trades:      {metrics['total_trades']}")
    print(f"   Winning Trades:    {metrics['winning_trades']}")
    print(f"   Losing Trades:     {metrics['losing_trades']}")
    print(f"   Win Rate:          {metrics['win_rate']:.2f}%")
    
    print(f"\n💰 Profit/Loss:")
    print(f"   Average Win:       ${metrics['avg_win']:.2f}")
    print(f"   Average Loss:      ${metrics['avg_loss']:.2f}")
    print(f"   Profit Factor:     {metrics['profit_factor']:.2f}")
    
    print(f"\n⚠️  Risk:")
    print(f"   Max Drawdown:      {metrics['max_drawdown_pct']:.2f}%")
    
    print(f"\n{'='*60}")


# ==================== MAIN EXECUTION ====================
def main():
    """Main execution function."""
    print(f"\n{'='*60}")
    print(f"EMA + RSI TRADING BOT")
    print(f"{'='*60}")
    print(f"\nStrategy Configuration:")
    print(f"  Symbol:       {SYMBOL}")
    print(f"  Timeframe:    {TIMEFRAME}")
    print(f"  EMA Fast:     {EMA_FAST}")
    print(f"  EMA Slow:     {EMA_SLOW}")
    print(f"  RSI Period:   {RSI_PERIOD}")
    print(f"  Take Profit:  {TAKE_PROFIT_PCT*100}%")
    print(f"  Stop Loss:    {STOP_LOSS_PCT*100}%")
    print(f"{'='*60}")
    
    try:
        # Step 1: Fetch data
        df = fetch_ohlcv(SYMBOL, TIMEFRAME, LIMIT)
        
        # Step 2: Calculate indicators
        df = calculate_indicators(df)
        
        # Step 3: Generate signals
        df = generate_signals(df)
        
        # Step 4: Backtest
        results = backtest(df, INITIAL_CAPITAL)
        
        # Step 5: Calculate metrics
        metrics = calculate_metrics(results)
        
        # Step 6: Print results
        print_performance(metrics)
        
        # Optional: Print last few trades
        if results['trades']:
            print(f"\nLast 5 Trades:")
            trades_df = pd.DataFrame(results['trades'][-5:])
            print(trades_df[['entry_time', 'exit_price', 'pnl', 'pnl_pct', 'exit_reason']].to_string(index=False))
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
