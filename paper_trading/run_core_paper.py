"""
Core System Paper Trading

Test the production core system with live data.
No real trades, just validation.
"""

import ccxt
import time
import pandas as pd
from datetime import datetime, timedelta
from core_system import SqueezeBreakoutCore, TradeSignal, MarketState


def fetch_ohlcv(exchange, symbol: str, timeframe: str = '5m', limit: int = 200) -> pd.DataFrame:
    """Fetch OHLCV data from Binance."""
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return pd.DataFrame()


def run_paper_trading(
    symbol: str = "BTC/USDT",
    timeframe: str = "5m",
    capital: float = 10000.0,
    duration_minutes: int = 60,
):
    """
    Run paper trading with core system.
    """
    print("=" * 60)
    print("CORE SYSTEM PAPER TRADING")
    print("=" * 60)
    print(f"Symbol: {symbol}")
    print(f"Timeframe: {timeframe}")
    print(f"Capital: ${capital:,.2f}")
    print(f"Duration: {duration_minutes} minutes")
    print("=" * 60)
    print()
    
    # Initialize
    exchange = ccxt.binance({'enableRateLimit': True})
    core = SqueezeBreakoutCore(
        # Conservative settings
        risk_per_trade=0.005,    # 0.5%
        max_risk_per_trade=0.01, # 1% max
        daily_loss_limit=0.02,   # 2% daily limit
        max_drawdown=0.10,       # 10% kill-switch
        min_rr=2.0,              # 1:2 R/R
    )
    
    # Paper trading state
    equity = capital
    position = None
    trades = []
    signals_count = 0
    
    start_time = datetime.now()
    end_time = start_time + timedelta(minutes=duration_minutes)
    
    print(f"[{start_time.strftime('%H:%M:%S')}] Starting paper trading...")
    print()
    
    while datetime.now() < end_time:
        try:
            # Fetch data
            df = fetch_ohlcv(exchange, symbol, timeframe)
            
            if df.empty:
                time.sleep(30)
                continue
            
            current_price = df['close'].iloc[-1]
            
            # Check existing position
            if position:
                # Check SL/TP
                if position['side'] == 'long':
                    if current_price <= position['sl']:
                        # Stop loss hit
                        pnl = (position['sl'] - position['entry']) * position['size']
                        equity += pnl
                        core.record_trade_result(pnl)
                        
                        trades.append({
                            'exit_time': datetime.now(),
                            'exit_price': position['sl'],
                            'pnl': pnl,
                            'exit_type': 'STOP_LOSS'
                        })
                        
                        print(f"❌ STOP LOSS: {pnl:+.2f} | Equity: ${equity:,.2f}")
                        position = None
                    
                    elif current_price >= position['tp']:
                        # Take profit hit
                        pnl = (position['tp'] - position['entry']) * position['size']
                        equity += pnl
                        core.record_trade_result(pnl)
                        
                        trades.append({
                            'exit_time': datetime.now(),
                            'exit_price': position['tp'],
                            'pnl': pnl,
                            'exit_type': 'TAKE_PROFIT'
                        })
                        
                        print(f"✅ TAKE PROFIT: {pnl:+.2f} | Equity: ${equity:,.2f}")
                        position = None
            
            # Generate signal (only if no position)
            if position is None:
                setup = core.generate_signal(df, equity)
                
                if setup:
                    signals_count += 1
                    
                    # Open position
                    position = {
                        'side': 'long' if setup.signal == TradeSignal.LONG else 'short',
                        'entry': setup.entry_price,
                        'sl': setup.stop_loss,
                        'tp': setup.take_profit,
                        'size': setup.position_size,
                        'risk': setup.risk_amount,
                        'time': datetime.now(),
                    }
                    
                    print(f"\n{'🟢' if setup.signal == TradeSignal.LONG else '🔴'} NEW TRADE")
                    print(f"  Entry: ${setup.entry_price:,.2f}")
                    print(f"  Stop: ${setup.stop_loss:,.2f}")
                    print(f"  Target: ${setup.take_profit:,.2f}")
                    print(f"  Risk: ${setup.risk_amount:.2f} ({setup.risk_amount/equity*100:.2f}%)")
                    print(f"  Squeeze bars: {setup.squeeze_bars}")
                    print(f"  Regime: {setup.regime.value}")
                    print()
            
            # Analyze current state
            indicators = core.analyze(df)
            regime = core.get_regime(indicators)
            is_squeeze = core.detect_squeeze(indicators)
            
            # Status update
            elapsed = (datetime.now() - start_time).seconds // 60
            remaining = duration_minutes - elapsed
            
            squeeze_status = f"SQUEEZE ({core.squeeze_bars_count})" if is_squeeze else "NO SQUEEZE"
            pos_status = f"IN {position['side'].upper()}" if position else "FLAT"
            
            print(
                f"[{remaining}m left] ${current_price:,.2f} | "
                f"{regime.value.upper():8} | {squeeze_status:15} | "
                f"{pos_status:10} | Signals: {signals_count} | PnL: ${equity - capital:+.2f}"
            )
            
            # Wait
            time.sleep(30)
            
        except KeyboardInterrupt:
            print("\n\nStopped by user")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(10)
    
    # Close any open position at market
    if position:
        df = fetch_ohlcv(exchange, symbol, timeframe)
        if not df.empty:
            exit_price = df['close'].iloc[-1]
            if position['side'] == 'long':
                pnl = (exit_price - position['entry']) * position['size']
            else:
                pnl = (position['entry'] - exit_price) * position['size']
            
            equity += pnl
            trades.append({
                'exit_time': datetime.now(),
                'exit_price': exit_price,
                'pnl': pnl,
                'exit_type': 'END_OF_SESSION'
            })
            print(f"\n📤 Closed at session end: {pnl:+.2f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SESSION SUMMARY")
    print("=" * 60)
    print(f"Duration: {duration_minutes} minutes")
    print(f"Starting Capital: ${capital:,.2f}")
    print(f"Final Equity: ${equity:,.2f}")
    print(f"Total P&L: ${equity - capital:+.2f} ({(equity/capital - 1)*100:+.2f}%)")
    print(f"Signals Generated: {signals_count}")
    print(f"Trades Executed: {len(trades)}")
    
    if trades:
        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]
        win_rate = len(wins) / len(trades) * 100 if trades else 0
        
        print(f"Win Rate: {win_rate:.1f}%")
        print(f"Wins: {len(wins)} | Losses: {len(losses)}")
    
    print("=" * 60)
    
    return {
        'equity': equity,
        'pnl': equity - capital,
        'pnl_pct': (equity / capital - 1) * 100,
        'signals': signals_count,
        'trades': trades,
    }


if __name__ == "__main__":
    # Run 30 minute test
    result = run_paper_trading(
        symbol="BTC/USDT",
        timeframe="5m",
        capital=10000.0,
        duration_minutes=30,
    )
