"""
Multi-Strategy Paper Trading Test

Runs each strategy for 10 minutes and compares performance.
"""

import sys
sys.path.insert(0, '.')

import time
from datetime import datetime
import ccxt

from strategies import get_strategy, StrategyConfig
from risk import RiskManager, RiskConfig
from portfolio import Portfolio
from core.events import RiskApprovedEvent, OrderFilledEvent
from core.models import Bar
from core.enums import Side
from utils.notifications import get_notifier


def run_strategy_test(strategy_name: str, duration_minutes: int = 10):
    """Run a single strategy for specified duration."""
    
    print(f"\n{'='*60}")
    print(f"TESTING: {strategy_name.upper()}")
    print(f"Duration: {duration_minutes} minutes")
    print(f"{'='*60}\n")
    
    symbol = "BTCUSDT"
    timeframe = "1m"
    initial_capital = 10000.0
    
    # Exchange
    exchange = ccxt.binance({'enableRateLimit': True})
    
    # Strategy
    config = StrategyConfig(
        name=strategy_name,
        params={},
        symbols=[symbol],
        timeframe=timeframe,
    )
    strategy = get_strategy(strategy_name, config)
    strategy.initialize()
    
    # Portfolio
    portfolio = Portfolio(initial_capital=initial_capital)
    
    # Risk - daha gevşek cooldown
    risk_config = RiskConfig(
        max_position_size=0.95,
        max_positions=1,
    )
    risk_config.cooldown.time_cooldown_seconds = 30  # 30 sec cooldown
    risk_manager = RiskManager(risk_config, portfolio)
    
    # State
    position_stops = {}
    signals_generated = 0
    trades_executed = 0
    
    start_time = time.time()
    end_time = start_time + (duration_minutes * 60)
    last_bar_time = None
    
    try:
        while time.time() < end_time:
            # Fetch bar
            try:
                ohlcv = exchange.fetch_ohlcv(
                    symbol.replace('USDT', '/USDT'),
                    timeframe,
                    limit=2
                )
                
                if len(ohlcv) >= 2:
                    candle = ohlcv[-2]
                    bar = Bar(
                        symbol=symbol,
                        timestamp=datetime.fromtimestamp(candle[0] / 1000),
                        open=candle[1],
                        high=candle[2],
                        low=candle[3],
                        close=candle[4],
                        volume=candle[5],
                    )
                    
                    if last_bar_time is None or bar.timestamp > last_bar_time:
                        last_bar_time = bar.timestamp
                        
                        # Update prices
                        portfolio.update_prices({symbol: bar.close})
                        
                        # Check SL/TP
                        for sym in list(portfolio.positions.keys()):
                            if sym not in position_stops:
                                continue
                            pos = portfolio.positions[sym]
                            sl, tp = position_stops[sym]
                            
                            exit_price = None
                            if pos.side == Side.BUY:
                                if bar.close <= sl:
                                    exit_price = sl
                                elif bar.close >= tp:
                                    exit_price = tp
                            
                            if exit_price:
                                fill = OrderFilledEvent(
                                    order_id=f"close_{time.time()}",
                                    symbol=sym,
                                    side=Side.SELL,
                                    filled_quantity=pos.quantity,
                                    fill_price=exit_price,
                                )
                                trade = portfolio.on_fill(fill)
                                del position_stops[sym]
                                trades_executed += 1
                                pnl = trade.pnl if trade else 0
                                emoji = "🟢" if pnl > 0 else "🔴"
                                print(f"  {emoji} Trade closed: ${pnl:+.2f}")
                        
                        # Generate signal
                        if symbol not in portfolio.positions:
                            signal = strategy.on_bar(bar)
                            
                            if signal:
                                signals_generated += 1
                                result = risk_manager.validate_signal(signal, bar.close)
                                
                                if isinstance(result, RiskApprovedEvent):
                                    fill = OrderFilledEvent(
                                        order_id=f"open_{time.time()}",
                                        symbol=signal.symbol,
                                        side=signal.side,
                                        filled_quantity=result.approved_quantity,
                                        fill_price=bar.close,
                                    )
                                    portfolio.on_fill(fill)
                                    position_stops[signal.symbol] = (result.stop_loss, result.take_profit)
                                    trades_executed += 1
                                    print(f"  📈 Trade opened @ ${bar.close:,.2f}")
                        else:
                            strategy.on_bar(bar)
                        
                        # Status
                        elapsed = (time.time() - start_time) / 60
                        remaining = duration_minutes - elapsed
                        print(f"[{remaining:.1f}m left] ${bar.close:,.2f} | "
                              f"Equity: ${portfolio.equity:,.2f} | "
                              f"Signals: {signals_generated} | Trades: {trades_executed}")
                        
            except Exception as e:
                print(f"  Error: {e}")
            
            time.sleep(30)  # Check every 30 seconds
    
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    # Close remaining positions
    for sym in list(portfolio.positions.keys()):
        try:
            ticker = exchange.fetch_ticker(sym.replace('USDT', '/USDT'))
            price = ticker['last']
            pos = portfolio.positions[sym]
            fill = OrderFilledEvent(
                order_id="close_final",
                symbol=sym,
                side=Side.SELL,
                filled_quantity=pos.quantity,
                fill_price=price,
            )
            portfolio.on_fill(fill)
        except:
            pass
    
    # Results
    pnl = portfolio.total_pnl
    trades = portfolio.closed_trades
    wins = [t for t in trades if t.pnl > 0]
    
    result = {
        'strategy': strategy_name,
        'signals': signals_generated,
        'trades': trades_executed,
        'pnl': pnl,
        'return_pct': portfolio.return_pct,
        'win_rate': len(wins)/len(trades)*100 if trades else 0,
    }
    
    print(f"\n--- {strategy_name} Results ---")
    print(f"Signals: {signals_generated}")
    print(f"Trades: {trades_executed}")
    print(f"P&L: ${pnl:+.2f}")
    print(f"Return: {portfolio.return_pct:+.2f}%")
    
    return result


def main():
    """Run all strategies."""
    strategies = ['bollinger_rsi', 'vwap', 'ema_cross_rsi']
    results = []
    
    print("=" * 60)
    print("MULTI-STRATEGY PAPER TRADING TEST")
    print(f"Testing {len(strategies)} strategies, 10 minutes each")
    print("=" * 60)
    
    notifier = get_notifier()
    notifier.notify("Paper Trading Started", f"Testing {len(strategies)} strategies")
    
    for strategy in strategies:
        result = run_strategy_test(strategy, duration_minutes=10)
        results.append(result)
        time.sleep(5)  # Brief pause between strategies
    
    # Final comparison
    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)
    print(f"\n{'Strategy':<20} {'Signals':>8} {'Trades':>8} {'P&L':>12} {'Return':>10}")
    print("-" * 60)
    
    for r in sorted(results, key=lambda x: x['pnl'], reverse=True):
        print(f"{r['strategy']:<20} {r['signals']:>8} {r['trades']:>8} "
              f"${r['pnl']:>+10.2f} {r['return_pct']:>+9.2f}%")
    
    best = max(results, key=lambda x: x['pnl'])
    print(f"\n🏆 BEST: {best['strategy'].upper()} with ${best['pnl']:+.2f}")
    
    notifier.notify("Paper Trading Complete", f"Best: {best['strategy']} (${best['pnl']:+.2f})")


if __name__ == "__main__":
    main()
