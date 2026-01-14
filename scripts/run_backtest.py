"""
Simple Backtest Script

Tests the optimized EMA+RSI strategy.
"""

import sys
sys.path.insert(0, '.')

from data_feed import HistoricalFeed
from strategies import get_strategy, StrategyConfig
from risk import RiskManager, RiskConfig
from portfolio import Portfolio
from core.events import RiskApprovedEvent, OrderFilledEvent
from core.enums import Side
from utils.notifications import get_notifier


def run_backtest(
    symbol: str = "BTCUSDT",
    timeframe: str = "5m",
    strategy_name: str = "optimized",
    initial_capital: float = 10000.0,
):
    """Run backtest with specified strategy."""
    
    print("=" * 60)
    print(f" BACKTEST: {strategy_name} on {symbol} ({timeframe})")
    print("=" * 60)
    
    # Load data
    feed = HistoricalFeed("data/historical")
    bars = feed.load(symbol, timeframe=timeframe)
    
    if not bars:
        print("No data available!")
        return
    
    print(f"Loaded {len(bars)} bars")
    print(f"Period: {bars[0].timestamp} to {bars[-1].timestamp}")
    
    # Initialize components
    strategy_config = StrategyConfig(
        name=strategy_name,
        params={},  # Use strategy defaults
        symbols=[symbol],
        timeframe=timeframe,
    )
    strategy = get_strategy(strategy_name, strategy_config)
    strategy.initialize()
    
    portfolio = Portfolio(initial_capital=initial_capital)
    risk_config = RiskConfig(
        max_position_size=0.95,  # Use most of capital
        max_positions=1,
        default_stop_loss_pct=0.0108,   # 1.08%
        default_take_profit_pct=0.0148, # 1.48%
    )
    # Disable cooldowns for backtest
    risk_config.cooldown.time_cooldown_seconds = 0
    risk_config.cooldown.symbol_cooldown_seconds = 0
    risk_manager = RiskManager(risk_config, portfolio)
    
    # Track positions with stop/take levels
    position_stops = {}  # symbol -> (stop_loss, take_profit)
    
    # Stats
    signals_generated = 0
    signals_approved = 0
    
    # Run backtest
    print("\nRunning backtest...")
    
    for i, bar in enumerate(bars):
        # Update portfolio prices first
        portfolio.update_prices({bar.symbol: bar.close})
        
        # Check existing positions for stop/take profit
        for pos_symbol in list(portfolio.positions.keys()):
            if pos_symbol not in portfolio.positions:
                continue
                
            position = portfolio.positions[pos_symbol]
            stops = position_stops.get(pos_symbol)
            
            if stops is None:
                continue
                
            stop_loss, take_profit = stops
            
            # Check stop/TP for LONG positions
            exit_price = None
            if position.side == Side.BUY:
                if bar.low <= stop_loss:
                    exit_price = stop_loss
                elif bar.high >= take_profit:
                    exit_price = take_profit
            
            if exit_price:
                # Close position via fill event
                fill = OrderFilledEvent(
                    order_id=f"close_{pos_symbol}_{i}",
                    symbol=pos_symbol,
                    side=Side.SELL,
                    filled_quantity=position.quantity,
                    fill_price=exit_price,
                )
                portfolio.on_fill(fill)
                del position_stops[pos_symbol]
        
        # Generate signal (only if no position)
        if symbol not in portfolio.positions:
            signal = strategy.on_bar(bar)
            
            if signal:
                signals_generated += 1
                
                # Validate with risk manager
                result = risk_manager.validate_signal(signal, bar.close)
                
                if isinstance(result, RiskApprovedEvent):
                    signals_approved += 1
                    
                    # Execute trade
                    fill = OrderFilledEvent(
                        order_id=f"open_{signal.symbol}_{i}",
                        symbol=signal.symbol,
                        side=signal.side,
                        filled_quantity=result.approved_quantity,
                        fill_price=bar.close,
                    )
                    portfolio.on_fill(fill)
                    position_stops[signal.symbol] = (result.stop_loss, result.take_profit)
        else:
            # Still process bar for strategy state
            strategy.on_bar(bar)
    
    # Close remaining positions at last price
    final_price = bars[-1].close
    for pos_symbol in list(portfolio.positions.keys()):
        position = portfolio.positions[pos_symbol]
        fill = OrderFilledEvent(
            order_id=f"close_final_{pos_symbol}",
            symbol=pos_symbol,
            side=Side.SELL,
            filled_quantity=position.quantity,
            fill_price=final_price,
        )
        portfolio.on_fill(fill)
    
    # Results
    trades = portfolio.closed_trades
    print("\n" + "=" * 60)
    print(" RESULTS")
    print("=" * 60)
    
    if not trades:
        print("\nNo trades executed!")
        return
    
    total_pnl = sum(t.pnl for t in trades)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    
    print(f"\n📊 Performance:")
    print(f"   Initial Capital:  ${initial_capital:,.2f}")
    print(f"   Final Equity:     ${portfolio.equity:,.2f}")
    print(f"   Total P&L:        ${total_pnl:,.2f}")
    print(f"   Return:           {portfolio.return_pct:.2f}%")
    
    print(f"\n📈 Trades:")
    print(f"   Signals Generated: {signals_generated}")
    print(f"   Signals Approved:  {signals_approved}")
    print(f"   Total Trades:      {len(trades)}")
    print(f"   Wins:              {len(wins)}")
    print(f"   Losses:            {len(losses)}")
    win_rate = len(wins)/max(len(trades),1)*100
    print(f"   Win Rate:          {win_rate:.1f}%")
    
    if wins:
        avg_win = sum(t.pnl for t in wins) / len(wins)
        print(f"   Avg Win:           ${avg_win:.2f}")
    if losses:
        avg_loss = sum(t.pnl for t in losses) / len(losses)
        print(f"   Avg Loss:          ${avg_loss:.2f}")
    
    # Profit Factor
    gross_profit = sum(t.pnl for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl for t in losses)) if losses else 0
    pf = gross_profit / gross_loss if gross_loss > 0 else 0
    print(f"   Profit Factor:     {pf:.2f}")
    
    print("\n" + "=" * 60)
    
    # Send notification
    try:
        notifier = get_notifier()
        notifier.notify(
            "Backtest Complete",
            f"{strategy_name}: {len(trades)} trades, ${total_pnl:.2f} P&L"
        )
    except:
        pass
    
    return {
        'total_pnl': total_pnl,
        'trades': len(trades),
        'win_rate': win_rate,
    }


if __name__ == "__main__":
    # Run backtest with optimized strategy
    run_backtest(
        symbol="BTCUSDT",
        timeframe="5m",
        strategy_name="optimized",
    )

