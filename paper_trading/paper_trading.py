"""
Paper Trading Bot

Live paper trading with real-time Binance data.
No real money - simulated trades only.
"""

import sys
sys.path.insert(0, '.')

import time
import asyncio
from datetime import datetime
from typing import Optional, List
import ccxt

from strategies import get_strategy, StrategyConfig, STRATEGY_REGISTRY
from risk import RiskManager, RiskConfig
from portfolio import Portfolio
from core.events import RiskApprovedEvent, OrderFilledEvent
from core.models import Bar
from core.enums import Side
from utils.notifications import get_notifier


class PaperTradingBot:
    """
    Paper Trading Bot - Live trading simulation.
    
    Uses real Binance prices but executes simulated trades.
    """
    
    def __init__(
        self,
        symbol: str = "BTCUSDT",
        strategy_name: str = "bollinger_rsi",
        timeframe: str = "1m",
        initial_capital: float = 10000.0,
    ):
        self.symbol = symbol
        self.strategy_name = strategy_name
        self.timeframe = timeframe
        self.initial_capital = initial_capital
        
        # Exchange
        self.exchange = ccxt.binance({'enableRateLimit': True})
        
        # Strategy
        config = StrategyConfig(
            name=strategy_name,
            params={},
            symbols=[symbol],
            timeframe=timeframe,
        )
        self.strategy = get_strategy(strategy_name, config)
        self.strategy.initialize()
        
        # Portfolio
        self.portfolio = Portfolio(initial_capital=initial_capital)
        
        # Risk
        risk_config = RiskConfig(
            max_position_size=0.95,
            max_positions=1,
        )
        risk_config.cooldown.time_cooldown_seconds = 60  # 1 min cooldown
        self.risk_manager = RiskManager(risk_config, self.portfolio)
        
        # State
        self.position_stops = {}
        self.running = False
        self.notifier = get_notifier()
        
        # Stats
        self.ticks_processed = 0
        self.signals_generated = 0
        self.trades_executed = 0
        self.start_time = None
        
        print(f"\n{'='*60}")
        print(f"PAPER TRADING BOT")
        print(f"{'='*60}")
        print(f"Symbol:    {symbol}")
        print(f"Strategy:  {strategy_name}")
        print(f"Timeframe: {timeframe}")
        print(f"Capital:   ${initial_capital:,.2f}")
        print(f"{'='*60}\n")
    
    def fetch_current_bar(self) -> Optional[Bar]:
        """Fetch the latest OHLCV bar."""
        try:
            ohlcv = self.exchange.fetch_ohlcv(
                self.symbol.replace('USDT', '/USDT'),
                self.timeframe,
                limit=2
            )
            
            if len(ohlcv) < 2:
                return None
            
            # Use the completed bar (index -2)
            candle = ohlcv[-2]
            
            return Bar(
                symbol=self.symbol,
                timestamp=datetime.fromtimestamp(candle[0] / 1000),
                open=candle[1],
                high=candle[2],
                low=candle[3],
                close=candle[4],
                volume=candle[5],
            )
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def fetch_current_price(self) -> Optional[float]:
        """Fetch current ticker price."""
        try:
            ticker = self.exchange.fetch_ticker(self.symbol.replace('USDT', '/USDT'))
            return ticker['last']
        except:
            return None
    
    def check_stop_loss_take_profit(self, current_price: float) -> None:
        """Check if any position hits SL/TP."""
        for symbol in list(self.portfolio.positions.keys()):
            if symbol not in self.position_stops:
                continue
            
            position = self.portfolio.positions[symbol]
            stop_loss, take_profit = self.position_stops[symbol]
            
            exit_price = None
            exit_reason = None
            
            if position.side == Side.BUY:
                if current_price <= stop_loss:
                    exit_price = stop_loss
                    exit_reason = "STOP LOSS"
                elif current_price >= take_profit:
                    exit_price = take_profit
                    exit_reason = "TAKE PROFIT"
            
            if exit_price:
                fill = OrderFilledEvent(
                    order_id=f"close_{datetime.now().timestamp()}",
                    symbol=symbol,
                    side=Side.SELL,
                    filled_quantity=position.quantity,
                    fill_price=exit_price,
                )
                trade = self.portfolio.on_fill(fill)
                del self.position_stops[symbol]
                self.trades_executed += 1
                
                pnl = trade.pnl if trade else 0
                emoji = "🟢" if pnl > 0 else "🔴"
                
                print(f"\n{emoji} {exit_reason} HIT!")
                print(f"   Exit: ${exit_price:,.2f}")
                print(f"   P&L:  ${pnl:,.2f}")
                print(f"   Equity: ${self.portfolio.equity:,.2f}")
                
                self.notifier.trade_closed(symbol, pnl, trade.pnl_pct if trade else 0)
    
    def process_bar(self, bar: Bar) -> None:
        """Process a new bar."""
        self.ticks_processed += 1
        
        # Update portfolio prices
        self.portfolio.update_prices({bar.symbol: bar.close})
        
        # Check SL/TP
        self.check_stop_loss_take_profit(bar.close)
        
        # Generate signal if no position
        if self.symbol not in self.portfolio.positions:
            signal = self.strategy.on_bar(bar)
            
            if signal:
                self.signals_generated += 1
                
                result = self.risk_manager.validate_signal(signal, bar.close)
                
                if isinstance(result, RiskApprovedEvent):
                    # Execute trade
                    fill = OrderFilledEvent(
                        order_id=f"open_{datetime.now().timestamp()}",
                        symbol=signal.symbol,
                        side=signal.side,
                        filled_quantity=result.approved_quantity,
                        fill_price=bar.close,
                    )
                    self.portfolio.on_fill(fill)
                    self.position_stops[signal.symbol] = (result.stop_loss, result.take_profit)
                    self.trades_executed += 1
                    
                    print(f"\n📈 NEW TRADE OPENED!")
                    print(f"   Side:  {signal.side.value}")
                    print(f"   Entry: ${bar.close:,.2f}")
                    print(f"   Qty:   {result.approved_quantity:.6f}")
                    print(f"   SL:    ${result.stop_loss:,.2f}")
                    print(f"   TP:    ${result.take_profit:,.2f}")
                    
                    self.notifier.trade_opened(
                        signal.symbol, signal.side.value,
                        result.approved_quantity, bar.close
                    )
        else:
            # Keep strategy state updated
            self.strategy.on_bar(bar)
    
    def run(self, duration_minutes: int = 60):
        """
        Run paper trading for specified duration.
        
        Args:
            duration_minutes: How long to run (in minutes)
        """
        self.running = True
        self.start_time = datetime.now()
        end_time = self.start_time.timestamp() + (duration_minutes * 60)
        
        # Timeframe to seconds
        tf_seconds = {
            '1m': 60,
            '3m': 180,
            '5m': 300,
            '15m': 900,
        }.get(self.timeframe, 60)
        
        print(f"Starting paper trading for {duration_minutes} minutes...")
        print(f"Checking every {tf_seconds} seconds")
        print(f"Press Ctrl+C to stop\n")
        
        last_bar_time = None
        
        try:
            while self.running and time.time() < end_time:
                # Fetch current bar
                bar = self.fetch_current_bar()
                
                if bar and (last_bar_time is None or bar.timestamp > last_bar_time):
                    last_bar_time = bar.timestamp
                    
                    # Status update
                    current_price = bar.close
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                          f"Price: ${current_price:,.2f} | "
                          f"Equity: ${self.portfolio.equity:,.2f} | "
                          f"P&L: ${self.portfolio.total_pnl:,.2f}", end='')
                    
                    if self.portfolio.positions:
                        print(" | In Position", end='')
                    print()
                    
                    # Process
                    self.process_bar(bar)
                
                # Wait for next bar
                time.sleep(min(tf_seconds, 30))
        
        except KeyboardInterrupt:
            print("\n\nStopping...")
        
        finally:
            self.stop()
    
    def stop(self):
        """Stop paper trading and show summary."""
        self.running = False
        
        # Close any remaining positions
        for symbol in list(self.portfolio.positions.keys()):
            current_price = self.fetch_current_price()
            if current_price:
                position = self.portfolio.positions[symbol]
                fill = OrderFilledEvent(
                    order_id=f"close_final",
                    symbol=symbol,
                    side=Side.SELL,
                    filled_quantity=position.quantity,
                    fill_price=current_price,
                )
                self.portfolio.on_fill(fill)
        
        # Summary
        print(f"\n{'='*60}")
        print(f"PAPER TRADING SUMMARY")
        print(f"{'='*60}")
        
        duration = (datetime.now() - self.start_time).total_seconds() / 60 if self.start_time else 0
        
        print(f"\n⏱️  Duration: {duration:.1f} minutes")
        print(f"📊 Bars Processed: {self.ticks_processed}")
        print(f"📡 Signals Generated: {self.signals_generated}")
        print(f"💼 Trades Executed: {self.trades_executed}")
        
        trades = self.portfolio.closed_trades
        if trades:
            wins = [t for t in trades if t.pnl > 0]
            print(f"\n💰 Results:")
            print(f"   Initial Capital: ${self.initial_capital:,.2f}")
            print(f"   Final Equity:    ${self.portfolio.equity:,.2f}")
            print(f"   Total P&L:       ${self.portfolio.total_pnl:,.2f}")
            print(f"   Return:          {self.portfolio.return_pct:.2f}%")
            print(f"   Win Rate:        {len(wins)/len(trades)*100:.1f}%")
        
        print(f"\n{'='*60}")


def main():
    """Run paper trading with best strategy."""
    print("\nAvailable strategies:")
    for name in STRATEGY_REGISTRY:
        print(f"  - {name}")
    
    # Use best strategy from optimization
    bot = PaperTradingBot(
        symbol="BTCUSDT",
        strategy_name="bollinger_rsi",  # Best from GA
        timeframe="1m",
        initial_capital=10000.0,
    )
    
    # Run for 30 minutes
    bot.run(duration_minutes=30)


if __name__ == "__main__":
    main()
