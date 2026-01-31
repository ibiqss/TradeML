# -*- coding: utf-8 -*-
"""
Paper Trading Bot v2.0

Live paper trading with real-time Binance data.
Uses optimized 1h TrendFollowing + Pullback strategies.
No real money - simulated trades only.
"""

import sys
sys.path.insert(0, '.')

import asyncio
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
import ccxt.pro as ccxtpro

from core_strategy.strategies.trend_following import TrendFollowingStrategy, PullbackStrategy
from core_strategy.strategies import TradeSignal


class PaperTradingBot:
    """
    Paper Trading Bot v2.0
    
    Uses real Binance prices with 1h candles.
    Strategies: TrendFollowing + Pullback (optimized)
    """
    
    def __init__(
        self,
        symbol: str = "BTC/USDT",
        initial_capital: float = 10000.0,
    ):
        self.symbol = symbol
        self.timeframe = "1h"
        self.initial_capital = initial_capital
        self.capital = initial_capital
        
        # Exchange (no API keys needed for public data)
        self.exchange = ccxtpro.binance({
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        })
        
        # Strategies
        self.strategies = {
            "TrendFollowing": TrendFollowingStrategy(),
            "Pullback": PullbackStrategy(),
        }
        
        # Data buffer
        self.candles: pd.DataFrame = None
        
        # Position state
        self.position = None  # {side, entry, size, sl, tp, strategy}
        
        # Stats
        self.stats = {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pnl": 0.0,
            "max_drawdown": 0.0,
            "peak_capital": initial_capital,
        }
        
        self.running = False
        print(f"\n{'='*60}")
        print(f"📄 Paper Trading Bot v2.0")
        print(f"   Symbol: {symbol}")
        print(f"   Timeframe: {self.timeframe}")
        print(f"   Capital: ${initial_capital:,.2f}")
        print(f"   Strategies: {list(self.strategies.keys())}")
        print(f"{'='*60}\n")
    
    async def load_historical(self):
        """Load initial historical candles."""
        print("📥 Loading historical candles...")
        
        ohlcv = await self.exchange.fetch_ohlcv(
            self.symbol,
            self.timeframe,
            limit=200
        )
        
        self.candles = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        self.candles['timestamp'] = pd.to_datetime(self.candles['timestamp'], unit='ms')
        self.candles.set_index('timestamp', inplace=True)
        
        print(f"✅ Loaded {len(self.candles)} candles")
        print(f"   Last: {self.candles.index[-1]} | Close: ${self.candles['close'].iloc[-1]:,.2f}")
    
    async def run(self, duration_hours: int = 24):
        """Run paper trading."""
        print(f"\n🚀 Starting paper trading for {duration_hours}h...")
        print("   Waiting for candle closes...\n")
        
        await self.load_historical()
        
        self.running = True
        end_time = datetime.now() + timedelta(hours=duration_hours)
        
        try:
            while self.running and datetime.now() < end_time:
                # Watch for new candles
                ohlcv = await self.exchange.watch_ohlcv(self.symbol, self.timeframe)
                self._update_candles(ohlcv)
                
                # Process on candle close
                await self._on_candle_close()
                
        except KeyboardInterrupt:
            print("\n⏹️ Stopped by user")
        except Exception as e:
            print(f"\n❌ Error: {e}")
        finally:
            await self.stop()
    
    async def _on_candle_close(self):
        """Handle candle close."""
        current_price = self.candles['close'].iloc[-1]
        timestamp = self.candles.index[-1]
        
        print(f"📊 {timestamp} | Close: ${current_price:,.2f} | Capital: ${self.capital:,.2f}")
        
        # Check existing position
        if self.position:
            self._check_position(current_price)
        else:
            # Look for entry
            self._check_entry()
    
    def _check_entry(self):
        """Check for trade entry."""
        for name, strategy in self.strategies.items():
            signal = strategy.generate_signal(
                df=self.candles,
                balance=self.capital,
                symbol="BTCUSDT",
            )
            
            if signal:
                self._execute_entry(signal, name)
                break
    
    def _execute_entry(self, setup, strategy_name: str):
        """Execute simulated entry."""
        risk_pct = 0.005  # 0.5% risk
        risk_amount = self.capital * risk_pct
        stop_distance = abs(setup.entry_price - setup.stop_loss)
        position_size = risk_amount / stop_distance if stop_distance > 0 else 0
        
        side = "LONG" if setup.signal == TradeSignal.LONG else "SHORT"
        
        self.position = {
            "side": side,
            "entry": setup.entry_price,
            "size": position_size,
            "sl": setup.stop_loss,
            "tp": setup.take_profit,
            "strategy": strategy_name,
            "entry_time": datetime.now(),
        }
        
        self.stats["trades"] += 1
        
        print(f"\n🟢 [{strategy_name}] {side} Entry")
        print(f"   Entry: ${setup.entry_price:,.2f}")
        print(f"   Size: {position_size:.4f} BTC")
        print(f"   SL: ${setup.stop_loss:,.2f}")
        print(f"   TP: ${setup.take_profit:,.2f}\n")
    
    def _check_position(self, current_price: float):
        """Check SL/TP for open position."""
        if not self.position:
            return
        
        pos = self.position
        pnl = 0
        exit_reason = None
        
        if pos["side"] == "LONG":
            if current_price <= pos["sl"]:
                pnl = (current_price - pos["entry"]) * pos["size"]
                exit_reason = "STOP_LOSS"
            elif current_price >= pos["tp"]:
                pnl = (current_price - pos["entry"]) * pos["size"]
                exit_reason = "TAKE_PROFIT"
        else:  # SHORT
            if current_price >= pos["sl"]:
                pnl = (pos["entry"] - current_price) * pos["size"]
                exit_reason = "STOP_LOSS"
            elif current_price <= pos["tp"]:
                pnl = (pos["entry"] - current_price) * pos["size"]
                exit_reason = "TAKE_PROFIT"
        
        if exit_reason:
            self._close_position(exit_reason, pnl, current_price)
    
    def _close_position(self, reason: str, pnl: float, exit_price: float):
        """Close position and record stats."""
        self.capital += pnl
        self.stats["total_pnl"] += pnl
        
        if pnl > 0:
            self.stats["wins"] += 1
            emoji = "🟢"
        else:
            self.stats["losses"] += 1
            emoji = "🔴"
        
        # Track drawdown
        if self.capital > self.stats["peak_capital"]:
            self.stats["peak_capital"] = self.capital
        
        dd = (self.stats["peak_capital"] - self.capital) / self.stats["peak_capital"]
        if dd > self.stats["max_drawdown"]:
            self.stats["max_drawdown"] = dd
        
        print(f"\n{emoji} [{self.position['strategy']}] {reason}")
        print(f"   Exit: ${exit_price:,.2f}")
        print(f"   PnL: ${pnl:,.2f}")
        print(f"   Capital: ${self.capital:,.2f}\n")
        
        self.position = None
    
    def _update_candles(self, ohlcv: list):
        """Update candles buffer."""
        if not ohlcv:
            return
        
        new_df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        new_df['timestamp'] = pd.to_datetime(new_df['timestamp'], unit='ms')
        new_df.set_index('timestamp', inplace=True)
        
        self.candles = pd.concat([self.candles, new_df])
        self.candles = self.candles[~self.candles.index.duplicated(keep='last')]
        self.candles = self.candles.tail(500)
    
    async def stop(self):
        """Stop and show summary."""
        self.running = False
        
        if self.exchange:
            await self.exchange.close()
        
        self._print_summary()
    
    def _print_summary(self):
        """Print trading summary."""
        win_rate = (self.stats["wins"] / self.stats["trades"] * 100) if self.stats["trades"] > 0 else 0
        pnl_pct = ((self.capital - self.initial_capital) / self.initial_capital) * 100
        
        print(f"\n{'='*60}")
        print("📊 PAPER TRADING SUMMARY")
        print(f"{'='*60}")
        print(f"Initial Capital:  ${self.initial_capital:,.2f}")
        print(f"Final Capital:    ${self.capital:,.2f}")
        print(f"Total PnL:        ${self.stats['total_pnl']:,.2f} ({pnl_pct:+.2f}%)")
        print(f"")
        print(f"Total Trades:     {self.stats['trades']}")
        print(f"Wins:             {self.stats['wins']}")
        print(f"Losses:           {self.stats['losses']}")
        print(f"Win Rate:         {win_rate:.1f}%")
        print(f"Max Drawdown:     {self.stats['max_drawdown']:.2%}")
        print(f"{'='*60}\n")


async def main():
    """Run paper trading."""
    bot = PaperTradingBot(
        symbol="BTC/USDT",
        initial_capital=10000.0,
    )
    
    # Run for 24 hours (or until Ctrl+C)
    await bot.run(duration_hours=24)


if __name__ == "__main__":
    print("\n📄 Starting Paper Trading Bot...")
    print("Press Ctrl+C to stop\n")
    
    asyncio.run(main())
