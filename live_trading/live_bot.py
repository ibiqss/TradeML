# -*- coding: utf-8 -*-
"""
Live Trading Bot v2.0 - Optimized HTF Edition

Simplified, focused bot for 1h BTC trading.
Uses TrendFollowing + Pullback strategies with Phase 1-3 optimizations.

Features:
- 1h timeframe only (proven profitable)
- BTC only (ETH postponed)
- Comprehensive logging
- Telegram alerts
- Risk guards (overtrading, drawdown scaling)
- Funding rate filter
"""

import asyncio
import sys
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import ccxt
import ccxt.pro as ccxtpro

# Our modules
from core_strategy.strategies.trend_following import TrendFollowingStrategy, PullbackStrategy
from core_strategy.strategies import TradeSignal, TradeSetup
from live_trading.risk.risk_guards import RiskGuards, RiskAction
from live_trading.monitoring.telegram_alerts import TelegramAlert

# =============================================================================
# LOGGING SETUP
# =============================================================================
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# File handler for all logs
file_handler = logging.FileHandler(
    LOG_DIR / f"bot_{datetime.now().strftime('%Y%m%d')}.log",
    encoding='utf-8'
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s | %(levelname)s | %(name)s | %(message)s'
))

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter(
    '%(asctime)s | %(levelname)s | %(message)s'
))

# Root logger
logging.basicConfig(level=logging.DEBUG, handlers=[file_handler, console_handler])
logger = logging.getLogger("LiveBot")

# Trade logger (separate file for easy reading)
trade_logger = logging.getLogger("TradeLog")
trade_handler = logging.FileHandler(
    LOG_DIR / f"trades_{datetime.now().strftime('%Y%m%d')}.log",
    encoding='utf-8'
)
trade_handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s'))
trade_logger.addHandler(trade_handler)
trade_logger.setLevel(logging.INFO)

# CSV Trade Log (for Excel/analysis)
TRADES_CSV = LOG_DIR / f"trades_{datetime.now().strftime('%Y%m%d')}.csv"
import csv

def init_trades_csv():
    """Initialize CSV file with headers if it doesn't exist."""
    if not TRADES_CSV.exists():
        with open(TRADES_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'type', 'strategy', 'side', 'entry_price', 
                'exit_price', 'size', 'sl', 'tp', 'pnl', 'pnl_pct', 
                'duration_min', 'exit_reason', 'balance_after'
            ])

def log_trade_csv(trade_data: dict):
    """Log trade to CSV file."""
    with open(TRADES_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            trade_data.get('timestamp', ''),
            trade_data.get('type', ''),
            trade_data.get('strategy', ''),
            trade_data.get('side', ''),
            trade_data.get('entry_price', ''),
            trade_data.get('exit_price', ''),
            trade_data.get('size', ''),
            trade_data.get('sl', ''),
            trade_data.get('tp', ''),
            trade_data.get('pnl', ''),
            trade_data.get('pnl_pct', ''),
            trade_data.get('duration_min', ''),
            trade_data.get('exit_reason', ''),
            trade_data.get('balance_after', ''),
        ])
trade_logger.setLevel(logging.INFO)


# =============================================================================
# LIVE TRADING BOT
# =============================================================================
class LiveTradingBot:
    """
    Simplified live trading bot for 1h BTC.
    
    Config:
    - Symbol: BTCUSDT
    - Timeframe: 1h
    - Strategies: TrendFollowing, Pullback
    - Risk: 0.5% per trade, max 5 trades/day
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        telegram_token: str = None,
        telegram_chat_id: str = None,
        demo_mode: bool = True,
        initial_balance: float = 10000.0,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.demo_mode = demo_mode
        self.initial_balance = initial_balance
        
        # Trading config
        self.symbol = "BTC/USDT"
        self.timeframe = "1h"
        self.leverage = 10
        self.risk_per_trade = 0.005  # 0.5%
        
        # Initialize exchange
        self.exchange = None  # Set in start()
        
        # Strategies
        self.strategies = {
            "TrendFollowing": TrendFollowingStrategy(),
            "Pullback": PullbackStrategy(),
        }
        
        # Risk management
        self.risk_guards = RiskGuards(initial_balance=initial_balance)
        
        # Telegram (optional)
        self.telegram = None
        if telegram_token and telegram_chat_id:
            self.telegram = TelegramAlert(telegram_token, telegram_chat_id)
        
        # State
        self.running = False
        self.paused = False
        self.current_position = None  # {side, entry, size, sl, tp}
        self.balance = initial_balance
        self.equity = initial_balance
        
        # Data buffer
        self.candles: pd.DataFrame = None
        self.funding_rate = 0.0
        
        # Stats
        self.stats = {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pnl": 0.0,
            "start_time": None,
        }
        
        logger.info(f"{'='*60}")
        logger.info(f"🤖 LiveBot v2.0 Initialized")
        logger.info(f"   Symbol: {self.symbol}")
        logger.info(f"   Timeframe: {self.timeframe}")
        logger.info(f"   Mode: {'DEMO' if demo_mode else '🔴 LIVE'}")
        logger.info(f"   Strategies: {list(self.strategies.keys())}")
        logger.info(f"{'='*60}")
    
    async def start(self):
        """Start the bot."""
        logger.info("🚀 Starting bot...")
        
        # Initialize CSV trade log
        init_trades_csv()
        
        # Initialize exchange
        # Paper Trading: Use sync ccxt (more stable for Futures)
        # Live Trading: Use async ccxtpro for websockets
        
        exchange_config = {
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True,
            }
        }
        
        # Only add API credentials for live trading
        if not self.demo_mode:
            exchange_config['apiKey'] = self.api_key
            exchange_config['secret'] = self.api_secret
            logger.info("🔴 LIVE MODE - API credentials loaded")
            # Use async exchange for live trading (websocket support)
            self.exchange = ccxtpro.binance(exchange_config)
            self.use_websocket = True
        else:
            logger.info("📝 PAPER TRADING - Using sync Binance Futures")
            # Use sync exchange for paper trading (more stable)
            self.exchange = ccxt.binance(exchange_config)
            self.use_websocket = False
        
        # Load markets
        logger.info("📊 Loading futures markets...")
        try:
            if self.use_websocket:
                await self.exchange.load_markets()
            else:
                self.exchange.load_markets()
            logger.info(f"✅ Markets loaded: {len(self.exchange.markets)} symbols")
        except Exception as e:
            logger.warning(f"⚠️ Market load issue: {e}")
        
        # Set leverage (only in live mode)
        if not self.demo_mode:
            try:
                await self.exchange.set_leverage(self.leverage, self.symbol.replace("/", ""))
                logger.info(f"✅ Leverage set to {self.leverage}x")
            except Exception as e:
                logger.warning(f"⚠️ Could not set leverage: {e}")
        
        # Sync balance (paper trading uses simulated balance)
        await self._sync_balance()
        
        # Load initial candles
        await self._load_historical_candles()
        
        # Get funding rate (skip in paper trading to avoid API issues)
        if not self.demo_mode:
            await self._update_funding_rate()
        else:
            logger.info("💰 [PPT] Funding rate: skipped")
        
        self.running = True
        self.stats["start_time"] = datetime.now()
        
        # Alert
        await self._send_alert(
            f"🟢 Bot Started\n"
            f"Mode: {'DEMO' if self.demo_mode else 'LIVE'}\n"
            f"Balance: ${self.balance:,.2f}\n"
            f"Symbol: {self.symbol} ({self.timeframe})"
        )
        
        # Main loop
        await self._main_loop()
    
    async def stop(self):
        """Stop the bot gracefully."""
        logger.info("🛑 Stopping bot...")
        self.running = False
        
        # Close position if any
        if self.current_position:
            await self._close_position("BOT_STOP")
        
        # Close exchange (async for websocket, no-op for sync)
        if self.exchange and self.use_websocket:
            await self.exchange.close()
        
        # Final stats
        await self._send_alert(
            f"🔴 Bot Stopped\n"
            f"Runtime: {datetime.now() - self.stats['start_time']}\n"
            f"Trades: {self.stats['total_trades']}\n"
            f"PnL: ${self.stats['total_pnl']:,.2f}"
        )
    
    async def _main_loop(self):
        """Main trading loop - runs every candle close."""
        logger.info("📊 Entering main loop...")
        
        if self.use_websocket:
            # Live mode: use websocket streaming
            await self._websocket_loop()
        else:
            # Paper Trading: use polling (sync exchange)
            await self._polling_loop()
    
    async def _websocket_loop(self):
        """Websocket-based loop for live trading."""
        while self.running:
            try:
                ohlcv = await self.exchange.watch_ohlcv(self.symbol, self.timeframe)
                self._update_candles(ohlcv)
                if self._is_candle_closed():
                    await self._on_candle_close()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"❌ Websocket error: {e}", exc_info=True)
                await asyncio.sleep(5)
    
    async def _polling_loop(self):
        """Polling-based loop for paper trading (uses sync exchange)."""
        logger.info("🔄 Paper Trading: Polling mode (checking every 60 seconds)")
        last_candle_time = None
        
        while self.running:
            try:
                # Fetch latest candles using sync exchange
                ohlcv = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=200)
                self._update_candles(ohlcv)
                
                # ALWAYS check position SL/TP on every poll (not just candle close)
                if self.current_position:
                    await self._check_position_exit()
                
                # Check for new candle
                current_candle_time = self.candles.index[-1]
                if last_candle_time is None:
                    last_candle_time = current_candle_time
                    logger.info(f"📊 Initial candle: {current_candle_time}")
                elif current_candle_time > last_candle_time:
                    logger.info(f"🕐 New candle detected: {current_candle_time}")
                    last_candle_time = current_candle_time
                    await self._on_candle_close()
                
                # Wait before next poll (60 seconds for 1h candles)
                await asyncio.sleep(60)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"❌ Polling error: {e}", exc_info=True)
                await asyncio.sleep(30)
    
    async def _on_candle_close(self):
        """Handle candle close - main trading logic."""
        current_price = self.candles['close'].iloc[-1]
        logger.info(f"📍 Candle closed: ${current_price:,.2f}")
        
        # Update funding rate every 8 hours (live mode only)
        if not self.demo_mode and datetime.now().hour % 8 == 0:
            await self._update_funding_rate()
        
        # Balance is simulated in paper trading, no sync needed
        if not self.demo_mode:
            await self._sync_balance()
        
        # Check existing position
        if self.current_position:
            await self._manage_position()
        else:
            # Look for entry
            if not self.paused:
                await self._check_entry()
    
    async def _check_entry(self):
        """Check for trade entry signals."""
        
        # Risk check first
        risk_result = self.risk_guards.check_can_trade(
            capital=self.balance,
            current_atr=self._get_atr(),
            normal_atr=self._get_atr(period=100),
        )
        
        if risk_result.action != RiskAction.ALLOW:
            logger.info(f"⚠️ Risk blocked: {risk_result.reason}")
            return
        
        # Check each strategy
        for name, strategy in self.strategies.items():
            # TrendFollowing uses funding_rate, Pullback doesn't
            if name == "TrendFollowing":
                signal = strategy.generate_signal(
                    df=self.candles,
                    balance=self.balance,
                    symbol="BTCUSDT",
                    funding_rate=self.funding_rate,
                )
            else:
                signal = strategy.generate_signal(
                    df=self.candles,
                    balance=self.balance,
                    symbol="BTCUSDT",
                )
            
            if signal:
                logger.info(f"📈 Signal from {name}: {signal.signal.name}")
                trade_logger.info(
                    f"SIGNAL | {name} | {signal.signal.name} | "
                    f"Entry: {signal.entry_price:.2f} | "
                    f"SL: {signal.stop_loss:.2f} | "
                    f"TP: {signal.take_profit:.2f}"
                )
                
                # Execute trade
                await self._execute_entry(signal, name)
                break  # Only one trade at a time
    
    async def _execute_entry(self, setup: TradeSetup, strategy_name: str):
        """Execute trade entry."""
        
        # Calculate position size
        risk_amount = self.balance * self.risk_per_trade
        stop_distance = abs(setup.entry_price - setup.stop_loss)
        position_size = risk_amount / stop_distance
        
        # Apply leverage
        position_size = min(position_size, self.balance * self.leverage / setup.entry_price)
        
        side = "buy" if setup.signal == TradeSignal.LONG else "sell"
        
        logger.info(f"🎯 Executing {side.upper()} | Size: {position_size:.4f} BTC")
        
        try:
            if self.demo_mode:
                # Simulated order
                order = {
                    "id": f"demo_{datetime.now().timestamp()}",
                    "price": setup.entry_price,
                    "amount": position_size,
                    "side": side,
                }
                logger.info(f"📝 [DEMO] Order placed: {order}")
            else:
                # Real order
                order = await self.exchange.create_market_order(
                    symbol=self.symbol,
                    side=side,
                    amount=position_size,
                )
                logger.info(f"✅ Order filled: {order['id']}")
            
            # Set position
            self.current_position = {
                "side": side,
                "entry": setup.entry_price,
                "size": position_size,
                "sl": setup.stop_loss,
                "tp": setup.take_profit,
                "strategy": strategy_name,
                "entry_time": datetime.now(),
            }
            
            self.stats["total_trades"] += 1
            
            # Log and alert
            trade_logger.info(
                f"ENTRY | {side.upper()} | {position_size:.4f} BTC @ {setup.entry_price:.2f} | "
                f"SL: {setup.stop_loss:.2f} | TP: {setup.take_profit:.2f} | {strategy_name}"
            )
            
            await self._send_alert(
                f"🟢 Trade Opened\n"
                f"Side: {side.upper()}\n"
                f"Entry: ${setup.entry_price:,.2f}\n"
                f"Size: {position_size:.4f} BTC\n"
                f"SL: ${setup.stop_loss:,.2f}\n"
                f"TP: ${setup.take_profit:,.2f}\n"
                f"Strategy: {strategy_name}"
            )
            
        except Exception as e:
            logger.error(f"❌ Order failed: {e}", exc_info=True)
    
    async def _manage_position(self):
        """Manage open position - check SL/TP."""
        if not self.current_position:
            return
        
        current_price = self.candles['close'].iloc[-1]
        pos = self.current_position
        
        # Check SL
        if pos["side"] == "buy":
            if current_price <= pos["sl"]:
                await self._close_position("STOP_LOSS")
                return
            if current_price >= pos["tp"]:
                await self._close_position("TAKE_PROFIT")
                return
        else:  # sell
            if current_price >= pos["sl"]:
                await self._close_position("STOP_LOSS")
                return
            if current_price <= pos["tp"]:
                await self._close_position("TAKE_PROFIT")
                return
        
        # Log position status
        pnl = self._calculate_pnl(current_price)
        logger.debug(f"📊 Position: {pos['side']} | Entry: {pos['entry']:.2f} | Current: {current_price:.2f} | PnL: ${pnl:.2f}")
    
    async def _check_position_exit(self):
        """Check position SL/TP using current price (called every poll, not just candle close)."""
        if not self.current_position:
            return
        
        # Get current price from last candle (updated every poll)
        current_price = self.candles['close'].iloc[-1]
        pos = self.current_position
        
        # For more accurate check, also get the high/low of current forming candle
        current_high = self.candles['high'].iloc[-1]
        current_low = self.candles['low'].iloc[-1]
        
        hit_sl = False
        hit_tp = False
        
        if pos["side"] == "buy":
            # Long position: SL hit if low touched SL, TP hit if high touched TP
            hit_sl = current_low <= pos["sl"]
            hit_tp = current_high >= pos["tp"]
        else:  # sell
            # Short position: SL hit if high touched SL, TP hit if low touched TP
            hit_sl = current_high >= pos["sl"]
            hit_tp = current_low <= pos["tp"]
        
        if hit_sl:
            logger.info(f"🛑 SL Hit! Price touched {pos['sl']:.2f}")
            await self._close_position("STOP_LOSS")
        elif hit_tp:
            logger.info(f"🎯 TP Hit! Price touched {pos['tp']:.2f}")
            await self._close_position("TAKE_PROFIT")
    
    async def _close_position(self, reason: str):
        """Close current position."""
        if not self.current_position:
            return
        
        pos = self.current_position
        current_price = self.candles['close'].iloc[-1]
        pnl = self._calculate_pnl(current_price)
        
        close_side = "sell" if pos["side"] == "buy" else "buy"
        
        try:
            if self.demo_mode:
                logger.info(f"📝 [DEMO] Position closed @ {current_price:.2f}")
            else:
                await self.exchange.create_market_order(
                    symbol=self.symbol,
                    side=close_side,
                    amount=pos["size"],
                )
            
            # Update balance and stats
            self.balance += pnl
            self.stats["total_pnl"] += pnl
            if pnl > 0:
                self.stats["wins"] += 1
            else:
                self.stats["losses"] += 1
            
            # Record to risk guards
            self.risk_guards.record_trade_result(pnl, self.balance)
            
            # Calculate metrics
            duration = datetime.now() - pos['entry_time']
            duration_min = duration.total_seconds() / 60
            pnl_pct = (pnl / (pos['entry'] * pos['size'])) * 100 if pos['size'] > 0 else 0
            
            # Log to console and file
            result_emoji = "🟢 WIN" if pnl > 0 else "🔴 LOSS"
            trade_logger.info(
                f"{result_emoji} | {pos['strategy']} | {pos['side'].upper()} | "
                f"Entry: ${pos['entry']:.2f} → Exit: ${current_price:.2f} | "
                f"PnL: ${pnl:.2f} ({pnl_pct:+.2f}%) | {reason} | "
                f"Duration: {int(duration_min)}min | Balance: ${self.balance:,.2f}"
            )
            
            # Log to CSV for analysis
            log_trade_csv({
                'timestamp': datetime.now().isoformat(),
                'type': 'EXIT',
                'strategy': pos['strategy'],
                'side': pos['side'],
                'entry_price': pos['entry'],
                'exit_price': current_price,
                'size': pos['size'],
                'sl': pos['sl'],
                'tp': pos['tp'],
                'pnl': round(pnl, 2),
                'pnl_pct': round(pnl_pct, 2),
                'duration_min': round(duration_min, 1),
                'exit_reason': reason,
                'balance_after': round(self.balance, 2),
            })
            
            # Telegram alert
            await self._send_alert(
                f"{'🟢' if pnl > 0 else '🔴'} Trade Closed\n"
                f"Strategy: {pos['strategy']}\n"
                f"Side: {pos['side'].upper()}\n"
                f"Entry: ${pos['entry']:,.2f}\n"
                f"Exit: ${current_price:,.2f}\n"
                f"PnL: ${pnl:,.2f} ({pnl_pct:+.2f}%)\n"
                f"Reason: {reason}\n"
                f"Duration: {int(duration_min)} min\n"
                f"Balance: ${self.balance:,.2f}"
            )
            
            self.current_position = None
            
        except Exception as e:
            logger.error(f"❌ Close failed: {e}", exc_info=True)
    
    def _calculate_pnl(self, current_price: float) -> float:
        """Calculate current PnL."""
        if not self.current_position:
            return 0
        
        pos = self.current_position
        if pos["side"] == "buy":
            return (current_price - pos["entry"]) * pos["size"]
        else:
            return (pos["entry"] - current_price) * pos["size"]
    
    def _get_atr(self, period: int = 14) -> float:
        """Calculate ATR."""
        if self.candles is None or len(self.candles) < period:
            return 0
        
        df = self.candles
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean().iloc[-1]
    
    async def _load_historical_candles(self):
        """Load historical candles."""
        logger.info("📥 Loading historical candles...")
        
        # Use sync or async based on exchange type
        if self.use_websocket:
            ohlcv = await self.exchange.fetch_ohlcv(
                self.symbol,
                self.timeframe,
                limit=200
            )
        else:
            # Sync exchange
            ohlcv = self.exchange.fetch_ohlcv(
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
        
        logger.info(f"✅ Loaded {len(self.candles)} candles")
    
    def _update_candles(self, ohlcv: list):
        """Update candles buffer with new data."""
        if not ohlcv:
            return
        
        new_df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        new_df['timestamp'] = pd.to_datetime(new_df['timestamp'], unit='ms')
        new_df.set_index('timestamp', inplace=True)
        
        # Update existing or append
        self.candles = pd.concat([self.candles, new_df])
        self.candles = self.candles[~self.candles.index.duplicated(keep='last')]
        self.candles = self.candles.tail(500)  # Keep last 500
    
    def _is_candle_closed(self) -> bool:
        """Check if the latest candle is closed."""
        if self.candles is None or len(self.candles) < 2:
            return False
        
        # New candle started = previous closed
        return True  # Simplified - watch_ohlcv already handles this
    
    async def _update_funding_rate(self):
        """Get current funding rate."""
        try:
            funding = await self.exchange.fetch_funding_rate(self.symbol)
            self.funding_rate = funding.get('fundingRate', 0)
            logger.info(f"💰 Funding rate: {self.funding_rate:.4%}")
        except Exception as e:
            logger.warning(f"⚠️ Could not get funding rate: {e}")
    
    async def _sync_balance(self):
        """Sync balance with exchange (Paper Trading uses simulated balance)."""
        # Paper Trading: use simulated balance, skip API call for balance
        if self.demo_mode:
            logger.info(f"💵 [PPT] Simulated Balance: ${self.balance:,.2f}")
            return
        
        try:
            # Futures balance - explicitly set type
            balance = await self.exchange.fetch_balance({'type': 'future'})
            self.balance = balance.get('USDT', {}).get('free', self.balance)
            self.equity = balance.get('USDT', {}).get('total', self.equity)
            logger.info(f"💵 Balance: ${self.balance:,.2f} | Equity: ${self.equity:,.2f}")
        except Exception as e:
            # If API fails, continue with simulated balance
            logger.warning(f"⚠️ Balance API failed, using simulated: {e}")
            logger.info(f"💵 [PPT] Simulated Balance: ${self.balance:,.2f}")
    
    async def _send_alert(self, message: str):
        """Send Telegram alert."""
        if self.telegram:
            try:
                await asyncio.to_thread(self.telegram.send_message, message)
            except Exception as e:
                logger.warning(f"⚠️ Telegram error: {e}")
        
        logger.info(f"📱 Alert: {message[:50]}...")


# =============================================================================
# MAIN
# =============================================================================
async def main():
    """Main entry point."""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    bot = LiveTradingBot(
        api_key=os.getenv("BINANCE_API_KEY", ""),
        api_secret=os.getenv("BINANCE_API_SECRET", ""),
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        demo_mode=True,  # DEMO mode - change to False for live
        initial_balance=10000.0,
    )
    
    try:
        await bot.start()
    except KeyboardInterrupt:
        await bot.stop()
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}", exc_info=True)
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(main())
