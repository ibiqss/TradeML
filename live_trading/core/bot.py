# -*- coding: utf-8 -*-
"""
LiveTradingBot — main bot class (orchestrator).

Delegates entry logic to EntryEngine and exit logic to ExitEngine.
"""
import asyncio
from typing import Optional
from pathlib import Path
from datetime import datetime

import ccxt

from .config import BotConfig, logger
from .models import Position
from .signal_engine import SignalEngine
from .risk_engine import RiskEngine
from .order_executor import OrderExecutor
from .position import PositionManager, TradeHistoryManager
from .data_fetcher import DataFetcher
from .telegram import TelegramNotifier
from .entry_engine import EntryEngine
from .exit_engine import ExitEngine


class LiveTradingBot:
    """
    Production Live Trading Bot v5.0 (GENETIC_V2 + Production Hardening)
    
    ARCHITECTURE:
    - Bot places entry order + SL/TP orders on Binance
    - Binance executes SL/TP when price hits
    - Bot monitors position status via API
    - v5.0: Spread check, daily trade limit, cooldown, funding rate
    
    Delegates to:
    - EntryEngine: spread/funding checks, market order, SL/TP placement
    - ExitEngine: exit condition checks, PnL calculation, trade recording
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        telegram_token: str = None,
        telegram_chat_id: str = None,
        config: BotConfig = None,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.config = config or BotConfig()
        
        # Components (initialized in start())
        self.exchange: Optional[ccxt.Exchange] = None
        self.data_fetcher: Optional[DataFetcher] = None
        self.signal_engine: Optional[SignalEngine] = None
        self.risk_engine: Optional[RiskEngine] = None
        self.order_executor: Optional[OrderExecutor] = None
        self.position_manager: Optional[PositionManager] = None
        self.telegram: Optional[TelegramNotifier] = None
        self.entry_engine: Optional[EntryEngine] = None
        self.exit_engine: Optional[ExitEngine] = None
        
        # State
        self.running = False
        self.balance = 0.0
        self.last_candle_time = None
        self._last_balance_snapshot = 0.0
        self._last_reset_date = datetime.utcnow().date()
        self._consecutive_errors = 0
        
        # Stats
        self.stats = {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pnl": 0.0,
            "start_time": None
        }
        
        # Telegram
        if telegram_token and telegram_chat_id:
            self.telegram = TelegramNotifier(telegram_token, telegram_chat_id)
        
        # Trade History
        history_path = Path(__file__).parent.parent / "trade_history.json"
        self.trade_history = TradeHistoryManager(history_path)
        
        logger.info("\n" + "=" * 60)
        logger.info("Live Trading Bot v5.0 (WAE Strategy + Production Hardening)")
        
        # Auto-sync optimized parameters
        n_synced = BotConfig.load_optimized_params(self.config)
        if n_synced > 0:
            logger.info(f"   Config: Loaded {n_synced} params from optimization_results.json")
        else:
            logger.warning("   Config: No optimization params loaded (using defaults)")
        
        logger.info(f"   Symbol: {self.config.symbol}")
        logger.info(f"   Timeframe: {self.config.timeframe}")
        logger.info(f"   Leverage: {self.config.leverage}x")
        logger.info(f"   Strategy: T3 + ADX + WAE (GENETIC_V2)")
        logger.info("=" * 60)
    
    # =========================================================================
    # STARTUP
    # =========================================================================
    async def start(self):
        """Start the bot."""
        logger.info("Starting bot...")
        
        # Initialize exchange
        self.exchange = ccxt.binance({
            'apiKey': self.api_key,
            'secret': self.api_secret,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True,
                'recvWindow': 60000,
                'fetchCurrencies': False,
            }
        })
        
        logger.info("Loading markets...")
        self.exchange.load_markets()
        
        # Set leverage
        try:
            self.exchange.set_leverage(self.config.leverage, self.config.symbol.replace("/", ""))
            logger.info(f"Leverage set to {self.config.leverage}x")
        except Exception as e:
            logger.warning(f"Leverage setting failed: {e}")
        
        # Dynamic min_notional
        try:
            market = self.exchange.market(self.config.symbol)
            limits = market.get('limits', {}).get('cost', {})
            exchange_min = limits.get('min')
            if exchange_min and exchange_min > 0:
                old_min = self.config.min_notional
                self.config.min_notional = float(exchange_min)
                logger.info(f"Dynamic min_notional: ${self.config.min_notional} (was ${old_min})")
        except Exception as e:
            logger.warning(f"Could not fetch dynamic min_notional: {e}")
        
        # Initialize components
        self.data_fetcher = DataFetcher(self.exchange, self.config)
        self.signal_engine = SignalEngine(self.config)
        self.risk_engine = RiskEngine(self.config)
        self.risk_engine.set_exchange(self.exchange)
        self.order_executor = OrderExecutor(self.exchange, self.config)
        self.position_manager = PositionManager()
        
        # Entry & Exit engines
        self.entry_engine = EntryEngine(
            config=self.config,
            exchange=self.exchange,
            order_executor=self.order_executor,
            risk_engine=self.risk_engine,
            position_manager=self.position_manager,
            data_fetcher=self.data_fetcher,
            trade_history=self.trade_history,
            notify_fn=self._notify,
        )
        self.exit_engine = ExitEngine(
            config=self.config,
            exchange=self.exchange,
            order_executor=self.order_executor,
            risk_engine=self.risk_engine,
            position_manager=self.position_manager,
            data_fetcher=self.data_fetcher,
            signal_engine=self.signal_engine,
            trade_history=self.trade_history,
            notify_fn=self._notify,
            sync_balance_fn=self._sync_balance,
        )
        
        await self._sync_existing_position()
        await self._sync_balance()
        self.risk_engine.reset_daily(self.balance)
        self._last_balance_snapshot = self.balance
        
        # Sync initial balance to exit engine
        self.exit_engine.balance = self.balance
        self.exit_engine.stats = self.stats
        
        self.running = True
        self.stats["start_time"] = datetime.now()
        
        # Startup notification
        pause_status = "Active"
        if self.risk_engine.pause_until:
            remaining = self.risk_engine.pause_until - datetime.utcnow()
            pause_status = f"Paused ({remaining.seconds // 3600}h remaining)"
        
        mode_label = "DRY-RUN" if self.config.dry_run else "LIVE"
        
        self._notify(
            f"{mode_label} <b>BOT V5 STARTED</b>\n"
            f"{'='*24}\n"
            f"Balance: ${self.balance:.2f}\n"
            f"ATH: ${self.risk_engine.highest_balance:.2f}\n"
            f"Total Trades: {self.risk_engine.total_trades}\n"
            f"{'='*24}\n"
            f"Status: {pause_status}\n"
            f"Symbol: {self.config.symbol}\n"
            f"Strategy: WAE + T3 + ADX (GENETIC_V2)\n"
            f"Safety: Spread + DailyLimit + Cooldown + FundingRate"
        )
        
        await self._main_loop()
    
    # =========================================================================
    # SYNC
    # =========================================================================
    async def _sync_existing_position(self):
        """Sync with existing Binance position and orders on startup."""
        try:
            positions = self.exchange.fetch_positions([self.config.symbol])
            open_pos = None
            for p in positions:
                if float(p.get('contracts', 0)) != 0:
                    open_pos = p
                    break
            
            open_orders = self.exchange.fetch_open_orders(self.config.symbol)
            
            if open_pos:
                contracts = abs(float(open_pos['contracts']))
                binance_side = open_pos.get('side', '').lower()
                side = 'buy' if binance_side == 'long' else 'sell'
                entry_price = float(open_pos.get('entryPrice', 0))
                
                logger.info(f"Found existing position: {side.upper()} {contracts} @ ${entry_price:.2f}")
                
                sl_id, tp_id = None, None
                sl_price, tp_price = entry_price * 1.05, entry_price * 0.95
                
                for order in open_orders:
                    order_type = order.get('type', '')
                    if 'stop' in order_type.lower():
                        sl_id = order['id']
                        sl_price = float(order.get('stopPrice', sl_price))
                    elif 'take' in order_type.lower() or 'limit' in order_type.lower():
                        tp_id = order['id']
                        tp_price = float(order.get('price', tp_price))
                
                self.position_manager.position = Position(
                    side=side,
                    entry_price=entry_price,
                    size=contracts,
                    stop_loss=sl_price,
                    take_profit=tp_price,
                    entry_time=datetime.now(),
                    sl_order_id=sl_id,
                    tp_order_id=tp_id
                )
                logger.info(f"Position synced | SL: ${sl_price:.2f} | TP: ${tp_price:.2f}")
            
            elif open_orders:
                logger.warning(f"Found {len(open_orders)} orphan orders, canceling...")
                for order in open_orders:
                    try:
                        self.exchange.cancel_order(order['id'], self.config.symbol)
                        logger.info(f"Cancelled orphan order: {order['id']}")
                    except Exception:
                        pass
            else:
                logger.info("No existing position or orders")
                
        except Exception as e:
            logger.error(f"Position sync failed: {e}")
    
    async def _sync_position_with_exchange(self):
        """Sync internal state with Binance - detect manual closes.
        
        Skipped in dry-run mode because no real orders exist on exchange.
        """
        if self.config.dry_run:
            return
        
        try:
            internal_has_pos = self.position_manager.has_position()
            positions = self.exchange.fetch_positions([self.config.symbol])
            exchange_has_pos = any(abs(float(p.get('contracts', 0))) > 0 for p in positions)
            
            if internal_has_pos and not exchange_has_pos:
                logger.warning("MANUAL CLOSE DETECTED - Syncing internal state")
                try:
                    open_orders = self.exchange.fetch_open_orders(self.config.symbol)
                    for order in open_orders:
                        self.exchange.cancel_order(order['id'], self.config.symbol)
                        logger.info(f"Cancelled orphan order: {order['id']}")
                except Exception:
                    pass
                
                self.position_manager.close_position()
                self.position_manager.last_trade_candle_time = None
                self._last_balance_snapshot = self.balance
                logger.info("Internal state synced with exchange - ready for new trade")
                
        except Exception as e:
            logger.debug(f"Sync check failed: {e}")
    
    async def _sync_balance(self):
        """Sync balance with exchange."""
        try:
            bal = self.exchange.fetch_balance()['USDT']
            self.balance = float(bal['free']) + float(bal['used'])
            # Keep exit engine in sync
            if self.exit_engine:
                self.exit_engine.balance = self.balance
        except Exception as e:
            logger.debug(f"Balance sync error: {e}")
    
    # =========================================================================
    # MAIN LOOP
    # =========================================================================
    async def _main_loop(self):
        """Main trading loop with adaptive polling and signal catch-up."""
        logger.info("Entering main loop...")
        
        # Signal catch-up: track whether we still need to check
        self._signal_pending = False
        
        while self.running:
            try:
                await asyncio.to_thread(self.data_fetcher.fetch_candles)
                curr_time = self.data_fetcher.get_last_candle_time()
                self._consecutive_errors = 0
                await self._sync_balance()
                
                # Daily reset check
                today = datetime.utcnow().date()
                if today != self._last_reset_date:
                    summary = self.risk_engine.get_daily_summary(self.balance)
                    self._notify(summary)
                    self.risk_engine.reset_daily(self.balance)
                    self._last_reset_date = today
                    logger.info("Daily stats reset + summary sent")
                
                await self._sync_position_with_exchange()
                
                is_new_candle = (curr_time != self.last_candle_time)
                if is_new_candle:
                    logger.info(f"New Candle: {curr_time} | Balance: ${self.balance:.2f}")
                    self.last_candle_time = curr_time
                    self._signal_pending = True  # Mark: new candle needs signal check
                
                if self.position_manager.has_position():
                    # Delegate to exit engine
                    await self.exit_engine.check_position_status()
                    # Sync balance back from exit engine (may have changed after close)
                    self.balance = self.exit_engine.balance
                    self._last_balance_snapshot = self.balance
                    self._signal_pending = False  # No signal check needed while in position
                else:
                    # Signal check: on new candle OR catch-up from missed signal
                    should_check = is_new_candle or self._signal_pending
                    
                    if should_check:
                        if is_new_candle:
                            self.risk_engine.increment_cooldown_bar()
                        
                        setup = self.signal_engine.analyze(self.data_fetcher.candles)
                        
                        if setup:
                            can_trade, msg = self.risk_engine.can_trade(self.balance)
                            if can_trade:
                                # Delegate to entry engine
                                self.balance = await self.entry_engine.execute_entry(
                                    setup, curr_time, self.balance, self.stats
                                )
                                self.exit_engine.balance = self.balance
                                self._signal_pending = False  # Signal consumed
                            else:
                                logger.warning(f"Risk blocked: {msg}")
                                self._signal_pending = False  # Don't retry if risk-blocked
                        else:
                            self._signal_pending = False  # No signal found, stop retrying
                    else:
                        logger.debug("Waiting for candle close... (polling)")
                
                # Adaptive polling: faster near candle close
                sleep_time = self._get_adaptive_interval()
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                self._consecutive_errors += 1
                logger.error(f"Loop error ({self._consecutive_errors}x): {e}")
                
                if self._consecutive_errors >= 5:
                    logger.warning("5 consecutive errors — attempting reconnection...")
                    await self._reconnect_exchange()
                    self._consecutive_errors = 0
                
                await asyncio.sleep(10)
    
    def _get_adaptive_interval(self) -> float:
        """Return polling interval: faster near candle close, normal otherwise.
        
        - Last 30 seconds of candle: poll every 3 seconds (catch exact close)
        - Last 60 seconds: poll every 5 seconds (pre-positioning)
        - While in position: poll every 5 seconds (monitor exits)
        - Normal: use config poll_interval (default 15s)
        """
        try:
            now = datetime.utcnow()
            
            # Parse timeframe to minutes
            tf = self.config.timeframe
            if tf.endswith('m'):
                tf_minutes = int(tf[:-1])
            elif tf.endswith('h'):
                tf_minutes = int(tf[:-1]) * 60
            else:
                return self.config.poll_interval
            
            tf_seconds = tf_minutes * 60
            seconds_into_candle = (now.minute * 60 + now.second) % tf_seconds
            seconds_until_close = tf_seconds - seconds_into_candle
            
            # In position: always faster polling for exit detection
            if self.position_manager.has_position():
                return 5
            
            # Near candle close: speed up
            if seconds_until_close <= 30:
                logger.debug(f"Fast poll: {seconds_until_close}s to candle close")
                return 3
            elif seconds_until_close <= 60:
                return 5
            
            return self.config.poll_interval
        except Exception:
            return self.config.poll_interval
    
    # =========================================================================
    # RECONNECTION
    # =========================================================================
    async def _reconnect_exchange(self):
        """Reconnect to exchange after consecutive errors."""
        try:
            logger.info("Reconnecting to Binance...")
            self._notify("<b>RECONNECTING</b>\nMultiple errors detected, refreshing connection...")
            
            try:
                self.exchange.close()
            except Exception:
                pass
            
            self.exchange = ccxt.binance({
                'apiKey': self.api_key,
                'secret': self.api_secret,
                'enableRateLimit': True,
                'options': {
                    'defaultType': 'future',
                    'adjustForTimeDifference': True,
                    'recvWindow': 60000,
                    'fetchCurrencies': False,
                }
            })
            self.exchange.load_markets()
            
            # Update all components with new exchange
            self.data_fetcher.exchange = self.exchange
            self.order_executor.exchange = self.exchange
            self.risk_engine.set_exchange(self.exchange)
            self.entry_engine.exchange = self.exchange
            self.exit_engine.exchange = self.exchange
            
            logger.info("Reconnection successful")
            self._notify("<b>RECONNECTED</b>\nExchange connection restored.")
        except Exception as e:
            logger.error(f"Reconnection failed: {e}")
            self._notify(f"<b>RECONNECT FAILED</b>\n{e}")
    
    # =========================================================================
    # NOTIFICATIONS & STOP
    # =========================================================================
    def _notify(self, msg: str):
        """Send notification via Telegram and log."""
        if self.telegram:
            self.telegram.send(msg)
        clean_msg = msg.replace('<b>', '').replace('</b>', '').split('\n')[0]
        logger.info(f"Telegram: {clean_msg}")
    
    async def stop(self):
        """Stop the bot."""
        self.running = False
        self._notify("<b>BOT STOPPED</b>")
        logger.info("Bot stopped")
