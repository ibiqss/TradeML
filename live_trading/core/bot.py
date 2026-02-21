# -*- coding: utf-8 -*-
"""
LiveTradingBot — main bot class (orchestrator).

Delegates entry logic to EntryEngine and exit logic to ExitEngine.
"""

import asyncio
from typing import Optional
from pathlib import Path
from datetime import datetime, timedelta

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
from .metrics import MetricsExporter
from .metrics_server import MetricsServer
from .strategy_builder import StrategyRulesLoader
from .symbol_context import SymbolContext, create_symbol_context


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
        api_key: Optional[str],
        api_secret: Optional[str],
        telegram_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        config: Optional[BotConfig] = None,
    ):
        self.api_key = api_key or ""
        self.api_secret = api_secret or ""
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
        self.strategy_builder: Optional[StrategyRulesLoader] = None

        # State
        self.running = False
        self.balance = 0.0
        self.last_candle_time = None
        self._last_balance_snapshot = 0.0
        self._last_reset_date = datetime.utcnow().date()
        self._last_balance_sync = datetime.utcnow() - timedelta(seconds=3600)
        self._last_position_sync = datetime.utcnow() - timedelta(seconds=3600)
        self._last_rest_refresh = datetime.utcnow() - timedelta(seconds=3600)
        self._consecutive_errors = 0
        self._last_heartbeat = datetime.utcnow()
        self._heartbeat_interval = 1800  # 30 minutes

        # Multi-pair contexts
        self.contexts: dict[str, SymbolContext] = {}
        self._last_weekly_reset = datetime.utcnow().isocalendar()[1]

        # Stats
        self.stats = {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pnl": 0.0,
            "start_time": None,
        }

        # Telegram
        if telegram_token and telegram_chat_id:
            self.telegram = TelegramNotifier(telegram_token, telegram_chat_id)

        self.runtime_dir = Path(__file__).parent.parent.parent / "logs" / "runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

        # Trade History
        history_path = self.runtime_dir / "trade_history.json"
        self.trade_history = TradeHistoryManager(history_path)

        # Metrics exporter
        self.metrics = MetricsExporter()

        logger.info("\n" + "=" * 60)
        logger.info("Live Trading Bot v5.0 (WAE Strategy + Production Hardening)")

        # Auto-sync optimized parameters
        n_synced = BotConfig.load_optimized_params(self.config)
        if n_synced > 0:
            logger.info(
                f"   Config: Loaded {n_synced} params from optimization_results.json"
            )
        else:
            logger.warning("   Config: No optimization params loaded (using defaults)")

        logger.info(f"   Symbol: {self.config.symbol}")
        logger.info(f"   Timeframe: {self.config.timeframe}")
        logger.info(f"   Leverage: {self.config.leverage}x")
        logger.info(f"   Strategy Mode: {self.config.strategy_mode}")
        logger.info(f"   WebSocket: {'ON' if self.config.use_websocket else 'OFF'}")
        logger.info("=" * 60)

    # =========================================================================
    # STARTUP
    # =========================================================================
    async def start(self):
        """Start the bot."""
        logger.info("Starting bot...")

        if not self.config.dry_run and (not self.api_key or not self.api_secret):
            raise ValueError(
                "LIVE mode requires BINANCE_API_KEY and BINANCE_API_SECRET"
            )

        # Initialize exchange
        self.exchange = ccxt.binance(
            {
                "apiKey": self.api_key,
                "secret": self.api_secret,
                "enableRateLimit": True,
                "options": {
                    "defaultType": "future",
                    "adjustForTimeDifference": True,
                    "recvWindow": 60000,
                    "fetchCurrencies": False,
                },
            }
        )

        logger.info("Loading markets...")
        await asyncio.to_thread(self.exchange.load_markets)

        # Set leverage
        try:
            await asyncio.to_thread(
                self.exchange.set_leverage,
                self.config.leverage,
                self.config.symbol.replace("/", ""),
            )
            logger.info(f"Leverage set to {self.config.leverage}x")
        except Exception as e:
            logger.warning(f"Leverage setting failed: {e}")

        # Dynamic min_notional
        try:
            market = self.exchange.market(self.config.symbol)
            limits = market.get("limits", {}).get("cost", {})
            exchange_min = limits.get("min")
            if exchange_min and exchange_min > 0:
                old_min = self.config.min_notional
                self.config.min_notional = float(exchange_min)
                logger.info(
                    f"Dynamic min_notional: ${self.config.min_notional} (was ${old_min})"
                )
        except Exception as e:
            logger.warning(f"Could not fetch dynamic min_notional: {e}")

        # Initialize components
        self.data_fetcher = DataFetcher(self.exchange, self.config)
        self.signal_engine = SignalEngine(self.config)
        self.risk_engine = RiskEngine(self.config)
        self.risk_engine.set_exchange(self.exchange)
        if self.config.dry_run:
            self.risk_engine.replace_exposure_snapshot({})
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

        # Multi-pair: create SymbolContexts for all configured symbols
        active_symbols = self.config.symbols or [self.config.symbol]
        for sym in active_symbols:
            if sym == self.config.symbol:
                # Primary symbol uses already-initialized components
                ctx = SymbolContext(
                    symbol=sym,
                    data_fetcher=self.data_fetcher,
                    signal_engine=self.signal_engine,
                    entry_engine=self.entry_engine,
                    exit_engine=self.exit_engine,
                    position_manager=self.position_manager,
                )
            else:
                ctx = create_symbol_context(
                    exchange=self.exchange,
                    base_config=self.config,
                    symbol=sym,
                    risk_engine=self.risk_engine,
                    trade_history=self.trade_history,
                    notify_fn=self._notify,
                    sync_balance_fn=self._sync_balance,
                )
            self.contexts[sym] = ctx

        self.strategy_builder = StrategyRulesLoader(self.config)
        self.strategy_builder.load()

        # Start websocket + initial candle bootstrap for ALL symbols
        for sym, ctx in self.contexts.items():
            await ctx.data_fetcher.start_websocket()
            await asyncio.to_thread(
                ctx.data_fetcher.fetch_candles,
                self.config.candle_fetch_limit,
            )
            # Set leverage per symbol (primary already set above)
            if sym != self.config.symbol:
                try:
                    await asyncio.to_thread(
                        self.exchange.set_leverage,
                        self.config.leverage,
                        sym.replace("/", ""),
                    )
                    logger.info(f"Leverage set to {self.config.leverage}x for {sym}")
                except Exception as e:
                    logger.warning(f"Leverage setting for {sym} failed: {e}")

        # Strategy rules loaded synchronously above (readonly)

        await self._sync_existing_position()
        await self._sync_balance()

        # Recover dry-run position from saved state
        if self.config.dry_run:
            self._load_position_state()

        self.risk_engine.reset_daily(self.balance)
        self._last_balance_snapshot = self.balance
        self._heartbeat_interval = 1800  # 30 minutes
        now = datetime.utcnow()
        self._last_balance_sync = now
        self._last_position_sync = now
        self._last_rest_refresh = now

        # Sync initial balance to all exit engines
        for ctx in self.contexts.values():
            ctx.exit_engine.balance = self.balance
            ctx.exit_engine.stats = self.stats

        self.running = True

        # Start metrics HTTP server
        self._metrics_server = MetricsServer()
        await self._metrics_server.start()
        self.stats["start_time"] = datetime.now()

        # Startup notification
        pause_status = "Active"
        if self.risk_engine.pause_until:
            remaining = self.risk_engine.pause_until - datetime.utcnow()
            pause_status = f"Paused ({remaining.seconds // 3600}h remaining)"

        mode_label = "DRY-RUN" if self.config.dry_run else "LIVE"
        symbols_str = ", ".join(self.contexts.keys())

        self._notify(
            f"{mode_label} <b>BOT V5 STARTED</b>\n"
            f"{'=' * 24}\n"
            f"Balance: ${self.balance:.2f}\n"
            f"ATH: ${self.risk_engine.highest_balance:.2f}\n"
            f"Total Trades: {self.risk_engine.total_trades}\n"
            f"{'=' * 24}\n"
            f"Status: {pause_status}\n"
            f"Symbols: {symbols_str}\n"
            f"Strategy: {self.config.strategy_mode}\n"
            f"Safety: Spread + DailyLimit + WeeklyLimit + Cooldown"
        )

        await self._main_loop()

    # =========================================================================
    # SYNC
    # =========================================================================
    def _build_exposure_snapshot(
        self, positions: list[dict]
    ) -> dict[str, dict[str, float]]:
        """Convert exchange positions into notional exposure snapshot."""
        snapshot: dict[str, dict[str, float]] = {}
        for p in positions or []:
            contracts = abs(float(p.get("contracts", 0.0) or 0.0))
            if contracts <= 0:
                continue

            side_raw = str(p.get("side", "")).lower()
            if side_raw not in {"long", "short"}:
                continue

            symbol = (
                p.get("symbol")
                or p.get("info", {}).get("symbol")
                or self.config.symbol.replace("/", "")
            )
            symbol = str(symbol).replace("/", "")

            entry_price = float(p.get("entryPrice", 0.0) or 0.0)
            mark_price = float(p.get("markPrice", 0.0) or 0.0)
            ref_price = mark_price if mark_price > 0 else entry_price
            notional = contracts * ref_price
            if notional <= 0:
                continue

            legs = snapshot.setdefault(symbol, {"long": 0.0, "short": 0.0})
            legs[side_raw] = legs.get(side_raw, 0.0) + notional

        return snapshot

    async def _sync_existing_position(self):
        """Sync with existing Binance position and orders on startup."""
        if self.exchange is None:
            return
        if self.config.dry_run:
            return

        try:
            positions = await asyncio.to_thread(
                self.exchange.fetch_positions,
                [self.config.symbol],
            )
            if self.risk_engine:
                self.risk_engine.replace_exposure_snapshot(
                    self._build_exposure_snapshot(positions)
                )

            open_pos = None
            for p in positions:
                if float(p.get("contracts", 0)) != 0:
                    open_pos = p
                    break

            open_orders = await asyncio.to_thread(
                self.exchange.fetch_open_orders,
                self.config.symbol,
            )

            if open_pos:
                contracts = abs(float(open_pos["contracts"]))
                binance_side = open_pos.get("side", "").lower()
                side = "buy" if binance_side == "long" else "sell"
                entry_price = float(open_pos.get("entryPrice", 0))

                logger.info(
                    f"Found existing position: {side.upper()} {contracts} @ ${entry_price:.2f}"
                )

                sl_id, tp_id = None, None
                sl_price, tp_price = entry_price * 1.05, entry_price * 0.95

                for order in open_orders:
                    order_type = order.get("type", "")
                    if "stop" in order_type.lower():
                        sl_id = order["id"]
                        sl_price = float(order.get("stopPrice", sl_price))
                    elif "take" in order_type.lower() or "limit" in order_type.lower():
                        tp_id = order["id"]
                        tp_price = float(order.get("price", tp_price))

                self.position_manager.position = Position(
                    side=side,
                    entry_price=entry_price,
                    size=contracts,
                    stop_loss=sl_price,
                    take_profit=tp_price,
                    entry_time=datetime.now(),
                    sl_order_id=sl_id,
                    tp_order_id=tp_id,
                )
                logger.info(
                    f"Position synced | SL: ${sl_price:.2f} | TP: ${tp_price:.2f}"
                )

            elif open_orders:
                logger.warning(f"Found {len(open_orders)} orphan orders, canceling...")
                for order in open_orders:
                    try:
                        await asyncio.to_thread(
                            self.exchange.cancel_order,
                            order["id"],
                            self.config.symbol,
                        )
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
        if self.exchange is None:
            return

        try:
            internal_has_pos = self.position_manager.has_position()
            positions = await asyncio.to_thread(
                self.exchange.fetch_positions,
                [self.config.symbol],
            )
            if self.risk_engine:
                self.risk_engine.replace_exposure_snapshot(
                    self._build_exposure_snapshot(positions)
                )
            exchange_has_pos = any(
                abs(float(p.get("contracts", 0))) > 0 for p in positions
            )

            if internal_has_pos and not exchange_has_pos:
                logger.warning("MANUAL CLOSE DETECTED - Syncing internal state")
                try:
                    open_orders = await asyncio.to_thread(
                        self.exchange.fetch_open_orders,
                        self.config.symbol,
                    )
                    for order in open_orders:
                        await asyncio.to_thread(
                            self.exchange.cancel_order,
                            order["id"],
                            self.config.symbol,
                        )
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
        if self.exchange is None:
            return

        # Dry-run without API keys: keep synthetic balance for local testing.
        if self.config.dry_run and (not self.api_key or not self.api_secret):
            if self.balance <= 0:
                self.balance = 100.0
            if self.exit_engine:
                self.exit_engine.balance = self.balance
            return

        try:
            balance_data = await asyncio.to_thread(self.exchange.fetch_balance)
            bal = balance_data.get("USDT", {})
            free = float(bal.get("free", 0.0) or 0.0)
            used = float(bal.get("used", 0.0) or 0.0)
            self.balance = free + used
            # Keep exit engine in sync
            if self.exit_engine:
                self.exit_engine.balance = self.balance
        except Exception as e:
            logger.debug(f"Balance sync error: {e}")

    async def _heartbeat(self):
        """Send periodic heartbeat status via Telegram (every 30 min)."""
        now = datetime.utcnow()
        elapsed = (now - self._last_heartbeat).total_seconds()
        if elapsed < self._heartbeat_interval:
            return

        self._last_heartbeat = now

        # Also save position state periodically
        self._save_position_state()

        uptime = now - self.stats.get("start_time", now)
        uptime_str = f"{uptime.seconds // 3600}h {(uptime.seconds % 3600) // 60}m"

        pos = self.position_manager.position
        pos_str = "None"
        if pos:
            price = self.data_fetcher.get_last_price()
            if pos.side == "buy":
                pnl_pct = (
                    ((price - pos.entry_price) / pos.entry_price)
                    * 100
                    * self.config.leverage
                )
            else:
                pnl_pct = (
                    ((pos.entry_price - price) / pos.entry_price)
                    * 100
                    * self.config.leverage
                )
            pos_str = f"{pos.side} @ {pos.entry_price:.2f} ({pnl_pct:+.1f}%)"

        mode_label = "DRY" if self.config.dry_run else "LIVE"
        self._notify(
            f"💓 <b>HEARTBEAT</b> [{mode_label}]\n"
            f"Balance: ${self.balance:.2f}\n"
            f"Position: {pos_str}\n"
            f"Uptime: {uptime_str}\n"
            f"Errors: {self._consecutive_errors}"
        )

        # Export metrics for dashboard
        self.metrics.export(
            balance=self.balance,
            position=self.metrics.build_position_dict(pos),
            stats=self.stats,
            risk_state=self.metrics.build_risk_dict(self.risk_engine),
            config_summary=self.metrics.build_config_dict(self.config),
            strategy_state={
                **(self.signal_engine.get_status() if self.signal_engine else {}),
                "rules_loader": self.strategy_builder.get_status()
                if self.strategy_builder
                else {},
            },
            data_state=self.data_fetcher.get_status() if self.data_fetcher else {},
        )

    async def _refresh_market_data(self):
        """Refresh candles with websocket-first + REST fallback."""
        if self.data_fetcher is None:
            return

        now = datetime.utcnow()
        ws_recent = self.data_fetcher.has_recent_ws_data(
            max_age_seconds=max(
                self.config.ws_stale_seconds, self.config.poll_interval * 3, 30
            )
        )
        needs_rest = (
            self.data_fetcher.candles is None
            or not ws_recent
            or (now - self._last_rest_refresh).total_seconds()
            >= self.config.rest_refresh_seconds
        )

        if not needs_rest:
            return

        limit = max(200, int(self.config.candle_fetch_limit))
        if self.data_fetcher.candles is None:
            await asyncio.to_thread(self.data_fetcher.fetch_candles, limit)
        else:
            await asyncio.to_thread(self.data_fetcher.fetch_candles_incremental, limit)
        self._last_rest_refresh = now

    # =========================================================================
    # MAIN LOOP
    # =========================================================================
    async def _main_loop(self):
        """Main trading loop — iterates all symbols with adaptive polling."""
        logger.info("Entering main loop...")

        while self.running:
            try:
                # ---- Periodic checks (shared across all symbols) ----
                now = datetime.utcnow()

                # Balance sync
                if (
                    now - self._last_balance_sync
                ).total_seconds() >= self.config.balance_sync_interval:
                    await self._sync_balance()
                    self._last_balance_sync = now

                # Heartbeat
                await self._heartbeat()

                # Daily reset
                today = now.date()
                if today != self._last_reset_date:
                    summary = self.risk_engine.get_daily_summary(self.balance)
                    self._notify(summary)
                    self.risk_engine.reset_daily(self.balance)
                    self._last_reset_date = today
                    logger.info("Daily stats reset + summary sent")

                # Weekly reset (ISO week number change)
                current_week = now.isocalendar()[1]
                if current_week != self._last_weekly_reset:
                    self.risk_engine.reset_weekly(self.balance)
                    self._last_weekly_reset = current_week
                    logger.info("Weekly stats reset")

                # Position sync
                if (
                    now - self._last_position_sync
                ).total_seconds() >= self.config.position_sync_interval:
                    await self._sync_position_with_exchange()
                    self._last_position_sync = now

                # ---- Per-symbol trading loop ----
                for sym, ctx in self.contexts.items():
                    try:
                        await self._process_symbol(ctx)
                    except Exception as e:
                        ctx.consecutive_errors += 1
                        logger.error(
                            f"[{sym}] Loop error ({ctx.consecutive_errors}x): {e}"
                        )
                        if ctx.consecutive_errors >= 5:
                            logger.warning(
                                f"[{sym}] 5 consecutive errors — reconnecting..."
                            )
                            await self._reconnect_exchange()
                            ctx.consecutive_errors = 0

                # Adaptive polling
                sleep_time = self._get_adaptive_interval()
                await asyncio.sleep(sleep_time)

            except Exception as e:
                self._consecutive_errors += 1
                logger.error(f"Main loop error ({self._consecutive_errors}x): {e}")

                if self._consecutive_errors >= 5:
                    logger.warning("5 consecutive errors — attempting reconnection...")
                    await self._reconnect_exchange()
                    self._consecutive_errors = 0

                await asyncio.sleep(10)

    async def _process_symbol(self, ctx: SymbolContext):
        """Process one trading symbol for current cycle."""
        await self._refresh_symbol_data(ctx)
        curr_time = ctx.data_fetcher.get_last_candle_time()
        ctx.consecutive_errors = 0

        if curr_time is None:
            return

        is_new_candle = curr_time != ctx.last_candle_time
        if is_new_candle:
            logger.info(
                f"🕯 [{ctx.symbol}] New Candle: {curr_time} | Balance: ${self.balance:.2f}"
            )
            ctx.last_candle_time = curr_time
            ctx.signal_pending = True

        if ctx.position_manager.has_position():
            await ctx.exit_engine.check_position_status()
            self.balance = ctx.exit_engine.balance
            self._last_balance_snapshot = self.balance
            # Sync balance to all contexts
            for other_ctx in self.contexts.values():
                other_ctx.exit_engine.balance = self.balance
            ctx.signal_pending = False
        else:
            should_check = is_new_candle or ctx.signal_pending
            if should_check:
                if is_new_candle:
                    self.risk_engine.increment_cooldown_bar()

                if bool(self.config.data_skew_guard_enabled):
                    skew_ok, skew_msg = ctx.data_fetcher.is_skew_safe(
                        max_bps=self.config.data_skew_max_bps,
                        max_age_seconds=self.config.data_skew_max_age_seconds,
                    )
                    if not skew_ok:
                        logger.warning(
                            f"[{ctx.symbol}] Data skew guard blocked signal: {skew_msg}"
                        )
                        ctx.signal_pending = False
                        return

                analysis_df = ctx.data_fetcher.get_analysis_candles(
                    min_bars=120,
                    closed_only=True,
                )
                setup = ctx.signal_engine.analyze(analysis_df)
                if setup:
                    can_trade, msg = self.risk_engine.can_trade(self.balance)
                    if can_trade:
                        self.balance = await ctx.entry_engine.execute_entry(
                            setup, curr_time, self.balance, self.stats
                        )
                        for other_ctx in self.contexts.values():
                            other_ctx.exit_engine.balance = self.balance
                        ctx.signal_pending = False
                    else:
                        logger.warning(f"[{ctx.symbol}] Risk blocked: {msg}")
                        ctx.signal_pending = False
                else:
                    ctx.signal_pending = False
            else:
                logger.debug(f"[{ctx.symbol}] Waiting for candle close...")

    async def _refresh_symbol_data(self, ctx: SymbolContext):
        """Refresh candles for a specific symbol (WS-first + REST fallback)."""
        if ctx.data_fetcher is None:
            return

        now = datetime.utcnow()
        ws_recent = ctx.data_fetcher.has_recent_ws_data(
            max_age_seconds=max(
                self.config.ws_stale_seconds, self.config.poll_interval * 3, 30
            )
        )
        needs_rest = (
            ctx.data_fetcher.candles is None
            or not ws_recent
            or (now - self._last_rest_refresh).total_seconds()
            >= self.config.rest_refresh_seconds
        )

        if not needs_rest:
            return

        limit = max(200, int(self.config.candle_fetch_limit))
        if ctx.data_fetcher.candles is None:
            await asyncio.to_thread(ctx.data_fetcher.fetch_candles, limit)
        else:
            await asyncio.to_thread(ctx.data_fetcher.fetch_candles_incremental, limit)
        self._last_rest_refresh = now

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
            if tf.endswith("m"):
                tf_minutes = int(tf[:-1])
            elif tf.endswith("h"):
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
            self._notify(
                "<b>RECONNECTING</b>\nMultiple errors detected, refreshing connection...",
                critical=True,
            )

            try:
                if self.exchange is not None:
                    await asyncio.to_thread(self.exchange.close)
            except Exception:
                pass

            self.exchange = ccxt.binance(
                {
                    "apiKey": self.api_key,
                    "secret": self.api_secret,
                    "enableRateLimit": True,
                    "options": {
                        "defaultType": "future",
                        "adjustForTimeDifference": True,
                        "recvWindow": 60000,
                        "fetchCurrencies": False,
                    },
                }
            )
            await asyncio.to_thread(self.exchange.load_markets)

            # Update all components with new exchange
            if self.data_fetcher:
                self.data_fetcher.exchange = self.exchange
            if self.order_executor:
                self.order_executor.exchange = self.exchange
            if self.risk_engine:
                self.risk_engine.set_exchange(self.exchange)
            if self.entry_engine:
                self.entry_engine.exchange = self.exchange
            if self.exit_engine:
                self.exit_engine.exchange = self.exchange

            # Refresh websocket connection on new exchange object
            if self.data_fetcher:
                await self.data_fetcher.stop_websocket()
                await self.data_fetcher.start_websocket()

            logger.info("Reconnection successful")
            self._notify("<b>RECONNECTED</b>\nExchange connection restored.")
        except Exception as e:
            logger.error(f"Reconnection failed: {e}")
            self._notify(f"<b>RECONNECT FAILED</b>\n{e}")

    # =========================================================================
    # NOTIFICATIONS & STOP
    # =========================================================================
    def _notify(self, msg: str, critical: bool = False):
        """Send notification via Telegram and log."""
        if self.telegram:
            if critical:
                self.telegram.send_critical(msg)
            else:
                self.telegram.send(msg)
        clean_msg = msg.replace("<b>", "").replace("</b>", "").split("\n")[0]
        logger.info(f"Telegram: {clean_msg}")

    # =========================================================================
    # POSITION STATE PERSIST
    # =========================================================================
    _POSITION_STATE_FILE = (
        Path(__file__).parent.parent.parent / "logs" / "runtime" / "position_state.json"
    )

    def _save_position_state(self):
        """Save current position and balance to disk for crash recovery."""
        import json

        try:
            pos = self.position_manager.position
            state = {
                "balance": self.balance,
                "stats": self.stats,
                "has_position": pos is not None,
            }
            if pos:
                state["position"] = {
                    "side": pos.side,
                    "entry_price": pos.entry_price,
                    "size": pos.size,
                    "stop_loss": pos.stop_loss,
                    "take_profit": pos.take_profit,
                    "entry_time": pos.entry_time.isoformat(),
                    "sl_order_id": pos.sl_order_id,
                    "tp_order_id": pos.tp_order_id,
                    "breakeven_done": pos.breakeven_done,
                    "partial_close_done": pos.partial_close_done,
                    "entry_volume": pos.entry_volume,
                    "entry_atr": pos.entry_atr,
                    "bars_in_trade": pos.bars_in_trade,
                    "highest_pnl": pos.highest_pnl,
                    "highest_price": pos.highest_price,
                }
            self._POSITION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(self._POSITION_STATE_FILE, "w") as f:
                json.dump(state, f, indent=2, default=str)
            logger.info("Position state saved to disk")
        except Exception as e:
            logger.error(f"Failed to save position state: {e}")

    def _load_position_state(self):
        """Restore position state from disk (dry-run recovery)."""
        import json

        if not self._POSITION_STATE_FILE.exists():
            return
        try:
            with open(self._POSITION_STATE_FILE, "r") as f:
                state = json.load(f)

            if state.get("has_position") and "position" in state:
                p = state["position"]
                pos = Position(
                    side=p["side"],
                    entry_price=p["entry_price"],
                    size=p["size"],
                    stop_loss=p["stop_loss"],
                    take_profit=p["take_profit"],
                    entry_time=datetime.fromisoformat(p["entry_time"]),
                    sl_order_id=p.get("sl_order_id"),
                    tp_order_id=p.get("tp_order_id"),
                    breakeven_done=p.get("breakeven_done", False),
                    partial_close_done=p.get("partial_close_done", False),
                    entry_volume=p.get("entry_volume", 0.0),
                    entry_atr=p.get("entry_atr", 0.0),
                    bars_in_trade=p.get("bars_in_trade", 0),
                    highest_pnl=p.get("highest_pnl", 0.0),
                    highest_price=p.get("highest_price", 0.0),
                )
                self.position_manager.position = pos
                logger.info(
                    f"Position recovered from state file: {pos.side} @ {pos.entry_price}"
                )

            if "balance" in state and state["balance"] > 0:
                self.balance = state["balance"]

            # Cleanup state file after successful load
            self._POSITION_STATE_FILE.unlink(missing_ok=True)
        except Exception as e:
            logger.warning(f"Could not restore position state: {e}")

    async def stop(self):
        """Stop the bot gracefully — save all state."""
        self.running = False
        self._save_position_state()
        if self.risk_engine:
            self.risk_engine._save_state()
        if self.data_fetcher:
            await self.data_fetcher.stop_websocket()
        # StrategyRulesLoader is readonly — no stop needed
        if hasattr(self, "_metrics_server"):
            await self._metrics_server.stop()
        self._notify("<b>BOT STOPPED</b>", critical=True)
        logger.info("Bot stopped (state saved)")
