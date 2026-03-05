# -*- coding: utf-8 -*-
"""
LiveTradingBot — main bot class (orchestrator).

Delegates entry logic to EntryEngine and exit logic to ExitEngine.
"""

from __future__ import annotations

import asyncio
from typing import Optional
from pathlib import Path
from datetime import datetime, timedelta, timezone

import ccxt.pro as ccxt
import traceback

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

from .symbol_context import SymbolContext, create_symbol_context


class LiveTradingBot:
    """Production Live Trading Bot v5.

    ARCHITECTURE:
    - Bot places entry order + SL/TP orders on Binance
    - Binance executes SL/TP when price hits
    - Bot monitors position status via API
    - Production safety: Spread check, daily trade limit, cooldown, funding rate

    Strategy routing via SignalEngine → factory → IndicatorComboStrategy.
    Combo parameters (SL/TP/trailing/max_bars) flow from strategy_active.json
    through StrategyDecision.metadata into Position fields.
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

        # State
        self.running = False
        self._paused = False  # Telegram /stop sets True, /start sets False
        self.balance = 0.0
        self.last_candle_time = None
        self._last_balance_snapshot = 0.0
        self._last_reset_date = datetime.now(timezone.utc).date()
        self._last_balance_sync = datetime.now(timezone.utc) - timedelta(seconds=3600)
        self._last_position_sync = datetime.now(timezone.utc) - timedelta(seconds=3600)
        self._last_rest_refresh = datetime.now(timezone.utc) - timedelta(seconds=3600)
        self._consecutive_errors = 0
        self._last_heartbeat = datetime.now(timezone.utc)
        self._heartbeat_interval = 1800  # 30 minutes

        # Multi-pair contexts
        self.contexts: dict[str, SymbolContext] = {}
        self._last_weekly_reset = datetime.now(timezone.utc).isocalendar()[1]

        # Stats
        self.stats = {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pnl": 0.0,
            "start_time": None,
            # Signal health telemetry
            "signal_checks": 0,
            "signals_generated": 0,
            "signal_none": 0,
            "skew_blocks": 0,
            "cvd_parity_blocks": 0,
        }

        # Telegram
        if telegram_token and telegram_chat_id:
            self.telegram = TelegramNotifier(telegram_token, telegram_chat_id)
            self.telegram.register_commands(
                on_stop=self._cmd_stop,
                on_start=self._cmd_start,
                on_status=self._cmd_status,
            )

        self.runtime_dir = Path(__file__).parent.parent.parent / "logs" / "runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

        # Trade History
        history_path = self.runtime_dir / "trade_history.json"
        self.trade_history = TradeHistoryManager(history_path)

        # Metrics exporter
        self.metrics = MetricsExporter()

        logger.info("\n" + "=" * 60)
        mode_tag = "DRY-RUN" if self.config.dry_run else "LIVE"
        logger.info(f"Live Trading Bot v5 [{mode_tag}]")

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
        logger.info(f"   Strategy: {self.config.strategy_mode}")
        logger.info(f"   Risk/Trade: {self.config.risk_per_trade * 100:.1f}%")
        logger.info(f"   Max DD: {self.config.max_total_drawdown * 100:.0f}%")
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
        await self.exchange.load_markets()

        # Set leverage
        try:
            await self.exchange.set_leverage(
                self.config.leverage,
                self.config.symbol.replace("/", ""),
            )
            logger.info(f"Leverage set to {self.config.leverage}x")
        except Exception as e:
            logger.warning(f"Leverage setting failed: {e}")

        # Dynamic min_notional (use exchange value — shared across all modules)
        try:
            market = self.exchange.market(self.config.symbol)
            limits = market.get("limits", {}).get("cost", {})
            exchange_min = limits.get("min")
            if exchange_min and float(exchange_min) > 0:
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

        # Start websocket + initial candle bootstrap for ALL symbols
        for sym, ctx in self.contexts.items():
            await ctx.data_fetcher.start_websocket()
            await ctx.data_fetcher.fetch_candles(self.config.candle_fetch_limit)
            # Set leverage per symbol (primary already set above)
            if sym != self.config.symbol:
                try:
                    await self.exchange.set_leverage(
                        self.config.leverage,
                        sym.replace("/", ""),
                    )
                    logger.info(f"Leverage set to {self.config.leverage}x for {sym}")
                except Exception as e:
                    logger.warning(f"Leverage setting for {sym} failed: {e}")

        # Strategy rules loaded synchronously above (readonly)

        await self._sync_existing_position()
        await self._sync_balance()

        # Recover position metadata from saved state (crash recovery)
        # In dry-run: restores full position. In live: enriches exchange-synced
        # position with saved metadata (entry_atr, bars_in_trade, trailing params)
        self._load_position_state()

        self.risk_engine.reset_daily(self.balance)
        self._last_balance_snapshot = self.balance
        self._heartbeat_interval = 1800  # 30 minutes
        now = datetime.now(timezone.utc)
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
            remaining = self.risk_engine.pause_until - datetime.now(timezone.utc)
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

        # Start Telegram command polling
        if self.telegram:
            await self.telegram.start_polling()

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
            positions = await self.exchange.fetch_positions([self.config.symbol])
            if self.risk_engine:
                self.risk_engine.replace_exposure_snapshot(
                    self._build_exposure_snapshot(positions)
                )

            open_pos = None
            for p in positions:
                if float(p.get("contracts", 0)) != 0:
                    open_pos = p
                    break

            open_orders = await self.exchange.fetch_open_orders(self.config.symbol)

            if open_pos:
                contracts = abs(float(open_pos["contracts"]))
                binance_side = open_pos.get("side", "").lower()
                side = "buy" if binance_side == "long" else "sell"
                entry_price = float(open_pos.get("entryPrice", 0))

                logger.info(
                    f"Found existing position: {side.upper()} {contracts} @ ${entry_price:.2f}"
                )

                sl_id, tp_id = None, None
                # Side-aware defaults (only used if no orders found)
                if side == "buy":
                    sl_price = entry_price * 0.95  # LONG: SL below entry
                    tp_price = entry_price * 1.10  # LONG: TP above entry
                else:
                    sl_price = entry_price * 1.05  # SHORT: SL above entry
                    tp_price = entry_price * 0.90  # SHORT: TP below entry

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
                    entry_time=datetime.now(timezone.utc),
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
                        await self.exchange.cancel_order(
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
            positions = await self.exchange.fetch_positions([self.config.symbol])
            if self.risk_engine:
                self.risk_engine.replace_exposure_snapshot(
                    self._build_exposure_snapshot(positions)
                )
            exchange_has_pos = any(
                abs(float(p.get("contracts", 0))) > 0 for p in positions
            )

            if internal_has_pos and not exchange_has_pos:
                logger.warning("EXCHANGE CLOSE DETECTED - Syncing internal state")
                # Cancel any orphan orders
                try:
                    open_orders = await self.exchange.fetch_open_orders(
                        self.config.symbol
                    )
                    for order in open_orders:
                        try:
                            await self.exchange.cancel_order(
                                order["id"],
                                self.config.symbol,
                            )
                            logger.info(f"Cancelled orphan order: {order['id']}")
                        except Exception:
                            pass
                except Exception:
                    pass

                # Use exit_engine for proper PnL recording + trade history
                pos = self.position_manager.position
                if pos is not None and self.exit_engine:
                    try:
                        # Get actual exit price from recent trades
                        exit_price = self.data_fetcher.get_last_price()
                        try:
                            recent_trades = await self.exchange.fetch_my_trades(
                                self.config.symbol,
                                limit=10,
                            )
                            if recent_trades:
                                # Filter by close side for accuracy
                                close_side = "sell" if pos.side == "buy" else "buy"
                                matching = [
                                    t
                                    for t in recent_trades
                                    if t.get("side", "").lower() == close_side
                                ]
                                if matching:
                                    exit_price = float(matching[-1]["price"])
                                else:
                                    exit_price = float(recent_trades[-1]["price"])
                        except Exception:
                            pass

                        await self.exit_engine.close_position_with_pnl(
                            pos, exit_price, "EXCHANGE_SYNC", cancel_orders=False
                        )
                        self.balance = self.exit_engine.balance
                    except Exception as e:
                        logger.error(f"Exchange sync PnL recording failed: {e}")
                        # Fallback: at minimum clear the position
                        self.position_manager.close_position()
                else:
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
            balance_data = await self.exchange.fetch_balance()
            bal = balance_data.get("USDT", {})
            free = float(bal.get("free", 0.0) or 0.0)
            used = float(bal.get("used", 0.0) or 0.0)
            self.balance = free + used
            # Keep exit engine in sync
            if self.exit_engine:
                self.exit_engine.balance = self.balance
        except Exception as e:
            logger.debug(f"Balance sync error: {e}")

    def _build_no_trade_diagnosis(self) -> str:
        checks = int(self.stats.get("signal_checks", 0))
        generated = int(self.stats.get("signals_generated", 0))
        entries = int(self.stats.get("trades", 0))
        none = int(self.stats.get("signal_none", 0))
        skew = int(self.stats.get("skew_blocks", 0))
        b_spread = int(self.stats.get("block_spread", 0))
        b_funding = int(self.stats.get("block_funding", 0))
        b_streak = int(self.stats.get("block_loss_streak", 0))
        b_rsi = int(self.stats.get("block_rsi_guard", 0))
        b_combo = int(self.stats.get("block_combo_filter", 0))
        b_exp = int(self.stats.get("block_exposure", 0))
        b_risk = int(self.stats.get("block_risk_guard", 0))

        return (
            "NO-TRADE DIAG | "
            f"checks={checks} generated={generated} entries={entries} none={none} skew_warns={skew} "
            f"blocks[spread={b_spread},funding={b_funding},streak={b_streak},"
            f"rsi={b_rsi},combo={b_combo},exposure={b_exp},risk={b_risk}]"
        )

    def _reset_signal_health_stats(self) -> None:
        keys = [
            "signal_checks",
            "signals_generated",
            "signal_none",
            "skew_blocks",
            "cvd_parity_blocks",
            "block_spread",
            "block_funding",
            "block_loss_streak",
            "block_rsi_guard",
            "block_combo_filter",
            "block_exposure",
            "block_risk_guard",
        ]
        for k in keys:
            self.stats[k] = 0

    async def _heartbeat(self):
        """Periodic state save + metrics export (every 30 min)."""
        now = datetime.now(timezone.utc)
        elapsed = (now - self._last_heartbeat).total_seconds()
        if elapsed < self._heartbeat_interval:
            return

        self._last_heartbeat = now

        # Save position state periodically
        self._save_position_state()

        pos = self.position_manager.position

        # Export metrics for dashboard
        data_state = self.data_fetcher.get_status() if self.data_fetcher else {}
        self.metrics.export(
            balance=self.balance,
            position=self.metrics.build_position_dict(pos),
            stats=self.stats,
            risk_state=self.metrics.build_risk_dict(self.risk_engine),
            config_summary=self.metrics.build_config_dict(self.config),
            strategy_state=self.signal_engine.get_status()
            if self.signal_engine
            else {},
            data_state=data_state,
        )

        logger.info(
            "PARITY HEALTH | raw_ok=%s raw_failures=%s skew_events=%s last_skew_bps=%.2f cvd_blocks=%s",
            data_state.get("raw_klines_ok"),
            data_state.get("raw_klines_failures", 0),
            data_state.get("skew_events", 0),
            float(data_state.get("last_skew_bps", 0.0) or 0.0),
            int(self.stats.get("cvd_parity_blocks", 0)),
        )

    # =========================================================================
    # MAIN LOOP
    # =========================================================================
    async def _main_loop(self):
        """Main trading loop — iterates all symbols with adaptive polling."""
        logger.info("Entering main loop...")

        while self.running:
            try:
                # Check Telegram pause
                if self._paused:
                    await asyncio.sleep(5)
                    continue

                # ---- Periodic checks (shared across all symbols) ----
                now = datetime.now(timezone.utc)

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
                    logger.info(f"Daily summary:\n{summary}")
                    logger.info(self._build_no_trade_diagnosis())
                    self.risk_engine.reset_daily(self.balance)
                    self._reset_signal_health_stats()
                    self._last_reset_date = today
                    logger.info("Daily stats reset")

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
                            f"[{sym}] Loop error ({ctx.consecutive_errors}x): {e}\n"
                            f"{traceback.format_exc()}"
                        )
                        if ctx.consecutive_errors >= 5:
                            logger.warning(
                                f"[{sym}] 5 consecutive errors — reconnecting..."
                            )
                            await self._reconnect_exchange()
                            ctx.consecutive_errors = 0

                # WS-aware polling: wait for candle close event OR timeout
                # This makes signals instant when WS delivers candle close
                sleep_time = self._get_adaptive_interval()
                if (
                    self.config.use_websocket
                    and self.data_fetcher
                    and self.data_fetcher.has_recent_ws_data()
                ):
                    ws_triggered = await self.data_fetcher.wait_for_candle_close(
                        timeout=sleep_time
                    )
                    if ws_triggered:
                        logger.debug(
                            "WS candle close detected — processing immediately"
                        )
                else:
                    await asyncio.sleep(sleep_time)

            except Exception as e:
                self._consecutive_errors += 1
                logger.error(
                    f"Main loop error ({self._consecutive_errors}x): {e}\n"
                    f"{traceback.format_exc()}"
                )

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
            # Persist position state after every check (crash recovery)
            self._save_position_state()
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
                        # Warn-only mode: keep processing but track telemetry.
                        self.stats["skew_blocks"] = int(self.stats.get("skew_blocks", 0)) + 1
                        logger.warning(
                            f"[{ctx.symbol}] Data skew detected (warn-only): {skew_msg}"
                        )

                required_bars = max(1500, int(self.config.candle_fetch_limit))
                analysis_df = ctx.data_fetcher.get_analysis_candles(
                    min_bars=required_bars,
                    closed_only=True,
                )
                if analysis_df is None:
                    status = ctx.data_fetcher.get_status()
                    have = int(status.get("analysis_candle_count", 0))
                    logger.info(
                        f"[{ctx.symbol}] Warmup: {have}/{required_bars} closed bars "
                        "(signal analysis waiting)"
                    )
                    ctx.signal_pending = False
                    return
                self.stats["signal_checks"] = int(self.stats.get("signal_checks", 0)) + 1
                setup = ctx.signal_engine.analyze(analysis_df)
                try:
                    cvd_blocks = int(getattr(ctx.signal_engine.primary_strategy, "cvd_parity_blocks", 0))
                    self.stats["cvd_parity_blocks"] = max(int(self.stats.get("cvd_parity_blocks", 0)), cvd_blocks)
                except Exception:
                    pass
                if setup:
                    self.stats["signals_generated"] = int(self.stats.get("signals_generated", 0)) + 1
                    logger.info(
                        f"📊 [{ctx.symbol}] Signal: {setup.signal.value.upper()} "
                        f"| Entry: {setup.entry_price:.2f} | SL: {setup.stop_loss:.2f} "
                        f"| TP: {setup.take_profit:.2f} | {setup.reason}"
                    )
                    can_trade, msg = self.risk_engine.can_trade(self.balance)
                    if can_trade:
                        self.balance = await ctx.entry_engine.execute_entry(
                            setup, curr_time, self.balance, self.stats
                        )
                        for other_ctx in self.contexts.values():
                            other_ctx.exit_engine.balance = self.balance
                        ctx.signal_pending = False
                    else:
                        self.stats["block_risk_guard"] = int(self.stats.get("block_risk_guard", 0)) + 1
                        logger.warning(f"[{ctx.symbol}] Risk blocked: {msg}")
                        ctx.signal_pending = False
                else:
                    self.stats["signal_none"] = int(self.stats.get("signal_none", 0)) + 1
                    checks = int(self.stats.get("signal_checks", 0))
                    if checks > 0 and checks % 50 == 0:
                        gen = int(self.stats.get("signals_generated", 0))
                        none = int(self.stats.get("signal_none", 0))
                        skew = int(self.stats.get("skew_blocks", 0))
                        cvd_blk = int(self.stats.get("cvd_parity_blocks", 0))
                        b_spread = int(self.stats.get("block_spread", 0))
                        b_funding = int(self.stats.get("block_funding", 0))
                        b_streak = int(self.stats.get("block_loss_streak", 0))
                        b_rsi = int(self.stats.get("block_rsi_guard", 0))
                        b_combo = int(self.stats.get("block_combo_filter", 0))
                        b_exp = int(self.stats.get("block_exposure", 0))
                        b_risk = int(self.stats.get("block_risk_guard", 0))
                        logger.info(
                            f"SIGNAL HEALTH | checks={checks} generated={gen} none={none} "
                            f"skew_warns={skew} cvd_blocks={cvd_blk} "
                            f"blocks[spread={b_spread},funding={b_funding},streak={b_streak},"
                            f"rsi={b_rsi},combo={b_combo},exposure={b_exp},risk={b_risk}]"
                        )
                    logger.debug(f"📊 [{ctx.symbol}] Signal: NONE")
                    ctx.signal_pending = False
            else:
                logger.debug(f"[{ctx.symbol}] Waiting for candle close...")

    async def _refresh_symbol_data(self, ctx: SymbolContext):
        """Refresh candles for a specific symbol (WS-first + REST fallback)."""
        if ctx.data_fetcher is None:
            return

        now = datetime.now(timezone.utc)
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
            await ctx.data_fetcher.fetch_candles(limit)
        else:
            await ctx.data_fetcher.fetch_candles_incremental(limit)
        self._last_rest_refresh = now

    def _get_adaptive_interval(self) -> float:
        """Return polling interval: faster near candle close, normal otherwise.

        - Last 30 seconds of candle: poll every 3 seconds (catch exact close)
        - Last 60 seconds: poll every 5 seconds (pre-positioning)
        - While in position: poll every 5 seconds (monitor exits)
        - Normal: use config poll_interval (default 15s)
        """
        try:
            now = datetime.now(timezone.utc)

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
                    await self.exchange.close()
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
            await self.exchange.load_markets()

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
                    # Combo overrides for exit engine parity
                    "combo_trail_activation": pos.combo_trail_activation,
                    "combo_trail_step": pos.combo_trail_step,
                    "combo_max_bars": pos.combo_max_bars,
                    "combo_cooldown": pos.combo_cooldown,
                    "combo_partial_close_pct": pos.combo_partial_close_pct,
                    "combo_partial_size": pos.combo_partial_size,
                    "combo_stale_min_profit": pos.combo_stale_min_profit,
                    "combo_stale_timeout_bars": pos.combo_stale_timeout_bars,
                    "combo_retrace_trigger": pos.combo_retrace_trigger,
                    "combo_retrace_exit_pct": pos.combo_retrace_exit_pct,
                    # Entry filter overrides
                    "combo_filter_wick_rejection": pos.combo_filter_wick_rejection,
                    "combo_filter_atr_regime": pos.combo_filter_atr_regime,
                    "combo_filter_volume_confirm": pos.combo_filter_volume_confirm,
                    "combo_filter_body_quality": pos.combo_filter_body_quality,
                    "combo_filter_rsi_ob": pos.combo_filter_rsi_ob,
                    "combo_filter_rsi_os": pos.combo_filter_rsi_os,
                    # Exit overrides
                    "combo_exit_vol_dryup": pos.combo_exit_vol_dryup,
                    "combo_exit_vol_dryup_ratio": pos.combo_exit_vol_dryup_ratio,
                    "combo_exit_mom_fade": pos.combo_exit_mom_fade,
                }
            self._POSITION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(self._POSITION_STATE_FILE, "w") as f:
                json.dump(state, f, indent=2, default=str)
            logger.info("Position state saved to disk")
        except Exception as e:
            logger.error(f"Failed to save position state: {e}")

    def _load_position_state(self):
        """Restore position state from disk (crash recovery).

        In live mode: enriches exchange-synced position with saved metadata
        (entry_atr, bars_in_trade, trailing params). Exchange data is authoritative
        for size/price/SL/TP.

        In dry-run mode: fully restores the position from saved state.
        """
        import json

        if not self._POSITION_STATE_FILE.exists():
            return
        try:
            with open(self._POSITION_STATE_FILE, "r") as f:
                state = json.load(f)

            if not state.get("has_position") or "position" not in state:
                self._POSITION_STATE_FILE.unlink(missing_ok=True)
                return

            p = state["position"]

            if self.position_manager.has_position():
                # Live mode: position already synced from exchange.
                # Enrich with saved metadata that exchange doesn't have.
                pos = self.position_manager.position
                from dataclasses import replace as _dc_replace

                enriched = _dc_replace(
                    pos,
                    entry_atr=p.get("entry_atr", pos.entry_atr),
                    bars_in_trade=p.get("bars_in_trade", pos.bars_in_trade),
                    highest_pnl=p.get("highest_pnl", pos.highest_pnl),
                    highest_price=p.get("highest_price", pos.highest_price),
                    partial_close_done=p.get(
                        "partial_close_done", pos.partial_close_done
                    ),
                    entry_volume=p.get("entry_volume", pos.entry_volume),
                    combo_trail_activation=p.get(
                        "combo_trail_activation", pos.combo_trail_activation
                    ),
                    combo_trail_step=p.get("combo_trail_step", pos.combo_trail_step),
                    combo_max_bars=p.get("combo_max_bars", pos.combo_max_bars),
                    combo_cooldown=p.get("combo_cooldown", pos.combo_cooldown),
                    combo_partial_close_pct=p.get(
                        "combo_partial_close_pct", pos.combo_partial_close_pct
                    ),
                    combo_partial_size=p.get(
                        "combo_partial_size", pos.combo_partial_size
                    ),
                    combo_stale_min_profit=p.get(
                        "combo_stale_min_profit", pos.combo_stale_min_profit
                    ),
                    combo_stale_timeout_bars=p.get(
                        "combo_stale_timeout_bars", pos.combo_stale_timeout_bars
                    ),
                    combo_retrace_trigger=p.get(
                        "combo_retrace_trigger", pos.combo_retrace_trigger
                    ),
                    combo_retrace_exit_pct=p.get(
                        "combo_retrace_exit_pct", pos.combo_retrace_exit_pct
                    ),
                    combo_filter_wick_rejection=p.get(
                        "combo_filter_wick_rejection", pos.combo_filter_wick_rejection
                    ),
                    combo_filter_atr_regime=p.get(
                        "combo_filter_atr_regime", pos.combo_filter_atr_regime
                    ),
                    combo_filter_volume_confirm=p.get(
                        "combo_filter_volume_confirm", pos.combo_filter_volume_confirm
                    ),
                    combo_filter_body_quality=p.get(
                        "combo_filter_body_quality", pos.combo_filter_body_quality
                    ),
                    combo_filter_rsi_ob=p.get(
                        "combo_filter_rsi_ob", pos.combo_filter_rsi_ob
                    ),
                    combo_filter_rsi_os=p.get(
                        "combo_filter_rsi_os", pos.combo_filter_rsi_os
                    ),
                    combo_exit_vol_dryup=p.get(
                        "combo_exit_vol_dryup", pos.combo_exit_vol_dryup
                    ),
                    combo_exit_vol_dryup_ratio=p.get(
                        "combo_exit_vol_dryup_ratio", pos.combo_exit_vol_dryup_ratio
                    ),
                    combo_exit_mom_fade=p.get(
                        "combo_exit_mom_fade", pos.combo_exit_mom_fade
                    ),
                )
                self.position_manager.update_position(enriched)
                logger.info(
                    f"Position enriched from state file: entry_atr={enriched.entry_atr:.4f}, "
                    f"bars={enriched.bars_in_trade}, trail_act={enriched.combo_trail_activation}"
                )
            else:
                # Dry-run mode (or live with no exchange position): full restore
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
                    combo_trail_activation=p.get("combo_trail_activation"),
                    combo_trail_step=p.get("combo_trail_step"),
                    combo_max_bars=p.get("combo_max_bars"),
                    combo_cooldown=p.get("combo_cooldown"),
                    combo_partial_close_pct=p.get("combo_partial_close_pct"),
                    combo_partial_size=p.get("combo_partial_size"),
                    combo_stale_min_profit=p.get("combo_stale_min_profit"),
                    combo_stale_timeout_bars=p.get("combo_stale_timeout_bars"),
                    combo_retrace_trigger=p.get("combo_retrace_trigger"),
                    combo_retrace_exit_pct=p.get("combo_retrace_exit_pct"),
                    combo_filter_wick_rejection=p.get("combo_filter_wick_rejection"),
                    combo_filter_atr_regime=p.get("combo_filter_atr_regime"),
                    combo_filter_volume_confirm=p.get("combo_filter_volume_confirm"),
                    combo_filter_body_quality=p.get("combo_filter_body_quality"),
                    combo_filter_rsi_ob=p.get("combo_filter_rsi_ob"),
                    combo_filter_rsi_os=p.get("combo_filter_rsi_os"),
                    combo_exit_vol_dryup=p.get("combo_exit_vol_dryup"),
                    combo_exit_vol_dryup_ratio=p.get("combo_exit_vol_dryup_ratio"),
                    combo_exit_mom_fade=p.get("combo_exit_mom_fade"),
                )
                self.position_manager.position = pos
                logger.info(
                    f"Position recovered from state file: {pos.side} @ {pos.entry_price}"
                )

            if "balance" in state and state["balance"] > 0:
                self.balance = state["balance"]

            # Don't delete state file — keep for next crash recovery
            # File is overwritten on each save anyway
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
        if self.telegram:
            await self.telegram.stop_polling()
        if hasattr(self, "_metrics_server"):
            await self._metrics_server.stop()
        self._notify("<b>BOT STOPPED</b>", critical=True)
        logger.info("Bot stopped (state saved)")

    # =========================================================================
    # TELEGRAM COMMANDS
    # =========================================================================
    def _cmd_stop(self):
        """Handle /stop command from Telegram."""
        self._paused = True
        logger.info("Bot PAUSED via Telegram /stop command")
        self._notify(
            "⏸️ <b>BOT PAUSED</b>\n"
            "Trading durdu. Mevcut pozisyonlar korunuyor.\n"
            "Devam etmek için /start gönderin.",
            critical=True,
        )

    def _cmd_start(self):
        """Handle /start command from Telegram."""
        self._paused = False
        logger.info("Bot RESUMED via Telegram /start command")
        self._notify(
            "▶️ <b>BOT RESUMED</b>\n"
            f"Trading devam ediyor.\n"
            f"Balance: ${self.balance:.2f}",
            critical=True,
        )

    def _cmd_status(self) -> str:
        """Handle /status command from Telegram. Returns status string."""
        pos = self.position_manager.position if self.position_manager else None
        pos_text = "Yok"
        if pos:
            curr = self.data_fetcher.get_last_price() if self.data_fetcher else 0
            pnl = (curr - pos.entry_price) / pos.entry_price * 100
            if pos.side == "sell":
                pnl = -pnl
            pos_text = (
                f"{pos.side.upper()} {pos.size} @ ${pos.entry_price:.2f}\n"
                f"PnL: {pnl:+.1f}% | Bar: {pos.bars_in_trade}"
            )

        paused = "⏸️ PAUSED" if self._paused else "▶️ ACTIVE"
        trades = self.stats.get("trades", 0)
        wins = self.stats.get("wins", 0)
        losses = self.stats.get("losses", 0)

        return (
            f"📊 <b>BOT STATUS</b>\n"
            f"{'─' * 24}\n"
            f"Status: {paused}\n"
            f"Balance: ${self.balance:.2f}\n"
            f"ATH: ${self.risk_engine.highest_balance:.2f}\n"
            f"{'─' * 24}\n"
            f"Position: {pos_text}\n"
            f"{'─' * 24}\n"
            f"Trades: {trades} ({wins}W/{losses}L)\n"
            f"Strategy: {self.config.strategy_mode}"
        )
