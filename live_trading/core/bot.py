# -*- coding: utf-8 -*-
"""
LiveTradingBot — main bot class (orchestrator).

Delegates entry logic to EntryEngine and exit logic to ExitEngine.
"""

from __future__ import annotations

import asyncio
import json
from typing import Optional
from pathlib import Path
from datetime import datetime, timedelta, timezone

import ccxt.pro as ccxt
import pandas as pd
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
from .decision_ledger import DecisionLedger
from .metrics import MetricsExporter
from .metrics_server import MetricsServer
from .symbols import normalize_binance_symbol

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
        self._last_cooldown_candle_time = None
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
        self.decision_ledger = DecisionLedger(self.runtime_dir)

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
                normalize_binance_symbol(self.config.symbol),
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
            event_callback=self._record_runtime_event,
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
            event_callback=self._record_runtime_event,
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
                    event_callback=self._record_runtime_event,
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
                        normalize_binance_symbol(sym),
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
                or normalize_binance_symbol(self.config.symbol)
            )
            symbol = normalize_binance_symbol(str(symbol))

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
            all_positions: list[dict] = []
            for sym, ctx in self.contexts.items():
                positions = await self.exchange.fetch_positions([sym])
                all_positions.extend(positions or [])

                open_pos = next(
                    (
                        p
                        for p in positions or []
                        if abs(float(p.get("contracts", 0) or 0)) > 0
                    ),
                    None,
                )
                open_orders = await self.exchange.fetch_open_orders(sym)

                if open_pos:
                    contracts = abs(float(open_pos.get("contracts", 0) or 0))
                    binance_side = str(open_pos.get("side", "")).lower()
                    side = "buy" if binance_side == "long" else "sell"
                    entry_price = float(open_pos.get("entryPrice", 0) or 0)

                    sl_id, tp_id = None, None
                    if side == "buy":
                        sl_price = entry_price * 0.95
                        tp_price = entry_price * 1.10
                    else:
                        sl_price = entry_price * 1.05
                        tp_price = entry_price * 0.90

                    for order in open_orders:
                        order_type = str(order.get("type", "")).lower()
                        if "stop" in order_type:
                            sl_id = order["id"]
                            sl_price = float(
                                order.get("stopPrice", sl_price) or sl_price
                            )
                        elif "take" in order_type or "limit" in order_type:
                            tp_id = order["id"]
                            tp_price = float(order.get("price", tp_price) or tp_price)

                    ctx.position_manager.position = Position(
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
                        f"[{sym}] Position synced | {side.upper()} {contracts} @ ${entry_price:.2f} | "
                        f"SL: ${sl_price:.2f} | TP: ${tp_price:.2f}"
                    )
                elif open_orders:
                    logger.warning(
                        f"[{sym}] Found {len(open_orders)} orphan orders, canceling..."
                    )
                    for order in open_orders:
                        try:
                            await self.exchange.cancel_order(order["id"], sym)
                            logger.info(
                                f"[{sym}] Cancelled orphan order: {order['id']}"
                            )
                        except Exception:
                            pass
                else:
                    logger.info(f"[{sym}] No existing position or orders")

            if self.risk_engine:
                self.risk_engine.replace_exposure_snapshot(
                    self._build_exposure_snapshot(all_positions)
                )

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
            all_positions: list[dict] = []
            for sym, ctx in self.contexts.items():
                internal_has_pos = ctx.position_manager.has_position()
                positions = await self.exchange.fetch_positions([sym])
                all_positions.extend(positions or [])
                exchange_has_pos = any(
                    abs(float(p.get("contracts", 0) or 0)) > 0 for p in positions or []
                )

                if internal_has_pos and not exchange_has_pos:
                    logger.warning(
                        f"[{sym}] EXCHANGE CLOSE DETECTED - Syncing internal state"
                    )
                    try:
                        open_orders = await self.exchange.fetch_open_orders(sym)
                        for order in open_orders:
                            try:
                                await self.exchange.cancel_order(order["id"], sym)
                                logger.info(
                                    f"[{sym}] Cancelled orphan order: {order['id']}"
                                )
                            except Exception:
                                pass
                    except Exception:
                        pass

                    pos = ctx.position_manager.position
                    if pos is not None:
                        try:
                            exit_price = (
                                await ctx.exit_engine._estimate_exchange_exit_price(pos)
                            )
                            await ctx.exit_engine.close_position_with_pnl(
                                pos,
                                exit_price,
                                "EXCHANGE_SYNC",
                                cancel_orders=False,
                            )
                            self.balance = ctx.exit_engine.balance
                        except Exception as e:
                            logger.error(
                                f"[{sym}] Exchange sync PnL recording failed: {e}"
                            )
                            ctx.position_manager.close_position()
                    else:
                        ctx.position_manager.close_position()

                    ctx.position_manager.last_trade_candle_time = None
                    self._last_balance_snapshot = self.balance
                    logger.info(f"[{sym}] Internal state synced with exchange")

            if self.risk_engine:
                self.risk_engine.replace_exposure_snapshot(
                    self._build_exposure_snapshot(all_positions)
                )

        except Exception as e:
            logger.debug(f"Sync check failed: {e}")

    async def _sync_balance(self):
        """Sync balance with exchange."""
        if self.exchange is None:
            return self.balance

        # Dry-run without API keys: keep synthetic balance for local testing.
        if self.config.dry_run and (not self.api_key or not self.api_secret):
            if self.balance <= 0:
                self.balance = 100.0
            self._propagate_balance(self.balance)
            return self.balance

        try:
            balance_data = await self.exchange.fetch_balance()
            bal = balance_data.get("USDT", {})
            free = float(bal.get("free", 0.0) or 0.0)
            used = float(bal.get("used", 0.0) or 0.0)
            self.balance = free + used
            self._propagate_balance(self.balance)
        except Exception as e:
            logger.debug(f"Balance sync error: {e}")
        return self.balance

    def _propagate_balance(self, balance: float) -> None:
        self.balance = float(balance)
        if self.exit_engine:
            self.exit_engine.balance = self.balance
        for ctx in self.contexts.values():
            ctx.exit_engine.balance = self.balance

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
                if self.config.use_websocket:
                    ws_triggered = await self._wait_for_any_candle_close(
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
                if is_new_candle and curr_time != self._last_cooldown_candle_time:
                    self.risk_engine.increment_cooldown_bar()
                    self._last_cooldown_candle_time = curr_time

                if bool(self.config.data_skew_guard_enabled):
                    skew_ok, skew_msg = ctx.data_fetcher.is_skew_safe(
                        max_bps=self.config.data_skew_max_bps,
                        max_age_seconds=self.config.data_skew_max_age_seconds,
                    )
                    if not skew_ok:
                        # Warn-only mode: keep processing but track telemetry.
                        self.stats["skew_blocks"] = (
                            int(self.stats.get("skew_blocks", 0)) + 1
                        )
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
                    self._record_signal_decision(
                        ctx,
                        curr_time,
                        analysis_df,
                        decision_state="warmup_wait",
                        message=f"{have}/{required_bars} closed bars",
                    )
                    ctx.signal_pending = False
                    return
                self.stats["signal_checks"] = (
                    int(self.stats.get("signal_checks", 0)) + 1
                )
                setup = ctx.signal_engine.analyze(analysis_df)
                try:
                    cvd_blocks = int(
                        getattr(
                            ctx.signal_engine.primary_strategy, "cvd_parity_blocks", 0
                        )
                    )
                    self.stats["cvd_parity_blocks"] = max(
                        int(self.stats.get("cvd_parity_blocks", 0)), cvd_blocks
                    )
                except Exception:
                    pass
                if setup:
                    self.stats["signals_generated"] = (
                        int(self.stats.get("signals_generated", 0)) + 1
                    )
                    logger.info(
                        f"📊 [{ctx.symbol}] Signal: {setup.signal.value.upper()} "
                        f"| Entry: {setup.entry_price:.2f} | SL: {setup.stop_loss:.2f} "
                        f"| TP: {setup.take_profit:.2f} | {setup.reason}"
                    )
                    can_trade, msg = self.risk_engine.can_trade(self.balance)
                    if can_trade:
                        self._record_signal_decision(
                            ctx,
                            curr_time,
                            analysis_df,
                            setup=setup,
                            decision_state="setup_ready",
                        )
                        self.balance = await ctx.entry_engine.execute_entry(
                            setup, curr_time, self.balance, self.stats
                        )
                        for other_ctx in self.contexts.values():
                            other_ctx.exit_engine.balance = self.balance
                        ctx.signal_pending = False
                    else:
                        self.stats["block_risk_guard"] = (
                            int(self.stats.get("block_risk_guard", 0)) + 1
                        )
                        logger.warning(f"[{ctx.symbol}] Risk blocked: {msg}")
                        self._record_signal_decision(
                            ctx,
                            curr_time,
                            analysis_df,
                            setup=setup,
                            decision_state="block_risk_guard",
                            message=msg,
                        )
                        ctx.signal_pending = False
                else:
                    self.stats["signal_none"] = (
                        int(self.stats.get("signal_none", 0)) + 1
                    )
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
                    self._record_signal_decision(
                        ctx,
                        curr_time,
                        analysis_df,
                        decision_state="signal_none",
                    )
                    ctx.signal_pending = False
            else:
                logger.debug(f"[{ctx.symbol}] Waiting for candle close...")

    async def _wait_for_any_candle_close(self, timeout: float) -> bool:
        fetchers = [
            ctx.data_fetcher
            for ctx in self.contexts.values()
            if ctx.data_fetcher and ctx.data_fetcher.has_recent_ws_data()
        ]
        if not fetchers:
            await asyncio.sleep(timeout)
            return False

        tasks = [
            asyncio.create_task(fetcher.wait_for_candle_close(timeout))
            for fetcher in fetchers
        ]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        triggered = False
        try:
            for task in done:
                try:
                    triggered = bool(task.result()) or triggered
                except Exception:
                    continue
        finally:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        return triggered

    def _record_runtime_event(self, event_type: str, payload: dict) -> None:
        try:
            self.decision_ledger.append(event_type, payload)
        except Exception as e:
            logger.debug(f"Decision ledger write failed: {e}")

    def _record_signal_decision(
        self,
        ctx: SymbolContext,
        candle_time,
        analysis_df,
        setup=None,
        decision_state: str = "signal_none",
        message: str = "",
    ) -> None:
        status = ctx.data_fetcher.get_status() if ctx.data_fetcher else {}
        setup_payload = None
        if setup is not None:
            setup_payload = {
                "signal": setup.signal.value,
                "entry_price": round(float(setup.entry_price), 6),
                "stop_loss": round(float(setup.stop_loss), 6),
                "take_profit": round(float(setup.take_profit), 6),
                "atr": round(float(setup.atr), 6),
                "confidence": round(float(setup.confidence), 6),
                "reason": setup.reason,
                "metadata": dict(setup.metadata or {}),
            }
        replay_snapshot = self._write_replay_snapshot(
            ctx.symbol, candle_time, analysis_df
        )

        payload = {
            "symbol": ctx.symbol,
            "candle_time": candle_time,
            "decision_state": decision_state,
            "message": message,
            "strategy_rules_path": self.config.strategy_rules_path,
            "analysis_bars": int(len(analysis_df)) if analysis_df is not None else 0,
            "market_data": {
                "last_price": status.get("last_price"),
                "ws_recent": status.get("ws_recent"),
                "raw_klines_ok": status.get("raw_klines_ok"),
                "analysis_candle_count": status.get("analysis_candle_count"),
                "data_source": status.get("data_source"),
            },
            "setup": setup_payload,
            "replay_snapshot": replay_snapshot,
            "primary_decision": getattr(
                ctx.signal_engine, "last_primary_decision", None
            ),
            "shadow_decision": getattr(ctx.signal_engine, "last_shadow_decision", None),
            "shadow": getattr(ctx.signal_engine, "last_shadow_report", {}),
        }
        self._record_runtime_event("signal_decision", payload)

    def _write_replay_snapshot(
        self, symbol: str, candle_time, analysis_df
    ) -> str | None:
        if analysis_df is None or len(analysis_df) == 0:
            return None
        try:
            snapshot_dir = self.runtime_dir / "replay_snapshots"
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            ts = pd.Timestamp(candle_time).strftime("%Y%m%dT%H%M%SZ")
            safe_symbol = normalize_binance_symbol(symbol)
            path = snapshot_dir / f"{safe_symbol}_{ts}.json"
            cols = [
                c
                for c in ["open", "high", "low", "close", "volume", "taker_buy_volume"]
                if c in analysis_df.columns
            ]
            df_tail = analysis_df[cols].tail(220).copy()
            payload = {
                "symbol": symbol,
                "candle_time": pd.Timestamp(candle_time).isoformat(),
                "columns": cols,
                "rows": [
                    {
                        "timestamp": pd.Timestamp(idx).isoformat(),
                        **{
                            col: (None if pd.isna(row[col]) else float(row[col]))
                            for col in cols
                        },
                    }
                    for idx, row in df_tail.iterrows()
                ],
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            return str(path.relative_to(self.runtime_dir).as_posix())
        except Exception as e:
            logger.debug(f"Replay snapshot write failed: {e}")
            return None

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
        last_refresh = ctx.last_rest_refresh or self._last_rest_refresh
        needs_rest = (
            ctx.data_fetcher.candles is None
            or not ws_recent
            or (now - last_refresh).total_seconds() >= self.config.rest_refresh_seconds
        )

        if not needs_rest:
            return

        limit = max(200, int(self.config.candle_fetch_limit))
        if ctx.data_fetcher.candles is None:
            await ctx.data_fetcher.fetch_candles(limit)
        else:
            await ctx.data_fetcher.fetch_candles_incremental(limit)
        ctx.last_rest_refresh = now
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
            if any(
                ctx.position_manager.has_position() for ctx in self.contexts.values()
            ):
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

            for ctx in self.contexts.values():
                ctx.data_fetcher.exchange = self.exchange
                ctx.entry_engine.exchange = self.exchange
                ctx.exit_engine.exchange = self.exchange
                ctx.entry_engine.order_executor.exchange = self.exchange
                ctx.exit_engine.order_executor.exchange = self.exchange

            # Refresh websocket connection on new exchange object
            for ctx in self.contexts.values():
                await ctx.data_fetcher.stop_websocket()
                await ctx.data_fetcher.start_websocket()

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

    @staticmethod
    def _position_to_state(pos: Position) -> dict:
        from dataclasses import fields as dc_fields

        state: dict = {}
        for f in dc_fields(Position):
            value = getattr(pos, f.name)
            if isinstance(value, datetime):
                state[f.name] = value.isoformat()
            else:
                state[f.name] = value
        return state

    @staticmethod
    def _position_from_state(payload: dict) -> Position:
        data = dict(payload)
        data["entry_time"] = datetime.fromisoformat(data["entry_time"])
        if data.get("last_bar_time"):
            data["last_bar_time"] = datetime.fromisoformat(data["last_bar_time"])
        return Position(**data)

    @staticmethod
    def _merge_position_state(pos: Position, payload: dict) -> Position:
        from dataclasses import replace as _dc_replace

        updates = dict(payload)
        updates.pop("side", None)
        updates.pop("entry_price", None)
        updates.pop("size", None)
        updates.pop("stop_loss", None)
        updates.pop("take_profit", None)
        updates.pop("sl_order_id", None)
        updates.pop("tp_order_id", None)
        updates["entry_time"] = pos.entry_time
        if updates.get("last_bar_time"):
            updates["last_bar_time"] = datetime.fromisoformat(updates["last_bar_time"])
        return _dc_replace(pos, **updates)

    def _save_position_state(self):
        """Save current position and balance to disk for crash recovery."""
        import json

        try:
            # Persist loss streak pause state for crash recovery
            pause_until = getattr(self.risk_engine, "pause_until", None)
            state = {
                "balance": self.balance,
                "stats": self.stats,
                "positions": {},
                "pause_until": pause_until.isoformat() if pause_until else None,
                "consecutive_losses": getattr(
                    self.risk_engine, "consecutive_losses", 0
                ),
            }
            for sym, ctx in self.contexts.items():
                pos = ctx.position_manager.position
                if pos is not None:
                    state["positions"][sym] = self._position_to_state(pos)

            state["has_position"] = bool(state["positions"])
            if self.config.symbol in state["positions"]:
                state["position"] = state["positions"][self.config.symbol]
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

            payloads = state.get("positions") or {}
            if not payloads and state.get("has_position") and "position" in state:
                payloads = {self.config.symbol: state["position"]}

            if not payloads:
                self._POSITION_STATE_FILE.unlink(missing_ok=True)
                return
            for sym, payload in payloads.items():
                ctx = self.contexts.get(sym)
                if ctx is None:
                    continue
                if ctx.position_manager.has_position():
                    pos = ctx.position_manager.position
                    if pos is None:
                        continue
                    enriched = self._merge_position_state(pos, payload)
                    ctx.position_manager.update_position(enriched)
                    logger.info(
                        f"[{sym}] Position enriched from state file: "
                        f"entry_atr={enriched.entry_atr:.4f}, bars={enriched.bars_in_trade}"
                    )
                else:
                    pos = self._position_from_state(payload)
                    ctx.position_manager.position = pos
                    logger.info(
                        f"[{sym}] Position recovered from state file: {pos.side} @ {pos.entry_price}"
                    )

            if "balance" in state and state["balance"] > 0:
                self.balance = state["balance"]

            # Restore loss streak pause state
            if state.get("pause_until"):
                from datetime import datetime, timezone

                try:
                    pause_dt = datetime.fromisoformat(state["pause_until"])
                    if pause_dt.tzinfo is None:
                        pause_dt = pause_dt.replace(tzinfo=timezone.utc)
                    if pause_dt > datetime.now(timezone.utc):
                        self.risk_engine.pause_until = pause_dt
                        logger.info(f"Restored loss streak pause until {pause_dt}")
                except (ValueError, TypeError):
                    pass
            if state.get("consecutive_losses"):
                self.risk_engine.consecutive_losses = int(state["consecutive_losses"])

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
        for ctx in self.contexts.values():
            await ctx.data_fetcher.stop_websocket()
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
        open_positions = []
        for sym, ctx in self.contexts.items():
            pos = ctx.position_manager.position
            if not pos:
                continue
            curr = ctx.data_fetcher.get_last_price() if ctx.data_fetcher else 0
            pnl = (
                (curr - pos.entry_price) / pos.entry_price * 100
                if pos.entry_price
                else 0
            )
            if pos.side == "sell":
                pnl = -pnl
            open_positions.append(
                f"{sym}: {pos.side.upper()} {pos.size} @ ${pos.entry_price:.2f} | PnL {pnl:+.1f}% | Bar {pos.bars_in_trade}"
            )
        pos_text = "\n".join(open_positions) if open_positions else "Yok"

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
