# -*- coding: utf-8 -*-
"""
LiveTradingBot — main bot class (orchestrator).

Delegates entry logic to EntryEngine and exit logic to ExitEngine.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Optional
from pathlib import Path
from datetime import datetime, timedelta, timezone

import ccxt.pro as ccxt
import aiohttp
import pandas as pd
import traceback

from .config import BotConfig, logger
from .models import Position
from .signal_engine import SignalEngine
from .risk_engine import RiskEngine
from .order_executor import OrderExecutor
from .position import PositionManager, TradeHistoryManager
from .data_fetcher import DataFetcher
from .research_context import add_research_context
from .telegram import TelegramNotifier
from .entry_engine import EntryEngine
from .exit_engine import ExitEngine
from .decision_ledger import DecisionLedger
from .metrics import MetricsExporter
from .metrics_server import MetricsServer
from .symbols import normalize_binance_symbol
from .research_paper import ResearchPaperBroker
from .shadow_bundle import assert_shadow_unfrozen
from .durable_storage import atomic_json_write, load_json_recover
from .live_guard import (
    normalize_environment,
    validate_live_configuration,
    validate_exchange_clock,
    validate_market_contract,
)
from .safety import CircuitBreaker, ProcessLock, kill_switch_active

from .symbol_context import SymbolContext, create_symbol_context


class LiveTradingBot:
    """Production Live Trading Bot v5.

    ARCHITECTURE:
    - Bot places entry order + SL/TP orders on Binance
    - Binance executes SL/TP when price hits
    - Bot monitors position status via API
    - Production safety: Spread check, daily trade limit, cooldown, funding rate

    Strategy routing via SignalEngine → validated runtime profile/bundle.
    The retired ``strategies/active/active.json`` pointer is not a runtime
    source; bundle parameters flow through StrategyDecision metadata into
    Position fields.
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
        self.research_paper: Optional[ResearchPaperBroker] = None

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
        # Paper incubation needs positive proof that the runtime is alive, not
        # merely an old decision ledger that happens to exist on disk.
        self._last_runtime_heartbeat_event = datetime.now(timezone.utc) - timedelta(seconds=60)
        self._runtime_heartbeat_event_interval = 60
        self._last_heartbeat_file = datetime.now(timezone.utc) - timedelta(seconds=60)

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

        runtime_root = Path(__file__).parent.parent.parent / "logs" / "runtime"
        # The four-sleeve shadow run uses two independent timeframe processes.
        # Keep their paper state/decision ledgers separate so a 1H process
        # cannot overwrite a 5M process's pending fill or heartbeat.
        if bool(getattr(self.config, "research_paper_enabled", False)):
            # Never let 1H/5M processes or two bundle candidates share state.
            # The pre-v2 candidate-id check used an obsolete registry id and
            # silently collapsed both timeframe ledgers into the root runtime.
            bundle_path = str(getattr(self.config, "research_paper_bundle_path", "") or "")
            if bundle_path:
                safe_candidate = "".join(
                    char if char.isalnum() or char in {"-", "_"} else "_"
                    for char in str(getattr(self.config, "research_paper_candidate_id", "bundle"))
                ).strip("_") or "bundle"
                runtime_name = f"shadow_bundle_{safe_candidate}_{str(self.config.timeframe).lower()}"
            else:
                runtime_name = f"shadow_paper_{str(self.config.timeframe).lower()}"
            self.runtime_dir = runtime_root / runtime_name
        else:
            self.runtime_dir = runtime_root
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        # Telegram commands are polled by the 1H owner, but the pause state
        # must apply to both shadow workers.  Keep one durable control file in
        # the shared runtime root; each timeframe reads it before processing a
        # cycle.  Normal dry-run/live runtimes retain their in-process pause
        # semantics and do not create this file.
        self.shadow_control_file = (
            runtime_root / "shadow_control.json"
            if bool(getattr(self.config, "research_paper_enabled", False))
            else None
        )
        self._shared_shadow_paused = False
        self.position_state_file = self.runtime_dir / "position_state.json"
        self.heartbeat_file = self.runtime_dir / "heartbeat.json"
        self.process_lock = ProcessLock(self.runtime_dir / "live_bot.lock")
        self._owns_process_lock = False
        self._owns_runtime_store = False
        self._audit_failed = False
        self.circuit_breaker = CircuitBreaker(
            int(getattr(self.config, "live_circuit_breaker_errors", 5))
        )
        self._live_contract_audit: dict = {}
        self._last_safety_notice = ""
        self.decision_ledger = DecisionLedger(self.runtime_dir)

        # Trade History
        history_path = self.runtime_dir / "trade_history.json"
        self.trade_history = TradeHistoryManager(history_path)

        # Metrics exporter is scoped with the runtime directory so two local
        # shadow timeframe processes do not overwrite one another's snapshot.
        self.metrics = MetricsExporter(self.runtime_dir / "metrics.json")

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
    def _create_exchange(self):
        """Create a futures-only CCXT client with Windows/WARP-safe DNS.

        aiohttp prefers aiodns when installed, but pycares can fail to reach
        Windows DNS servers under WARP while the OS resolver remains healthy.
        ThreadedResolver delegates to the working OS resolver. Restricting
        market discovery to linear futures also avoids unrelated spot/inverse
        endpoints during startup.
        """
        connector = aiohttp.TCPConnector(
            resolver=aiohttp.ThreadedResolver(),
            enable_cleanup_closed=True,
        )
        session = aiohttp.ClientSession(connector=connector, trust_env=True)
        exchange = ccxt.binance(
            {
                "apiKey": self.api_key,
                "secret": self.api_secret,
                "enableRateLimit": True,
                "timeout": int(getattr(self.config, "exchange_timeout_ms", 60000)),
                "session": session,
                "aiohttp_trust_env": True,
                "options": {
                    "defaultType": "future",
                    "defaultSubType": "linear",
                    "fetchMarkets": {"types": ["linear"]},
                    "adjustForTimeDifference": True,
                    "recvWindow": 60000,
                    "fetchCurrencies": False,
                },
            }
        )
        # The session is supplied to CCXT, so mark it owned explicitly to make
        # exchange.close() release both REST and websocket resources.
        exchange.own_session = True
        exchange.tcp_connector = connector
        environment = normalize_environment(getattr(self.config, "exchange_environment", "paper"))
        if environment == "testnet":
            # CCXT switches all Binance futures REST URLs to testnet.  Do this
            # before load_markets so no mainnet discovery call is made.
            exchange.set_sandbox_mode(True)
            self.config.ws_url = "wss://stream.binancefuture.com/ws"
        elif environment == "paper":
            # Paper/shadow uses the public Binance market-data endpoints with
            # order execution disabled.  The live guard already rejects
            # non-dry-run paper configs; keeping this branch non-throwing is
            # what allows the local shadow process to restart and continue
            # reading/writing its durable paper ledger.
            if not bool(getattr(self.config, "dry_run", True)):
                raise RuntimeError("paper environment must use dry_run=True")
        return exchange

    async def _configure_account_mode(self) -> None:
        """Set and verify margin/position mode before the first live order."""

        symbol = normalize_binance_symbol(self.config.symbol)
        margin_mode = str(getattr(self.config, "margin_mode", "isolated")).lower()
        hedge_mode = bool(getattr(self.config, "hedge_mode", False))
        try:
            set_margin = getattr(self.exchange, "set_margin_mode", None)
            if callable(set_margin):
                await set_margin(margin_mode, symbol)
            else:
                raise RuntimeError("exchange adapter does not support set_margin_mode")

            set_position = getattr(self.exchange, "set_position_mode", None)
            if callable(set_position):
                await set_position(hedge_mode, symbol)
            else:
                raise RuntimeError("exchange adapter does not support set_position_mode")
            logger.info(
                "Account mode configured | symbol=%s margin=%s hedge=%s",
                symbol,
                margin_mode,
                hedge_mode,
            )
        except Exception as exc:
            raise RuntimeError(f"LIVE START BLOCKED: account mode could not be verified: {exc}") from exc

    def _assert_startup_data_ready(self) -> None:
        """Fail before enabling live entries when the candle cache is unsafe."""
        if self.config.dry_run or not bool(getattr(self.config, "live_require_data_ready", True)):
            return
        failures: list[str] = []
        required = int(getattr(self.config, "research_warmup_bars", 220))
        for symbol, ctx in self.contexts.items():
            status = ctx.data_fetcher.get_status()
            if not status.get("raw_klines_ok", False):
                failures.append(f"{symbol}:raw_klines_not_ready")
            if int(status.get("analysis_candle_count", 0) or 0) < required:
                failures.append(
                    f"{symbol}:warmup_{status.get('analysis_candle_count', 0)}/{required}"
                )
        if failures:
            raise RuntimeError("LIVE START BLOCKED: data readiness failed: " + ", ".join(failures))

    async def start(self):
        """Start the bot."""
        logger.info("Starting bot...")

        if bool(getattr(self.config, "research_paper_enabled", False)):
            # Direct library users must observe the same freeze as the CLI;
            # otherwise a stale registry can keep emitting shadow signals.
            assert_shadow_unfrozen()

        validate_live_configuration(
            self.config,
            api_key=self.api_key,
            api_secret=self.api_secret,
            telegram_token=getattr(self.telegram, "token", None),
            telegram_chat_id=getattr(self.telegram, "chat_id", None),
        )
        if not self.config.dry_run or bool(getattr(self.config, "research_paper_enabled", False)):
            self.process_lock.acquire()
            self._owns_process_lock = True

        # Initialize exchange
        self.exchange = self._create_exchange()

        logger.info("Loading markets...")
        await self.exchange.load_markets()

        if not self.config.dry_run and bool(getattr(self.config, "live_contract_validation", True)):
            self._live_contract_audit["market"] = validate_market_contract(
                self.exchange, self.config
            )
            self._live_contract_audit["clock"] = await validate_exchange_clock(
                self.exchange, self.config
            )
            logger.info(
                "Live contract verified | %s | clock_skew=%.3fs",
                self._live_contract_audit["market"].get("symbol"),
                self._live_contract_audit["clock"].get("skew_seconds", 0.0),
            )

        if not self.config.dry_run:
            await self._configure_account_mode()

        # Set leverage for primary symbol. Research/paper profiles may specify
        # per-symbol leverage; fall back to config.leverage for legacy modes.
        if not self.config.dry_run:
            try:
                leverage_map = getattr(self.config, "research_symbol_leverage", None) or {}
                primary_leverage = int(
                    leverage_map.get(normalize_binance_symbol(self.config.symbol), self.config.leverage)
                )
                await self.exchange.set_leverage(
                    primary_leverage,
                    normalize_binance_symbol(self.config.symbol),
                )
                logger.info(f"Leverage set to {primary_leverage}x")
            except Exception as e:
                raise RuntimeError(f"LIVE START BLOCKED: leverage setting failed: {e}") from e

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
        self.risk_engine = RiskEngine(
            self.config,
            state_file=self.runtime_dir / "risk_state.json",
        )
        self.risk_engine.set_exchange(self.exchange)
        if bool(getattr(self.config, "research_paper_enabled", False)):
            self.research_paper = ResearchPaperBroker(self.runtime_dir, self.risk_engine)
            # The SQLite owner lease is the durable counterpart to the file
            # lock.  It prevents a duplicate shadow worker from committing
            # lifecycle/checkpoint events even when the lock file was copied
            # or the process was started from another wrapper.
            self.research_paper.runtime_store.acquire_owner()
            self._owns_runtime_store = True
        if self.config.dry_run:
            self.risk_engine.replace_exposure_snapshot({})
        self.order_executor = OrderExecutor(
            self.exchange,
            self.config,
            audit_callback=self._record_runtime_event,
        )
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
            if (
                bool(getattr(self.config, "research_paper_enabled", False))
                and str(self.config.timeframe).lower() in {"5m", "1h"}
            ):
                # Prime the context before the first closed-bar decision.  A
                # missing refresh remains a visible safe block; it must never
                # turn into a synthetic/forward-filled OI value.
                await ctx.data_fetcher.refresh_open_interest(force=True)
            # Set leverage per symbol (primary already set above)
            if sym != self.config.symbol and not self.config.dry_run:
                try:
                    symbol_leverage = self.risk_engine.research_symbol_leverage(sym)
                    await self.exchange.set_leverage(
                        symbol_leverage,
                        normalize_binance_symbol(sym),
                    )
                    logger.info(f"Leverage set to {symbol_leverage}x for {sym}")
                except Exception as e:
                    raise RuntimeError(f"LIVE START BLOCKED: leverage setting for {sym} failed: {e}") from e

        self._assert_startup_data_ready()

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
        try:
            self.decision_ledger.store.set_health(
                "RUNNING",
                payload={
                    "dry_run": bool(self.config.dry_run),
                    "execution_profile_id": getattr(self.config, "execution_profile_id", None),
                    "bundle_path": getattr(self.config, "research_paper_bundle_path", None),
                },
            )
        except Exception as exc:
            self._audit_failed = True
            self.running = False
            raise RuntimeError("RUNTIME_HEALTH_COMMIT_FAILED") from exc

        # Start metrics HTTP server.  The local four-sleeve shadow run uses
        # one port per timeframe; legacy/live modes retain the original port.
        metrics_port = MetricsServer.DEFAULT_PORT
        # Every local research-paper process needs its own observability port.
        # Do not key this safety boundary off a historical candidate ID: the
        # active registry/bundle ID is intentionally versioned and changes as
        # candidates are rebuilt.  Without this check, two timeframe workers
        # both fall back to 8787 and the second worker fails closed before its
        # main loop starts.
        if bool(getattr(self.config, "research_paper_enabled", False)):
            timeframe = str(getattr(self.config, "timeframe", "1h")).lower().strip()
            metrics_port = {"1h": 8787, "5m": 8788}.get(
                timeframe, MetricsServer.DEFAULT_PORT
            )
        self._metrics_server = MetricsServer(
            port=metrics_port,
            host=str(getattr(self.config, "metrics_host", "127.0.0.1")),
            metrics_path=self.runtime_dir / "metrics.json",
        )
        metrics_ready = await self._metrics_server.start()
        if not metrics_ready:
            self.circuit_breaker.record_error("observability_bind_failed")
            self._paused = True
            if not self.config.dry_run or bool(getattr(self.config, "research_paper_enabled", False)):
                raise RuntimeError("OBSERVABILITY_DEGRADED: metrics server could not bind")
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

        if self.research_paper is not None and self.telegram:
            paper = self.research_paper.dashboard_summary()
            portfolio = paper.get("portfolio") or {}
            open_position = paper.get("open")
            status = paper.get("reconciliation_status") or paper.get("open_status")
            self._notify(
                "<b>SHADOW PAPER STATUS</b>\n"
                f"Closed: {portfolio.get('closed_trades', 0)} | W/L: {portfolio.get('wins', 0)}/{portfolio.get('losses', 0)}\n"
                f"Realized: {float(portfolio.get('realized_pnl_pct', 0.0) or 0.0):+.3f}% ({float(portfolio.get('realized_pnl_usdt', 0.0) or 0.0):+.4f} USDT)\n"
                f"Unrealized: {portfolio.get('unrealized_pnl_pct') if portfolio.get('unrealized_pnl_pct') is not None else 'n/a'}\n"
                f"Open: {(open_position or {}).get('symbol', 'none')} {(open_position or {}).get('side', '')}\n"
                f"Status: {status or portfolio.get('mark_status', 'FLAT')}"
            )

        # Start Telegram command polling
        if self.telegram and bool(getattr(self.config, "telegram_polling_enabled", True)):
            await self.telegram.start_polling()

        await self._main_loop()

    # =========================================================================
    # SYNC
    # =========================================================================
    @staticmethod
    def _exchange_contracts(position: dict) -> float:
        try:
            contracts = abs(float(position.get("contracts", 0.0) or 0.0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError("exchange position contracts are invalid") from exc
        if not math.isfinite(contracts):
            raise RuntimeError("exchange position contracts are non-finite")
        return contracts

    def _build_exposure_snapshot(
        self, positions: list[dict]
    ) -> dict[str, dict[str, float]]:
        """Convert exchange positions into notional exposure snapshot."""
        snapshot: dict[str, dict[str, float]] = {}
        for p in positions or []:
            contracts = self._exchange_contracts(p)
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
            if not math.isfinite(entry_price) or not math.isfinite(mark_price):
                raise RuntimeError(f"exchange position price is non-finite for {symbol}")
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
                        if self._exchange_contracts(p) > 0
                    ),
                    None,
                )
                open_orders = await self.exchange.fetch_open_orders(sym)

                if open_pos:
                    contracts = self._exchange_contracts(open_pos)
                    binance_side = str(open_pos.get("side", "")).lower()
                    side = "buy" if binance_side == "long" else "sell"
                    entry_price = float(open_pos.get("entryPrice", 0) or 0)
                    if not math.isfinite(entry_price) or entry_price <= 0:
                        raise RuntimeError(f"invalid exchange entry price for {sym}")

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

                    if sl_id is None:
                        # An exchange position without an active protective
                        # stop must never enter the normal loop.  Continuing
                        # with a synthetic 5% fallback hid canceled/missing
                        # SLs until the next periodic health check.
                        self._paused = True
                        raise RuntimeError(
                            f"POSITION_RECONCILIATION_REQUIRED: {sym} open position has no active stop-loss"
                        )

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
                        except Exception as exc:
                            raise RuntimeError(
                                f"POSITION_RECONCILIATION_REQUIRED: orphan order cancel failed for {sym}/{order.get('id')}: {exc}"
                            ) from exc
                else:
                    logger.info(f"[{sym}] No existing position or orders")

            if self.risk_engine:
                self.risk_engine.replace_exposure_snapshot(
                    self._build_exposure_snapshot(all_positions)
                )

        except Exception as e:
            logger.error(f"Position sync failed: {e}")
            self._paused = True
            self._audit_failed = True
            if not self.config.dry_run:
                raise RuntimeError(f"POSITION_RECONCILIATION_REQUIRED: {e}") from e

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
                    self._exchange_contracts(p) > 0 for p in positions or []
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
                            except Exception as exc:
                                raise RuntimeError(
                                    f"POSITION_RECONCILIATION_REQUIRED: orphan order cancel failed for {sym}/{order.get('id')}: {exc}"
                                ) from exc
                    except Exception as exc:
                        raise RuntimeError(
                            f"POSITION_RECONCILIATION_REQUIRED: orphan order reconciliation failed for {sym}: {exc}"
                        ) from exc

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
                            raise RuntimeError(
                                f"POSITION_RECONCILIATION_REQUIRED: exchange sync PnL recording failed for {sym}: {e}"
                            ) from e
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
            self._paused = True
            self._audit_failed = True
            raise RuntimeError(f"POSITION_RECONCILIATION_REQUIRED: {e}") from e

    async def _sync_balance(self):
        """Sync balance with exchange."""
        if self.exchange is None:
            return self.balance

        # Dry-run must never make private account calls, even if .env contains
        # keys. Keep a synthetic balance for deterministic paper operation.
        if self.config.dry_run:
            if self.balance <= 0:
                self.balance = 100.0
            self._propagate_balance(self.balance)
            return self.balance

        try:
            balance_data = await self.exchange.fetch_balance()
            bal = balance_data.get("USDT", {})
            free = float(bal.get("free", 0.0) or 0.0)
            used = float(bal.get("used", 0.0) or 0.0)
            if (
                not math.isfinite(free)
                or not math.isfinite(used)
                or free < 0
                or used < 0
                or free + used <= 0
            ):
                raise RuntimeError("exchange balance is invalid")
            self.balance = free + used
            self._propagate_balance(self.balance)
        except Exception as e:
            logger.debug(f"Balance sync error: {e}")
            self._paused = True
            self._audit_failed = True
            raise RuntimeError(f"BALANCE_RECONCILIATION_REQUIRED: {e}") from e
        return self.balance

    def _propagate_balance(self, balance: float) -> None:
        balance = float(balance)
        if not math.isfinite(balance) or balance <= 0:
            raise RuntimeError("refusing invalid balance propagation")
        self.balance = balance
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
        if self.research_paper is not None and self._owns_runtime_store:
            try:
                # Keep the SQLite owner lease alive independently of the JSON
                # heartbeat.  Losing ownership means another worker may be
                # committing the same lifecycle; fail closed immediately.
                self.research_paper.runtime_store.heartbeat_owner()
            except Exception as exc:
                self._audit_failed = True
                self.running = False
                logger.critical("Durable runtime owner lease lost: %s", exc)
                try:
                    self.research_paper.runtime_store.set_health(
                        "SAFETY_HALT",
                        str(exc),
                        {"reason": "runtime_owner_lease_lost"},
                    )
                except Exception:
                    pass
                raise
        if (now - self._last_heartbeat_file).total_seconds() >= 60:
            self._last_heartbeat_file = now
            try:
                import os
                context_status = {
                    symbol: context.data_fetcher.get_status()
                    for symbol, context in self.contexts.items()
                }
                payload = {
                    "status": "running" if self.running else "starting",
                    "updated_at": now.isoformat(),
                    "pid": os.getpid(),
                    "dry_run": bool(self.config.dry_run),
                    "environment": str(getattr(self.config, "exchange_environment", "paper")),
                    "strategy": str(getattr(self.config, "strategy_mode", "no_trade")),
                    "kill_switch": kill_switch_active(getattr(self.config, "live_kill_switch_path", "config/live_kill_switch")),
                    "circuit_breaker": self.circuit_breaker.as_dict(),
                    "data_status": context_status,
                }
                tmp = self.heartbeat_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                tmp.replace(self.heartbeat_file)
            except Exception as exc:
                logger.warning("Heartbeat file write failed: %s", exc)
        if (
            bool(getattr(self.config, "research_paper_enabled", False))
            and (now - self._last_runtime_heartbeat_event).total_seconds()
            >= self._runtime_heartbeat_event_interval
        ):
            self._last_runtime_heartbeat_event = now
            context_status = {
                symbol: context.data_fetcher.get_status()
                for symbol, context in self.contexts.items()
            }
            self._record_runtime_event(
                "research_paper_runtime_heartbeat",
                {
                    "symbols": sorted(self.contexts),
                    "data_status": context_status,
                    "paper_enabled": True,
                    "live_execution_enabled": bool(
                        getattr(self.config, "research_live_execution_enabled", False)
                    ),
                },
            )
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
            paper_state=(
                self.research_paper.dashboard_summary()
                if self.research_paper is not None
                else None
            ),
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
                self._sync_shared_shadow_pause()
                # Check Telegram pause
                if self._paused or self._shared_shadow_paused:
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
                cycle_ok = True
                for sym, ctx in self.contexts.items():
                    try:
                        await self._process_symbol(ctx)
                    except Exception as e:
                        cycle_ok = False
                        ctx.consecutive_errors += 1
                        self.circuit_breaker.record_error(f"{sym}: {e}")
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

                if cycle_ok:
                    self.circuit_breaker.record_success()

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
                self.circuit_breaker.record_error(f"main_loop: {e}")
                logger.error(
                    f"Main loop error ({self._consecutive_errors}x): {e}\n"
                    f"{traceback.format_exc()}"
                )

                if self._audit_failed:
                    self.running = False
                    try:
                        self.decision_ledger.store.set_health("SAFETY_HALT", str(e), {"audit_failed": True})
                    except Exception:
                        pass
                    logger.critical("Runtime stopped fail-closed after durable/audit failure")
                    break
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

        # Restore the candle checkpoint before deciding whether this is a new
        # candle.  This prevents a restart from duplicating the latest signal
        # event when that candle was already durably processed before shutdown.
        if self.research_paper is not None and ctx.last_candle_time is None:
            processed = self.research_paper.last_processed_candle(ctx.symbol)
            if processed:
                try:
                    if pd.Timestamp(processed) >= pd.Timestamp(curr_time):
                        ctx.last_candle_time = curr_time
                except (TypeError, ValueError):
                    pass
            elif self.research_paper.state.get("pending") or self.research_paper.state.get("open"):
                # Legacy state files have no checkpoint.  The pending/open
                # timestamp is a safe anchor for lifecycle catch-up.
                anchor = (self.research_paper.state.get("pending") or self.research_paper.state.get("open") or {}).get("signal_time") or (self.research_paper.state.get("open") or {}).get("entry_time")
                if anchor:
                    self.research_paper.bootstrap_checkpoint(ctx.symbol, anchor)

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
            if not self.config.dry_run:
                kill_path = getattr(self.config, "live_kill_switch_path", "config/live_kill_switch")
                safety_reason = None
                if kill_switch_active(kill_path):
                    safety_reason = f"kill_switch:{kill_path}"
                elif self.circuit_breaker.tripped:
                    safety_reason = f"circuit_breaker:{self.circuit_breaker.reason}"
                if safety_reason:
                    if safety_reason != self._last_safety_notice:
                        self._last_safety_notice = safety_reason
                        logger.critical("[%s] New entries blocked: %s", ctx.symbol, safety_reason)
                        self._record_runtime_event(
                            "live_safety_halt",
                            {"symbol": ctx.symbol, "reason": safety_reason},
                        )
                    ctx.signal_pending = False
                    return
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
                        self.stats["skew_blocks"] = (
                            int(self.stats.get("skew_blocks", 0)) + 1
                        )
                        logger.warning(
                            f"[{ctx.symbol}] Data skew detected: {skew_msg}"
                        )
                        if not self.config.dry_run and bool(
                            getattr(self.config, "live_require_data_ready", True)
                        ):
                            self._record_signal_decision(
                                ctx,
                                curr_time,
                                None,
                                decision_state="data_not_ready",
                                message=skew_msg,
                            )
                            ctx.signal_pending = False
                            return

                if not self.config.dry_run and bool(
                    getattr(self.config, "live_require_data_ready", True)
                ):
                    data_status = ctx.data_fetcher.get_status()
                    stale_reasons = []
                    if not data_status.get("raw_klines_ok", False):
                        stale_reasons.append("raw_klines_not_ready")
                    if bool(getattr(self.config, "use_websocket", True)) and not data_status.get(
                        "ws_recent", False
                    ):
                        stale_reasons.append("websocket_stale")
                    if stale_reasons:
                        message = ",".join(stale_reasons)
                        self.stats["data_ready_blocks"] = int(
                            self.stats.get("data_ready_blocks", 0)
                        ) + 1
                        logger.warning(f"[{ctx.symbol}] Live readiness blocked: {message}")
                        self._record_signal_decision(
                            ctx,
                            curr_time,
                            None,
                            decision_state="data_not_ready",
                            message=message,
                        )
                        ctx.signal_pending = False
                        return

                if bool(getattr(self.config, "research_paper_enabled", False)):
                    required_bars = int(getattr(self.config, "research_warmup_bars", 220))
                else:
                    # Binance's request cap includes the currently open bar,
                    # so a closed-only gate can require at most limit - 1.
                    required_bars = max(200, int(self.config.candle_fetch_limit) - 1)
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
                if bool(getattr(self.config, "research_paper_enabled", False)):
                    try:
                        analysis_df = add_research_context(
                            analysis_df,
                            ctx.symbol,
                            timeframe=ctx.data_fetcher.config.timeframe,
                            runtime_flow_context=ctx.data_fetcher.get_research_flow_context(),
                            runtime_open_interest=ctx.data_fetcher.get_research_open_interest_context(),
                        )
                    except Exception as e:
                        self._record_runtime_event(
                            "research_context_enrichment_error",
                            {"symbol": ctx.symbol, "message": str(e)},
                        )
                    if self.research_paper is not None and not ctx.paper_recovery_done:
                        try:
                            checkpoint_before = self.research_paper.last_processed_candle(ctx.symbol)
                            history_window_start = pd.Timestamp(analysis_df.index[0]).isoformat()
                            history_gap = False
                            if checkpoint_before:
                                try:
                                    history_gap = pd.Timestamp(checkpoint_before) < pd.Timestamp(analysis_df.index[0])
                                except (TypeError, ValueError):
                                    history_gap = True
                            # The REST window is intentionally bounded.  If a
                            # restart puts the durable checkpoint before that
                            # window, recover the missing prefix from the
                            # durable closed-candle archive before deciding
                            # that recovery is incomplete.  Keep this frame
                            # separate from the normal signal frame: archived
                            # rows are lifecycle replay input, not a new live
                            # signal-analysis window.
                            recovery_df = analysis_df
                            if history_gap:
                                try:
                                    archived_df = await asyncio.to_thread(
                                        ctx.data_fetcher.load_closed_candle_archive,
                                        since=checkpoint_before,
                                    )
                                except Exception as archive_error:
                                    archived_df = pd.DataFrame()
                                    logger.warning(
                                        "[%s] Closed-candle archive recovery failed: %s",
                                        ctx.symbol,
                                        archive_error,
                                    )
                                if archived_df is not None and not archived_df.empty:
                                    recovery_df = pd.concat(
                                        [archived_df, analysis_df], axis=0, sort=False
                                    )
                                    recovery_df = recovery_df[
                                        ~recovery_df.index.duplicated(keep="last")
                                    ].sort_index()
                                    archived_continuity = self.research_paper.validate_recovery_window(
                                        ctx.symbol,
                                        recovery_df,
                                        include_last=False,
                                    )
                                    if archived_continuity.get("ok"):
                                        history_gap = False
                                        history_window_start = pd.Timestamp(
                                            recovery_df.index[0]
                                        ).isoformat()
                                    else:
                                        recovery_df = analysis_df
                                # The REST window no longer contains the
                                # checkpoint's expected next candle.  Never
                                # replay a later prefix and call it complete:
                                # that would silently omit bars and make
                                # backtest/shadow parity non-comparable.
                                if history_gap:
                                    expected_next = None
                                    if checkpoint_before:
                                        expected_next = (
                                            pd.Timestamp(checkpoint_before)
                                            + ctx.data_fetcher._timeframe_delta()
                                        ).isoformat()
                                    self.research_paper.state["recovery_status"] = "INCOMPLETE_RECOVERY"
                                    self.research_paper.runtime_store.set_checkpoint(
                                        ctx.symbol,
                                        last_processed_candle=checkpoint_before,
                                        expected_next_candle=expected_next,
                                        status="INCOMPLETE_RECOVERY",
                                        payload={
                                            "reason": "candle_history_window_gap",
                                            "history_window_start": history_window_start,
                                        },
                                        lifecycle_key=getattr(
                                            self.research_paper, "_active_lifecycle_key", None
                                        ),
                                    )
                                    self.research_paper._save()
                                    self._record_runtime_event(
                                        "research_paper_recovery",
                                        {
                                            "symbol": ctx.symbol,
                                            "bars_replayed": 0,
                                            "from_candle": None,
                                            "to_candle": None,
                                            "checkpoint_before": checkpoint_before,
                                            "history_window_start": history_window_start,
                                            "history_gap": True,
                                            "status": "INCOMPLETE_RECOVERY",
                                            "expected_next_candle": expected_next,
                                        },
                                    )
                                    # Keep paper_recovery_done=False so the next
                                    # cycle retries after a durable candle archive
                                    # is restored.  No signal analysis may proceed
                                    # against a discontinuous recovery window.
                                    ctx.signal_pending = False
                                    return
                            continuity = self.research_paper.validate_recovery_window(
                                ctx.symbol,
                                recovery_df,
                                include_last=False,
                            )
                            if not continuity.get("ok"):
                                # A gap in the middle of the available REST
                                # window is just as unsafe as a gap before the
                                # window.  Do not advance the checkpoint or
                                # generate a signal until the archive is
                                # contiguous.
                                expected_next = continuity.get("expected_next_candle")
                                self.research_paper.state["recovery_status"] = "INCOMPLETE_RECOVERY"
                                self.research_paper.runtime_store.set_checkpoint(
                                    ctx.symbol,
                                    last_processed_candle=checkpoint_before,
                                    expected_next_candle=expected_next,
                                    status="INCOMPLETE_RECOVERY",
                                    payload={
                                        "reason": continuity.get("reason", "candle_gap"),
                                        "first_available_candle": continuity.get("first_available_candle"),
                                    },
                                    lifecycle_key=getattr(
                                        self.research_paper, "_active_lifecycle_key", None
                                    ),
                                )
                                self.research_paper._save()
                                self._record_runtime_event(
                                    "research_paper_recovery",
                                    {
                                        "symbol": ctx.symbol,
                                        "bars_replayed": 0,
                                        "checkpoint_before": checkpoint_before,
                                        "history_gap": True,
                                        "status": "INCOMPLETE_RECOVERY",
                                        **continuity,
                                    },
                                )
                                ctx.signal_pending = False
                                return
                            # Recovery must advance the paper lifecycle, not
                            # merely replay signal diagnostics.  catch_up()
                            # feeds every missed closed candle through the
                            # durable broker state machine and commits the
                            # checkpoint only after a contiguous replay.
                            recovery_events = self.research_paper.catch_up(
                                ctx.symbol,
                                recovery_df,
                                include_last=False,
                            )
                            for event in recovery_events:
                                event_type = str(event.pop("event_type", "runtime_event"))
                                self._record_runtime_event(event_type, event)
                                self._notify_research_paper_event(event_type, event)
                            ctx.paper_recovery_done = True
                        except Exception as e:
                            self._record_runtime_event(
                                "research_paper_recovery_error",
                                {"symbol": ctx.symbol, "message": str(e)},
                            )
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
            self._audit_failed = True
            self._paused = True
            self.circuit_breaker.record_error(f"audit_write_failed:{event_type}:{e}")
            logger.critical("AUDIT WRITE FAILED; runtime paused: %s", e)
            raise RuntimeError(f"AUDIT_WRITE_FAILED:{event_type}") from e

    def _record_signal_decision(
        self,
        ctx: SymbolContext,
        candle_time,
        analysis_df,
        setup=None,
        decision_state: str = "signal_none",
        message: str = "",
    ) -> None:
        # ``curr_time`` comes from the raw kline cache and normally points at
        # the newly opened candle.  Signal analysis, however, is explicitly
        # closed-only, so its last row is the actual signal candle N.  Passing
        # the raw clock into the paper broker delayed N->N+1 entries by one
        # additional bar (N->N+2).  Keep both timestamps, but key decisions,
        # replay evidence and paper lifecycle to the analyzed closed candle.
        analyzed_candle_time = candle_time
        if analysis_df is not None and len(analysis_df):
            analyzed_candle_time = analysis_df.index[-1]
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
        shadow_decisions_payload = getattr(
            ctx.signal_engine, "last_shadow_decisions", {}
        )
        shadow_report = getattr(ctx.signal_engine, "last_shadow_report", {})
        decision_values = (
            shadow_decisions_payload.values()
            if isinstance(shadow_decisions_payload, dict)
            else ()
        )
        has_shadow_signal = any(
            str((item or {}).get("signal") or "").upper() in {"LONG", "SHORT"}
            for item in decision_values
            if isinstance(item, dict)
        )
        capture_full_replay = bool(
            setup is not None
            or has_shadow_signal
            or (isinstance(shadow_report, dict) and shadow_report.get("diverged"))
        )
        input_hash = self._analysis_input_hash(analysis_df)
        replay_snapshot = (
            self._write_replay_snapshot(ctx.symbol, analyzed_candle_time, analysis_df)
            if capture_full_replay
            else None
        )

        payload = {
            "symbol": ctx.symbol,
            "candle_time": analyzed_candle_time,
            "runtime_clock_candle_time": candle_time,
            "decision_state": decision_state,
            "message": message,
            "strategy_rules_path": self.config.strategy_rules_path,
            "analysis_bars": int(len(analysis_df)) if analysis_df is not None else 0,
            "input_hash": input_hash,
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
            "shadow_decisions": shadow_decisions_payload,
            "shadow": shadow_report,
        }
        self._record_runtime_event("signal_decision", payload)
        if self.research_paper is not None:
            try:
                shadow_decisions = payload.get("shadow_decisions")
                if isinstance(shadow_decisions, dict):
                    # SignalEngine keeps a component-keyed map for dashboard
                    # readability; the broker consumes the complete decision
                    # sequence so every sleeve gets its own lifecycle.
                    shadow_decisions = list(shadow_decisions.values())
                if str(getattr(self.config,"ml_shadow_strategy","")) == "three_reference_shadow":
                    from .reference_batch import ReferenceBatchBuffer
                    if not hasattr(self,"_reference_batch_buffer"):
                        self._reference_batch_buffer=ReferenceBatchBuffer(self.research_paper)
                    paper_events=self._reference_batch_buffer.push(
                        symbol=ctx.symbol,candle_time=analyzed_candle_time,analysis_df=analysis_df,
                        shadow_decision=shadow_decisions or payload.get("shadow_decision"))
                else:
                    paper_events = self.research_paper.process(
                        ctx.symbol,
                        analyzed_candle_time,
                        analysis_df,
                        shadow_decisions
                        or payload.get("shadow_decision"),
                    )
                for event in paper_events:
                    event_type = str(event.pop("event_type", "runtime_event"))
                    self._record_runtime_event(event_type, event)
                    self._notify_research_paper_event(event_type, event)
            except Exception as e:
                # The paper boundary is observation-only, but its state,
                # freeze manifest and audit ledger are still safety-critical.
                # Continuing the loop after a broker exception would make the
                # worker appear healthy while lifecycle/parity data is
                # incomplete.  Persist a reconciliation marker and stop the
                # worker; systemd can restart it after the cause is repaired.
                self._paused = True
                self.running = False
                self.circuit_breaker.record_error(f"research_paper_error:{e}")
                try:
                    self.research_paper.state["recovery_status"] = "RUNTIME_ERROR"
                    self.research_paper.state["reconciliation_status"] = "RECONCILIATION_REQUIRED"
                    self.research_paper._save()
                except Exception as state_error:
                    logger.critical("RESEARCH PAPER STATE SAVE FAILED DURING HALT: %s", state_error)
                try:
                    self._record_runtime_event(
                        "research_paper_safety_halt",
                        {"symbol": ctx.symbol, "message": str(e), "status": "RECONCILIATION_REQUIRED"},
                    )
                except Exception as audit_error:
                    logger.critical("RESEARCH PAPER SAFETY-HALT AUDIT FAILED: %s", audit_error)
                return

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
            cols = [str(c) for c in analysis_df.columns]
            df_tail = analysis_df[cols].tail(220).copy()
            def _json_value(value):
                if pd.isna(value):
                    return None
                if isinstance(value, (bool, int, float, str)):
                    return value
                if hasattr(value, "item"):
                    try:
                        return value.item()
                    except Exception:
                        pass
                return str(value)
            payload = {
                "symbol": symbol,
                "candle_time": pd.Timestamp(candle_time).isoformat(),
                "columns": cols,
                "input_hash": self._analysis_input_hash(df_tail),
                "rows": [
                    {
                        "timestamp": pd.Timestamp(idx).isoformat(),
                        **{col: _json_value(row[col]) for col in cols},
                    }
                    for idx, row in df_tail.iterrows()
                ],
            }
            # Context such as OI/flow can finalize after the candle close.  A
            # restart may therefore legitimately observe a second immutable
            # input version for the same symbol+candle.  Version both the
            # artifact and SQLite identity by the input hash; lifecycle/event
            # idempotency remains candle-scoped elsewhere.
            input_version = payload["input_hash"][:16]
            path = snapshot_dir / f"{safe_symbol}_{ts}_{input_version}.json"
            atomic_json_write(path, payload, backup=False)
            # The JSON replay snapshot is the durable full input.  SQLite is
            # the indexed runtime ledger, not a second copy of 220 rows of
            # feature data per candle; duplicating it made a long-lived 5M
            # worker grow into the gigabytes while adding no recovery value.
            snapshot_ref = path.relative_to(self.runtime_dir).as_posix()
            self.decision_ledger.store.add_candle_input_snapshot(
                snapshot_id=(
                    f"{self.runtime_dir.name}:{safe_symbol}:{ts}:"
                    f"{payload['input_hash']}"
                ),
                symbol=str(symbol),
                candle_time=payload["candle_time"],
                input_hash=payload["input_hash"],
                payload={
                    "snapshot_path": snapshot_ref,
                    "symbol": str(symbol),
                    "candle_time": payload["candle_time"],
                    "columns": cols,
                    "row_count": len(payload["rows"]),
                    "input_hash": payload["input_hash"],
                },
            )
            limit = max(100, int(getattr(self.config, "research_replay_snapshot_limit", 1000)))
            snapshots = sorted(snapshot_dir.glob("*.json"), key=lambda item: item.stat().st_mtime_ns)
            for stale in snapshots[:-limit]:
                try:
                    archive_dir = snapshot_dir / "archive"
                    archive_dir.mkdir(exist_ok=True)
                    stale.replace(archive_dir / stale.name)
                except OSError:
                    logger.warning("Replay snapshot retention could not archive %s", stale)
            # SQLite input snapshots are the canonical replay evidence.  Keep
            # a bounded compatibility archive so a long-lived 5M worker cannot
            # exhaust the server disk even when it runs for months.
            archive_limit = max(limit, 1000)
            archive_dir = snapshot_dir / "archive"
            if archive_dir.exists():
                archived = sorted(
                    archive_dir.glob("*.json"),
                    key=lambda item: item.stat().st_mtime_ns,
                )
                for stale in archived[:-archive_limit]:
                    try:
                        stale.unlink()
                    except OSError:
                        logger.warning("Replay snapshot archive cleanup failed for %s", stale)
            return str(path.relative_to(self.runtime_dir).as_posix())
        except Exception as e:
            logger.debug(f"Replay snapshot write failed: {e}")
            if bool(getattr(self.config, "research_paper_enabled", False)):
                raise RuntimeError("INPUT_SNAPSHOT_COMMIT_FAILED") from e
            return None

    @staticmethod
    def _analysis_input_hash(analysis_df) -> str | None:
        """Return a compact fingerprint without persisting the full frame."""

        if analysis_df is None or len(analysis_df) == 0:
            return None
        frame = analysis_df.tail(220)
        return __import__("hashlib").sha256(
            frame.to_json(date_format="iso", orient="split").encode("utf-8")
        ).hexdigest()

    async def _refresh_symbol_data(self, ctx: SymbolContext):
        """Refresh candles for a specific symbol (WS-first + REST fallback)."""
        if ctx.data_fetcher is None:
            return

        # OI is a required input for the frozen 5M/1H research bundles.  It
        # has its own cadence and tail store, so it must refresh even while
        # websocket candles make a REST candle refresh unnecessary.
        if (
            bool(getattr(self.config, "research_paper_enabled", False))
            and str(self.config.timeframe).lower() in {"5m", "1h"}
        ):
            await ctx.data_fetcher.refresh_open_interest()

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

            self.exchange = self._create_exchange()
            await self.exchange.load_markets()
            if not self.config.dry_run:
                await self._configure_account_mode()
                leverage_map = getattr(self.config, "research_symbol_leverage", None) or {}
                for sym in self.contexts:
                    leverage = int(leverage_map.get(normalize_binance_symbol(sym), self.config.leverage))
                    await self.exchange.set_leverage(leverage, normalize_binance_symbol(sym))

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
    def _notify_research_paper_event(self, event_type: str, event: dict) -> None:
        """Notify meaningful shadow lifecycle transitions.

        Signal decisions and paper lifecycle events are deliberately separate
        from live order notifications.  Previously they were written only to
        the runtime ledger, which made a healthy shadow run look silent.  Do
        not emit one Telegram message for every neutral/ignored candle; emit
        actionable signal, fill, exit and safety transitions with explicit
        paper/no-live labels.
        """

        if not self.telegram or not bool(getattr(self.config, "research_paper_enabled", False)):
            return
        event_type = str(event_type or "")
        symbol = str(event.get("symbol") or "?")
        component = str(event.get("component") or event.get("candidate_id") or "?")
        side = str(event.get("side") or "?").upper()

        if event_type == "research_paper_signal_queued":
            self._notify(
                "<b>SHADOW SIGNAL</b> (PAPER / NO LIVE ORDER)\n"
                f"{symbol} {side}\n"
                f"Sleeve: {component}\n"
                f"Signal: {event.get('signal_time') or '?'}\n"
                f"Horizon: {event.get('exit_bars') or '?'} bars | Exit: {event.get('exit_model') or 'fixed'}"
            )
            return

        if event_type == "research_paper_entry":
            stop = event.get("stop_price")
            target = event.get("target_price")
            stop_text = f"{float(stop):.6g}" if isinstance(stop, (int, float)) else "none"
            target_text = f"{float(target):.6g}" if isinstance(target, (int, float)) else "none"
            self._notify(
                "<b>SHADOW PAPER ENTRY</b>\n"
                f"{symbol} {side} @ {float(event.get('entry_price', 0.0)):.6g}\n"
                f"Sleeve: {component}\n"
                f"Leverage: {float(event.get('effective_leverage', 1.0)):.2f}x | Notional: {float(event.get('notional_multiple', 1.0)):.3f}x\n"
                f"SL: {stop_text} | TP: {target_text}\n"
                f"Entry: {event.get('entry_time') or '?'}"
            )
            return

        if event_type == "research_paper_exit":
            pnl_pct = float(event.get("pnl_pct", 0.0) or 0.0)
            pnl_usdt = float(event.get("pnl_usdt", 0.0) or 0.0)
            net_bps = float(event.get("net_return_bps", 0.0) or 0.0)
            gross_bps = float(event.get("gross_return_bps", 0.0) or 0.0)
            self._notify(
                "<b>SHADOW PAPER EXIT</b>\n"
                f"{symbol} {side} | {event.get('exit_reason') or '?'}\n"
                f"Net wallet PnL: {pnl_pct:+.3f}% ({pnl_usdt:+.4f} USDT)\n"
                f"Return: {net_bps:+.1f} bps net / {gross_bps:+.1f} bps gross\n"
                f"Bars: {event.get('bars_held', '?')} | Duration: {event.get('duration_minutes', '?')} min\n"
                f"MFE: {float(event.get('mfe_pct', 0.0) or 0.0):+.3f}% | MAE: {float(event.get('mae_pct', 0.0) or 0.0):+.3f}%\n"
                f"Costs: fee {float(event.get('fee_bps_round_trip', 0.0) or 0.0):.1f} bps + slip {float(event.get('slippage_bps_round_trip', 0.0) or 0.0):.1f} bps + stress {float(event.get('execution_stress_bps', 0.0) or 0.0):.1f} bps"
            )
            return

        if event_type in {"research_paper_safety_halt", "research_paper_recovery_error"}:
            self._notify(
                "<b>SHADOW SAFETY HALT</b>\n"
                f"{symbol} | {event.get('message') or event.get('reason') or event_type}\n"
                "New paper signals are blocked until reconciliation.",
                critical=True,
            )
            return

        if event_type == "research_paper_signal_ignored" and str(event.get("reason")) in {
            "context_not_ready",
            "incomplete_recovery",
            "reconciliation_required",
            "invalid_shadow_registry",
            "invalid_shadow_bundle",
            "pipeline_frozen",
            "shadow_bundle_not_running",
        }:
            self._notify(
                "<b>SHADOW SIGNAL BLOCKED</b>\n"
                f"{symbol} | {event.get('reason')}\n"
                "No paper entry was created.",
                critical=True,
            )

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
        if data["entry_time"].tzinfo is None:
            data["entry_time"] = data["entry_time"].replace(tzinfo=timezone.utc)
        else:
            data["entry_time"] = data["entry_time"].astimezone(timezone.utc)
        if data.get("last_bar_time"):
            data["last_bar_time"] = datetime.fromisoformat(data["last_bar_time"])
            if data["last_bar_time"].tzinfo is None:
                data["last_bar_time"] = data["last_bar_time"].replace(tzinfo=timezone.utc)
            else:
                data["last_bar_time"] = data["last_bar_time"].astimezone(timezone.utc)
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
            if updates["last_bar_time"].tzinfo is None:
                updates["last_bar_time"] = updates["last_bar_time"].replace(tzinfo=timezone.utc)
            else:
                updates["last_bar_time"] = updates["last_bar_time"].astimezone(timezone.utc)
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
            path = self.position_state_file
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, default=str)
                f.flush()
                import os
                os.fsync(f.fileno())
            tmp.replace(path)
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

        path = self.position_state_file
        if not path.exists():
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                state = json.load(f)

            payloads = state.get("positions") or {}
            if not payloads and state.get("has_position") and "position" in state:
                payloads = {self.config.symbol: state["position"]}

            if not payloads:
                path.unlink(missing_ok=True)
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
                    if not self.config.dry_run:
                        # In live mode the exchange snapshot is authoritative.
                        # Never resurrect a position that Binance reports as flat.
                        logger.warning(
                            "[%s] Ignoring stale local position state; exchange is flat",
                            sym,
                        )
                        continue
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
        was_running = self.running
        self.running = False
        shutdown_timeout = float(
            getattr(self.config, "shutdown_step_timeout_seconds", 10.0) or 10.0
        )

        async def bounded(awaitable, label: str) -> None:
            """Keep one stuck transport from preventing safety cleanup."""

            try:
                await asyncio.wait_for(awaitable, timeout=shutdown_timeout)
            except asyncio.TimeoutError:
                logger.error(
                    "%s shutdown timed out after %.1fs; continuing cleanup",
                    label,
                    shutdown_timeout,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("%s shutdown failed: %s", label, exc)

        try:
            try:
                self._save_position_state()
            except Exception as exc:
                logger.warning("Position state save failed during shutdown: %s", exc)
            if self.risk_engine:
                try:
                    self.risk_engine._save_state()
                except Exception as exc:
                    logger.warning("Risk state save failed during shutdown: %s", exc)

            for ctx in self.contexts.values():
                if ctx.data_fetcher is not None:
                    await bounded(
                        ctx.data_fetcher.stop_websocket(),
                        f"websocket[{ctx.symbol}]",
                    )
            if self.telegram:
                await bounded(self.telegram.stop_polling(), "Telegram polling")
            if hasattr(self, "_metrics_server"):
                await bounded(self._metrics_server.stop(), "metrics server")
            if self.exchange is not None:
                await bounded(self.exchange.close(), "exchange")
        finally:
            # Lock/lease release and truthful health state must run even when a
            # transport refuses to close cleanly.
            self.exchange = None
            if self._owns_process_lock:
                try:
                    self.process_lock.release()
                except Exception as exc:
                    logger.warning("process lock release failed: %s", exc)
                finally:
                    self._owns_process_lock = False
            if self._owns_runtime_store and self.research_paper is not None:
                try:
                    self.research_paper.runtime_store.release_owner()
                except Exception as exc:
                    logger.warning("runtime store owner release failed: %s", exc)
                finally:
                    self._owns_runtime_store = False
        try:
            self.decision_ledger.store.set_health("STOPPED", payload={"was_running": was_running})
        except Exception:
            pass
        try:
            # A failed/cleanly stopped worker must not leave an old
            # ``status=running`` heartbeat for the dashboard and watchdog.
            import os

            heartbeat = load_json_recover(self.heartbeat_file, {}) or {}
            heartbeat.update(
                {
                    "status": "stopped",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "pid": os.getpid(),
                    "stop_reason": "graceful_stop",
                }
            )
            atomic_json_write(self.heartbeat_file, heartbeat)
        except Exception as exc:
            logger.warning("Could not persist stopped heartbeat: %s", exc)
        if was_running:
            self._notify("<b>BOT STOPPED</b>", critical=True)
        logger.info("Bot stopped (state saved)")

    # =========================================================================
    # TELEGRAM COMMANDS
    # =========================================================================
    def _sync_shared_shadow_pause(self) -> None:
        """Apply the durable Telegram pause written by the polling owner."""

        if self.shadow_control_file is None:
            return
        state = load_json_recover(self.shadow_control_file, default={})
        if not isinstance(state, dict):
            logger.warning("Ignoring malformed shared shadow control state")
            return
        paused = bool(state.get("paused", False))
        if paused != self._shared_shadow_paused:
            self._shared_shadow_paused = paused
            logger.warning(
                "Shared shadow control changed | paused=%s source=%s",
                paused,
                state.get("source", "unknown"),
            )

    def _write_shared_shadow_pause(self, paused: bool, source: str) -> None:
        if self.shadow_control_file is None:
            return
        atomic_json_write(
            self.shadow_control_file,
            {
                "paused": bool(paused),
                "source": source,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        self._shared_shadow_paused = bool(paused)

    def _cmd_stop(self):
        """Handle /stop command from Telegram."""
        if self.shadow_control_file is not None:
            self._write_shared_shadow_pause(True, "telegram:/stop")
        else:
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
        if not self.config.dry_run and (
            kill_switch_active(getattr(self.config, "live_kill_switch_path", "config/live_kill_switch"))
            or self.circuit_breaker.tripped
        ):
            self._notify(
                "🚫 <b>LIVE RESUME BLOCKED</b>\n"
                "Kill switch veya circuit breaker aktif; manuel inceleme gerekiyor.",
                critical=True,
            )
            return
        if self.shadow_control_file is not None:
            self._write_shared_shadow_pause(False, "telegram:/start")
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
        self._sync_shared_shadow_pause()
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

        paused = "⏸️ PAUSED" if (self._paused or self._shared_shadow_paused) else "▶️ ACTIVE"
        trades = self.stats.get("trades", 0)
        wins = self.stats.get("wins", 0)
        losses = self.stats.get("losses", 0)

        paper_text = ""
        if self.research_paper is not None:
            paper = self.research_paper.dashboard_summary()
            portfolio = paper.get("portfolio") or {}
            paper_text = (
                f"\n<b>SHADOW PAPER</b>\n"
                f"Closed: {portfolio.get('closed_trades', 0)} ({portfolio.get('wins', 0)}W/{portfolio.get('losses', 0)}L)\n"
                f"Realized: {float(portfolio.get('realized_pnl_pct', 0.0) or 0.0):+.3f}% / ${float(portfolio.get('realized_pnl_usdt', 0.0) or 0.0):+.4f}\n"
                f"Unrealized: {portfolio.get('unrealized_pnl_pct') if portfolio.get('unrealized_pnl_pct') is not None else 'n/a'}\n"
                f"State: {paper.get('reconciliation_status') or paper.get('open_status') or portfolio.get('mark_status', 'FLAT')}"
            )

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
            f"{paper_text}"
        )
