"""
Paper Trading Engine Module

Runs strategies with live data but simulated execution.
"""

import asyncio
from typing import Optional
from datetime import datetime

from core.events import (
    EventQueue,
    EventType,
    NewMarketDataEvent,
    StrategySignalEvent,
    RiskApprovedEvent,
    RiskRejectedEvent,
)
from core.models import Bar
from core.enums import TradingMode
from strategies import Strategy, StrategyConfig, get_strategy
from risk import RiskManager, RiskConfig
from portfolio import Portfolio
from execution import Executor, OrderManager
from data_feed import LiveFeed
from utils.logger import setup_logger


class PaperEngine:
    """
    Paper trading engine for live data with simulated execution.
    
    Features:
    - Real-time market data
    - Simulated order execution
    - No real money at risk
    - Full event-driven flow
    """
    
    def __init__(
        self,
        config: dict,
        strategy_name: str,
        symbol: str,
        initial_capital: float = 10000.0,
    ):
        """
        Initialize paper trading engine.
        
        Args:
            config: Full configuration dict
            strategy_name: Name of strategy to run
            symbol: Trading symbol
            initial_capital: Starting paper capital
        """
        self.config = config
        self.strategy_name = strategy_name
        self.symbol = symbol
        self.initial_capital = initial_capital
        
        self.logger = setup_logger('paper_engine')
        self._running = False
        
        # Initialize components
        self._init_components()
    
    def _init_components(self) -> None:
        """Initialize all engine components."""
        # Event queue
        self.event_queue = EventQueue()
        
        # Strategy
        strategy_params = self.config.get('strategies', {}).get(self.strategy_name, {})
        strategy_config = StrategyConfig(
            name=self.strategy_name,
            params=strategy_params,
            symbols=[self.symbol],
            timeframe=self.config.get('trading', {}).get('default_timeframe', '1h'),
        )
        self.strategy = get_strategy(self.strategy_name, strategy_config)
        
        # Portfolio
        self.portfolio = Portfolio(initial_capital=self.initial_capital)
        
        # Risk manager
        risk_config = RiskConfig()
        self.risk_manager = RiskManager(risk_config, self.portfolio)
        
        # Executor (paper mode - simulated fills)
        self.executor = Executor(mode=TradingMode.PAPER)
        
        # Order manager
        self.order_manager = OrderManager()
        
        # Live data feed
        self.data_feed = LiveFeed(self.config)
        
        # Register event handlers
        self._register_handlers()
    
    def _register_handlers(self) -> None:
        """Register event handlers."""
        self.event_queue.register_handler(
            EventType.STRATEGY_SIGNAL,
            self._handle_strategy_signal
        )
        self.event_queue.register_handler(
            EventType.RISK_APPROVED,
            self._handle_risk_approved
        )
    
    def run(self) -> None:
        """Start paper trading (blocking)."""
        asyncio.run(self._run_async())
    
    async def _run_async(self) -> None:
        """Async main loop for paper trading."""
        self._running = True
        self.logger.info(f"Starting paper trading: {self.strategy_name} on {self.symbol}")
        
        # Initialize strategy
        self.strategy.initialize()
        
        # Connect to live feed
        await self.data_feed.connect(self.symbol)
        
        try:
            while self._running:
                # Get next bar from live feed
                bar = await self.data_feed.get_bar(self.symbol)
                
                if bar:
                    await self._process_bar(bar)
                
                # Log portfolio status periodically
                self._log_status()
                
        except KeyboardInterrupt:
            self.logger.info("Paper trading stopped by user")
        except Exception as e:
            self.logger.error(f"Paper trading error: {e}")
        finally:
            await self.data_feed.disconnect()
            self._running = False
    
    async def _process_bar(self, bar: Bar) -> None:
        """Process a single bar."""
        # Update portfolio prices
        self.portfolio.update_prices({bar.symbol: bar.close})
        
        # Run strategy
        signal = self.strategy.on_bar(bar)
        
        if signal:
            self.logger.info(f"Strategy signal: {signal.side.value} {signal.symbol}")
            self.event_queue.put(signal)
            self._process_events(bar.close)
    
    def _process_events(self, current_price: float) -> None:
        """Process pending events."""
        while not self.event_queue.is_empty():
            event = self.event_queue.get()
            self.event_queue.dispatch(event)
    
    def _handle_strategy_signal(self, signal: StrategySignalEvent) -> None:
        """Handle strategy signal event."""
        bars = self.strategy.get_bars(signal.symbol, 1)
        if not bars:
            return
        current_price = bars[-1].close
        
        # Validate with risk manager
        result = self.risk_manager.validate_signal(signal, current_price)
        
        if isinstance(result, RiskApprovedEvent):
            self.logger.info(f"Risk approved: {result.approved_quantity} @ {current_price}")
            self.event_queue.put(result)
        elif isinstance(result, RiskRejectedEvent):
            self.logger.warning(f"Risk rejected: {result.reason}")
    
    def _handle_risk_approved(self, approved: RiskApprovedEvent) -> None:
        """Handle risk approved event."""
        bars = self.strategy.get_bars(approved.symbol, 1)
        if not bars:
            return
        current_price = bars[-1].close
        
        # Execute order (simulated)
        placed, filled = self.executor.execute(approved, current_price)
        
        if filled:
            self.portfolio.on_fill(filled)
            self.logger.info(
                f"Order filled: {filled.side.value} {filled.filled_quantity} "
                f"@ {filled.fill_price:.2f}"
            )
    
    def _log_status(self) -> None:
        """Log current portfolio status."""
        summary = self.portfolio.summary()
        self.logger.debug(
            f"Equity: ${summary['equity']:.2f} | "
            f"PnL: ${summary['total_pnl']:.2f} ({summary['return_pct']:.2f}%)"
        )
    
    def stop(self) -> None:
        """Stop paper trading."""
        self._running = False
