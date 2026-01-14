"""
Live Trading Engine Module

Runs strategies with live data and real execution.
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
    OrderFilledEvent,
)
from core.models import Bar
from core.enums import TradingMode
from strategies import Strategy, StrategyConfig, get_strategy
from risk import RiskManager, RiskConfig
from portfolio import Portfolio
from execution import Executor, OrderManager, get_adapter
from data_feed import LiveFeed
from utils.logger import setup_logger


class LiveEngine:
    """
    Live trading engine with real execution.
    
    WARNING: This engine places real orders with real money!
    
    Features:
    - Real-time market data
    - Real order execution via exchange adapters
    - Full risk management
    - Order state tracking
    """
    
    def __init__(
        self,
        config: dict,
        strategy_name: str,
        symbol: str,
        exchange: str,
    ):
        """
        Initialize live trading engine.
        
        Args:
            config: Full configuration dict
            strategy_name: Name of strategy to run
            symbol: Trading symbol
            exchange: Exchange to trade on
        """
        self.config = config
        self.strategy_name = strategy_name
        self.symbol = symbol
        self.exchange = exchange
        
        self.logger = setup_logger('live_engine')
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
        
        # Portfolio (will be synced with exchange)
        initial_capital = self.config.get('trading', {}).get('initial_capital', 10000.0)
        self.portfolio = Portfolio(initial_capital=initial_capital)
        
        # Risk manager
        risk_config = RiskConfig()
        self.risk_manager = RiskManager(risk_config, self.portfolio)
        
        # Exchange adapter
        exchange_config = self.config.get(self.exchange, {})
        self.adapter = get_adapter(self.exchange, exchange_config)
        
        # Executor (live mode)
        self.executor = Executor(mode=TradingMode.LIVE, adapter=self.adapter)
        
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
        """Start live trading (blocking)."""
        asyncio.run(self._run_async())
    
    async def _run_async(self) -> None:
        """Async main loop for live trading."""
        self._running = True
        self.logger.warning("⚠️  LIVE TRADING STARTED - REAL MONEY AT RISK!")
        self.logger.info(f"Strategy: {self.strategy_name} | Symbol: {self.symbol} | Exchange: {self.exchange}")
        
        # Connect to exchange
        if not await self.adapter.connect():
            self.logger.error("Failed to connect to exchange")
            return
        
        # Sync portfolio with exchange
        await self._sync_portfolio()
        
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
                
                # Check pending orders
                await self._check_orders()
                
        except KeyboardInterrupt:
            self.logger.info("Live trading stopped by user")
        except Exception as e:
            self.logger.error(f"Live trading error: {e}")
        finally:
            await self._cleanup()
    
    async def _sync_portfolio(self) -> None:
        """Sync portfolio with exchange balances."""
        base_currency = self.config.get('trading', {}).get('base_currency', 'USDT')
        balance = await self.adapter.get_balance(base_currency)
        
        if balance > 0:
            self.portfolio.cash = balance
            self.logger.info(f"Portfolio synced: {balance:.2f} {base_currency}")
    
    async def _process_bar(self, bar: Bar) -> None:
        """Process a single bar."""
        # Update portfolio prices
        self.portfolio.update_prices({bar.symbol: bar.close})
        
        # Run strategy
        signal = self.strategy.on_bar(bar)
        
        if signal:
            self.logger.info(f"Strategy signal: {signal.side.value} {signal.symbol}")
            self.event_queue.put(signal)
            await self._process_events_async(bar.close)
    
    async def _process_events_async(self, current_price: float) -> None:
        """Process pending events."""
        while not self.event_queue.is_empty():
            event = self.event_queue.get()
            
            if event.event_type == EventType.STRATEGY_SIGNAL:
                self._handle_strategy_signal(event)
            elif event.event_type == EventType.RISK_APPROVED:
                await self._handle_risk_approved_async(event)
    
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
    
    async def _handle_risk_approved_async(self, approved: RiskApprovedEvent) -> None:
        """Handle risk approved event with async execution."""
        bars = self.strategy.get_bars(approved.symbol, 1)
        if not bars:
            return
        current_price = bars[-1].close
        
        # Execute order (REAL!)
        placed, _ = self.executor.execute(approved, current_price)
        
        # For live trading, we need to submit to exchange
        from core.models import Order
        order = Order(
            order_id=placed.order_id,
            symbol=approved.symbol,
            side=approved.side,
            order_type=approved.order_type,
            quantity=approved.approved_quantity,
            price=approved.limit_price,
        )
        
        exchange_order_id = await self.executor.submit_live_order(order)
        
        if exchange_order_id:
            self.logger.info(f"Order submitted to exchange: {exchange_order_id}")
            self.order_manager.add_order(order)
        else:
            self.logger.error("Failed to submit order to exchange")
    
    async def _check_orders(self) -> None:
        """Check status of pending orders."""
        pending = self.order_manager.get_pending_orders()
        
        for order in pending:
            status = await self.adapter.get_order_status(
                order.exchange_order_id or order.order_id,
                order.symbol
            )
            
            if status and status.is_filled:
                # Update order manager
                self.order_manager.fill_order(
                    order.order_id,
                    status.filled_quantity,
                    status.average_price
                )
                
                # Create fill event
                fill_event = OrderFilledEvent(
                    order_id=order.order_id,
                    symbol=order.symbol,
                    side=order.side,
                    filled_quantity=status.filled_quantity,
                    fill_price=status.average_price,
                )
                
                # Update portfolio
                self.portfolio.on_fill(fill_event)
                self.logger.info(
                    f"Order filled: {fill_event.side.value} {fill_event.filled_quantity} "
                    f"@ {fill_event.fill_price:.2f}"
                )
    
    async def _cleanup(self) -> None:
        """Clean up on shutdown."""
        await self.data_feed.disconnect()
        await self.adapter.disconnect()
        self._running = False
        self.logger.info("Live trading stopped")
    
    def stop(self) -> None:
        """Stop live trading."""
        self._running = False
