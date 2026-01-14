"""
Backtest Engine Module

Runs strategies on historical data with simulated execution.
"""

from typing import Optional, List, Dict
from datetime import datetime, date
from pathlib import Path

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
from data_feed import HistoricalFeed
from backtest import BacktestAnalyzer


class BacktestEngine:
    """
    Backtest engine for running strategies on historical data.
    
    Features:
    - Historical data iteration
    - Simulated order execution
    - Event-driven processing
    - Performance analysis
    """
    
    def __init__(
        self,
        config: dict,
        strategy_name: str,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        initial_capital: float = 10000.0,
    ):
        """
        Initialize backtest engine.
        
        Args:
            config: Full configuration dict
            strategy_name: Name of strategy to run
            symbol: Trading symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            initial_capital: Starting capital
        """
        self.config = config
        self.strategy_name = strategy_name
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        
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
        
        # Executor (backtest mode)
        self.executor = Executor(mode=TradingMode.BACKTEST)
        
        # Order manager
        self.order_manager = OrderManager()
        
        # Data feed
        data_path = self.config.get('data', {}).get('historical_path', 'data/historical')
        self.data_feed = HistoricalFeed(data_path)
        
        # Analyzer
        self.analyzer = BacktestAnalyzer()
        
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
    
    def run(self) -> dict:
        """
        Run backtest.
        
        Returns:
            Results dictionary with performance metrics
        """
        # Load historical data
        bars = self.data_feed.load(
            symbol=self.symbol,
            start=self.start_date,
            end=self.end_date,
        )
        
        if not bars:
            return {'error': 'No data available for backtest'}
        
        # Initialize strategy
        self.strategy.initialize()
        
        # Process each bar
        for bar in bars:
            self._process_bar(bar)
        
        # Generate results
        results = self.analyzer.analyze(
            portfolio=self.portfolio,
            trades=self.portfolio.closed_trades,
        )
        
        return results
    
    def _process_bar(self, bar: Bar) -> None:
        """
        Process a single bar.
        
        Args:
            bar: Market data bar
        """
        # Update portfolio prices
        self.portfolio.update_prices({bar.symbol: bar.close})
        
        # Check for limit order fills
        fills = self.order_manager.check_limit_fills(bar.symbol, bar.close)
        for order in fills:
            self.order_manager.fill_order(order.order_id, order.quantity, bar.close)
            fill_event = self.executor._simulate_fill(order, bar.close)
            self.portfolio.on_fill(fill_event)
        
        # Generate market data event
        market_event = NewMarketDataEvent(
            symbol=bar.symbol,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=bar.volume,
            timeframe=bar.timeframe,
            timestamp=bar.timestamp,
        )
        
        # Run strategy
        signal = self.strategy.on_bar(bar)
        
        if signal:
            self.event_queue.put(signal)
            self._process_events(bar.close)
    
    def _process_events(self, current_price: float) -> None:
        """Process pending events."""
        while not self.event_queue.is_empty():
            event = self.event_queue.get()
            self.event_queue.dispatch(event)
    
    def _handle_strategy_signal(self, signal: StrategySignalEvent) -> None:
        """Handle strategy signal event."""
        # Get current price from last bar
        bars = self.strategy.get_bars(signal.symbol, 1)
        if not bars:
            return
        current_price = bars[-1].close
        
        # Validate with risk manager
        result = self.risk_manager.validate_signal(signal, current_price)
        
        if isinstance(result, RiskApprovedEvent):
            self.event_queue.put(result)
        # Rejected signals are logged but not processed further
    
    def _handle_risk_approved(self, approved: RiskApprovedEvent) -> None:
        """Handle risk approved event."""
        # Get current price
        bars = self.strategy.get_bars(approved.symbol, 1)
        if not bars:
            return
        current_price = bars[-1].close
        
        # Execute order
        placed, filled = self.executor.execute(approved, current_price)
        
        if filled:
            # Update portfolio
            self.portfolio.on_fill(filled)
    
    def reset(self) -> None:
        """Reset engine for new backtest."""
        self.strategy.reset()
        self.portfolio.reset()
        self.order_manager.reset()
        self.executor.reset()
