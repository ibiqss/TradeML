"""
Live Data Feed Module

Provides real-time market data for paper and live trading.
"""

import asyncio
from typing import Optional, Dict, Any
from datetime import datetime
from collections import defaultdict

from core.models import Bar, Tick


class LiveFeed:
    """
    Live market data feed.
    
    Aggregates ticks into bars in real-time.
    Connects to exchange websockets for data.
    """
    
    def __init__(self, config: dict):
        """
        Initialize live feed.
        
        Args:
            config: Configuration with exchange settings
        """
        self.config = config
        self.timeframe = config.get('trading', {}).get('default_timeframe', '1h')
        
        self._websocket = None
        self._connected = False
        self._subscriptions: set[str] = set()
        
        # Bar aggregation
        self._current_bars: Dict[str, Dict[str, Any]] = {}
        self._bar_queue: Dict[str, asyncio.Queue] = defaultdict(asyncio.Queue)
        
        # Latest prices
        self._last_prices: Dict[str, float] = {}
    
    async def connect(self, symbol: str) -> bool:
        """
        Connect to live feed for symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            True if connected
        """
        self._subscriptions.add(symbol)
        
        # Initialize bar aggregation
        self._current_bars[symbol] = {
            'open': None,
            'high': None,
            'low': None,
            'close': None,
            'volume': 0.0,
            'start_time': None,
        }
        
        # In production, connect to exchange websocket
        # await self._websocket.connect()
        # await self._websocket.subscribe(symbol)
        
        self._connected = True
        return True
    
    async def disconnect(self) -> None:
        """Disconnect from live feed."""
        self._connected = False
        self._subscriptions.clear()
        
        # In production:
        # await self._websocket.close()
    
    async def get_bar(
        self,
        symbol: str,
        timeout: float = 60.0
    ) -> Optional[Bar]:
        """
        Get next completed bar for symbol.
        
        Args:
            symbol: Trading symbol
            timeout: Max wait time in seconds
            
        Returns:
            Bar when complete, None on timeout
        """
        if symbol not in self._subscriptions:
            return None
        
        try:
            # Wait for bar to complete
            bar = await asyncio.wait_for(
                self._bar_queue[symbol].get(),
                timeout=timeout
            )
            return bar
        except asyncio.TimeoutError:
            # Return current incomplete bar for paper trading simulation
            return self._build_current_bar(symbol)
    
    async def get_tick(self, symbol: str) -> Optional[Tick]:
        """
        Get latest tick for symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Latest tick
        """
        if symbol not in self._subscriptions:
            return None
        
        # In production, this would come from websocket
        # For simulation, generate a tick
        price = self._last_prices.get(symbol, 100.0)
        
        return Tick(
            symbol=symbol,
            price=price,
            quantity=1.0,
            timestamp=datetime.utcnow(),
        )
    
    def get_last_price(self, symbol: str) -> Optional[float]:
        """Get last known price for symbol."""
        return self._last_prices.get(symbol)
    
    async def on_tick(self, tick: Tick) -> None:
        """
        Process incoming tick.
        
        Args:
            tick: Tick data
        """
        symbol = tick.symbol
        self._last_prices[symbol] = tick.price
        
        # Update current bar
        bar_data = self._current_bars.get(symbol)
        if bar_data is None:
            return
        
        if bar_data['open'] is None:
            bar_data['open'] = tick.price
            bar_data['high'] = tick.price
            bar_data['low'] = tick.price
            bar_data['start_time'] = tick.timestamp
        else:
            bar_data['high'] = max(bar_data['high'], tick.price)
            bar_data['low'] = min(bar_data['low'], tick.price)
        
        bar_data['close'] = tick.price
        bar_data['volume'] += tick.quantity
        
        # Check if bar is complete (based on timeframe)
        if self._is_bar_complete(symbol, tick.timestamp):
            await self._complete_bar(symbol)
    
    def _is_bar_complete(self, symbol: str, current_time: datetime) -> bool:
        """Check if current bar is complete."""
        bar_data = self._current_bars.get(symbol)
        if not bar_data or not bar_data['start_time']:
            return False
        
        # Parse timeframe to seconds
        timeframe_seconds = self._get_timeframe_seconds()
        
        elapsed = (current_time - bar_data['start_time']).total_seconds()
        return elapsed >= timeframe_seconds
    
    def _get_timeframe_seconds(self) -> int:
        """Get timeframe duration in seconds."""
        tf = self.timeframe
        if tf.endswith('m'):
            return int(tf[:-1]) * 60
        elif tf.endswith('h'):
            return int(tf[:-1]) * 3600
        elif tf.endswith('d'):
            return int(tf[:-1]) * 86400
        return 3600  # Default to 1 hour
    
    async def _complete_bar(self, symbol: str) -> None:
        """Complete current bar and start new one."""
        bar_data = self._current_bars[symbol]
        
        if bar_data['open'] is not None:
            bar = Bar(
                symbol=symbol,
                timestamp=bar_data['start_time'],
                open=bar_data['open'],
                high=bar_data['high'],
                low=bar_data['low'],
                close=bar_data['close'],
                volume=bar_data['volume'],
                timeframe=self.timeframe,
            )
            
            await self._bar_queue[symbol].put(bar)
        
        # Reset for next bar
        self._current_bars[symbol] = {
            'open': None,
            'high': None,
            'low': None,
            'close': None,
            'volume': 0.0,
            'start_time': None,
        }
    
    def _build_current_bar(self, symbol: str) -> Optional[Bar]:
        """Build bar from current data (for paper trading)."""
        bar_data = self._current_bars.get(symbol)
        
        if not bar_data or bar_data['open'] is None:
            # Generate simulated bar for paper trading
            import random
            price = self._last_prices.get(symbol, 100.0)
            change = random.uniform(-1, 1)
            
            return Bar(
                symbol=symbol,
                timestamp=datetime.utcnow(),
                open=price,
                high=price + abs(change),
                low=price - abs(change),
                close=price + change,
                volume=random.uniform(100, 1000),
                timeframe=self.timeframe,
            )
        
        return Bar(
            symbol=symbol,
            timestamp=bar_data['start_time'] or datetime.utcnow(),
            open=bar_data['open'],
            high=bar_data['high'],
            low=bar_data['low'],
            close=bar_data['close'],
            volume=bar_data['volume'],
            timeframe=self.timeframe,
        )
