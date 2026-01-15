"""
Multi-Timeframe Manager

Manages multiple timeframe data streams and provides unified access.
"""

import pandas as pd
from typing import Dict, List, Optional, Callable
from collections import deque
from datetime import datetime
import logging
import asyncio

logger = logging.getLogger(__name__)


class MultiTimeframeManager:
    """
    Manages kline data across multiple timeframes.
    
    Features:
    - Separate buffers per symbol/interval
    - Historical data loading
    - Unified DataFrame access
    """
    
    SUPPORTED_INTERVALS = ["1m", "3m", "5m", "15m", "1h"]
    
    def __init__(
        self,
        symbols: List[str],
        intervals: List[str] = ["1m", "3m", "5m"],
        buffer_size: int = 200,
    ):
        self.symbols = [s.upper() for s in symbols]
        self.intervals = intervals
        self.buffer_size = buffer_size
        
        # Nested buffers: {symbol: {interval: deque}}
        self.buffers: Dict[str, Dict[str, deque]] = {}
        for symbol in self.symbols:
            self.buffers[symbol] = {}
            for interval in self.intervals:
                self.buffers[symbol][interval] = deque(maxlen=buffer_size)
        
        logger.info(f"✅ MultiTF Manager: {self.symbols} x {self.intervals}")
    
    def add_kline(self, symbol: str, interval: str, kline: dict):
        """Add a new kline to the buffer."""
        symbol = symbol.upper()
        if symbol in self.buffers and interval in self.buffers[symbol]:
            self.buffers[symbol][interval].append(kline)
    
    def get_df(self, symbol: str, interval: str) -> Optional[pd.DataFrame]:
        """Get DataFrame for a specific symbol/interval."""
        symbol = symbol.upper()
        if symbol not in self.buffers or interval not in self.buffers[symbol]:
            return None
        
        buffer = self.buffers[symbol][interval]
        if len(buffer) < 20:  # Minimum bars needed
            return None
        
        df = pd.DataFrame(list(buffer))
        
        # Ensure correct column types
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    
    def get_all_intervals(self, symbol: str) -> Dict[str, pd.DataFrame]:
        """Get DataFrames for all intervals of a symbol."""
        result = {}
        for interval in self.intervals:
            df = self.get_df(symbol, interval)
            if df is not None:
                result[interval] = df
        return result
    
    def has_sufficient_data(self, symbol: str, min_bars: int = 50) -> bool:
        """Check if all intervals have sufficient data."""
        symbol = symbol.upper()
        if symbol not in self.buffers:
            return False
        
        for interval in self.intervals:
            if len(self.buffers[symbol][interval]) < min_bars:
                return False
        return True
    
    def get_latest_prices(self, symbol: str) -> Dict[str, float]:
        """Get latest close price for each interval."""
        result = {}
        symbol = symbol.upper()
        if symbol not in self.buffers:
            return result
        
        for interval in self.intervals:
            buffer = self.buffers[symbol][interval]
            if buffer:
                result[interval] = float(buffer[-1].get('close', 0))
        return result
    
    async def load_historical(self, exchange, lookback: int = 200):
        """Load historical klines for all symbols/intervals."""
        import ccxt.async_support as ccxt_async
        
        for symbol in self.symbols:
            for interval in self.intervals:
                try:
                    ohlcv = await exchange.fetch_ohlcv(
                        symbol.replace("USDT", "/USDT"),
                        timeframe=interval,
                        limit=lookback
                    )
                    
                    for candle in ohlcv:
                        kline = {
                            'timestamp': datetime.fromtimestamp(candle[0] / 1000),
                            'open': candle[1],
                            'high': candle[2],
                            'low': candle[3],
                            'close': candle[4],
                            'volume': candle[5],
                        }
                        self.add_kline(symbol, interval, kline)
                    
                    logger.info(f"📊 Loaded {len(ohlcv)} candles: {symbol} {interval}")
                    
                except Exception as e:
                    logger.error(f"❌ Failed to load {symbol} {interval}: {e}")
                
                await asyncio.sleep(0.1)  # Rate limiting


class MultiTimeframeWebSocket:
    """
    WebSocket that handles multiple intervals simultaneously.
    """
    
    MAINNET_URL = "wss://stream.binance.com:9443/stream"
    
    def __init__(
        self,
        symbols: List[str],
        intervals: List[str] = ["1m", "3m", "5m"],
        on_kline: Optional[Callable] = None,
    ):
        self.symbols = [s.lower() for s in symbols]
        self.intervals = intervals
        self.on_kline = on_kline
        
        self.ws = None
        self.running = False
        
        # Manager for data storage
        self.manager = MultiTimeframeManager(symbols, intervals)
    
    def _get_stream_url(self) -> str:
        """Build combined stream URL."""
        streams = []
        for symbol in self.symbols:
            for interval in self.intervals:
                streams.append(f"{symbol}@kline_{interval}")
        
        stream_param = "/".join(streams)
        return f"{self.MAINNET_URL}?streams={stream_param}"
    
    async def connect(self):
        """Connect to WebSocket."""
        import websockets
        
        url = self._get_stream_url()
        logger.info(f"🔌 Connecting to Multi-TF stream...")
        logger.info(f"   Symbols: {self.symbols}")
        logger.info(f"   Intervals: {self.intervals}")
        
        try:
            self.ws = await websockets.connect(url, ping_interval=20, ping_timeout=10)
            self.running = True
            logger.info("✅ Multi-TF WebSocket connected")
            return True
        except Exception as e:
            logger.error(f"❌ Connection failed: {e}")
            return False
    
    async def _handle_message(self, message: str):
        """Process incoming message."""
        import json
        
        try:
            data = json.loads(message)
            
            # Combined stream format: {"stream": "...", "data": {...}}
            if 'data' in data:
                kline_data = data['data']
            else:
                kline_data = data
            
            if 'k' in kline_data:
                k = kline_data['k']
                symbol = k['s']
                interval = k['i']
                is_closed = k['x']
                
                kline = {
                    'symbol': symbol,
                    'interval': interval,
                    'timestamp': datetime.fromtimestamp(k['t'] / 1000),
                    'open': float(k['o']),
                    'high': float(k['h']),
                    'low': float(k['l']),
                    'close': float(k['c']),
                    'volume': float(k['v']),
                    'is_closed': is_closed,
                }
                
                # Store in manager (every tick)
                self.manager.add_kline(symbol, interval, kline)
                
                # Only log closed candles
                if is_closed:
                    logger.info(f"� CLOSED: {symbol} {interval} | ${kline['close']:,.2f}")
                
                # Callback on ALL klines
                if self.on_kline:
                    await self.on_kline(kline)
                    
        except Exception as e:
            logger.error(f"Error handling message: {e}")
            import traceback
            traceback.print_exc()
    
    async def listen(self):
        """Main listening loop."""
        import websockets
        
        logger.info("🔄 Entering Multi-TF listen loop...")
        
        while self.running:
            try:
                if not self.ws:
                    connected = await self.connect()
                    if not connected:
                        await asyncio.sleep(5)
                        continue
                
                logger.info("📡 Receiving Multi-TF data...")
                
                async for message in self.ws:
                    await self._handle_message(message)
                    
            except websockets.exceptions.ConnectionClosed:
                logger.warning("⚠️ Connection closed, reconnecting...")
                self.ws = None
                await asyncio.sleep(2)
                
            except Exception as e:
                logger.error(f"❌ Error in listen loop: {e}")
                await asyncio.sleep(5)
    
    async def start(self):
        """Start WebSocket listener."""
        self.running = True
        await self.listen()
    
    def stop(self):
        """Stop WebSocket."""
        logger.info("Stopping Multi-TF WebSocket...")
        self.running = False
        if self.ws:
            asyncio.create_task(self.ws.close())


# Test
async def test_multi_tf():
    """Test multi-timeframe WebSocket."""
    
    async def on_kline(kline):
        print(f"📊 {kline['symbol']} {kline['interval']} | Close: ${kline['close']:,.2f}")
    
    ws = MultiTimeframeWebSocket(
        symbols=["BTCUSDT", "ETHUSDT"],
        intervals=["1m", "3m", "5m"],
        on_kline=on_kline,
    )
    
    try:
        await ws.start()
    except KeyboardInterrupt:
        ws.stop()


if __name__ == "__main__":
    asyncio.run(test_multi_tf())
