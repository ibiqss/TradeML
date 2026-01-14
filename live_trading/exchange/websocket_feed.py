"""
Binance WebSocket Real-Time Data Feed

Production-ready WebSocket connection with auto-reconnect.
"""

import asyncio
import json
import websockets
from typing import Callable, Optional, Dict, List
from datetime import datetime
from collections import deque
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BinanceWebSocket:
    """
    Binance WebSocket for real-time kline data.
    
    Features:
    - Auto-reconnect on disconnect
    - Connection health monitoring
    - Multiple symbol support
    - Callback-based data handling
    """
    
    MAINNET_URL = "wss://stream.binance.com:9443/ws"
    TESTNET_URL = "wss://testnet.binance.vision/ws"
    
    def __init__(
        self,
        symbols: List[str],
        interval: str = "5m",
        on_kline: Optional[Callable] = None,
        testnet: bool = False,
    ):
        self.symbols = [s.lower() for s in symbols]
        self.interval = interval
        self.on_kline = on_kline
        self.testnet = testnet
        
        self.base_url = self.TESTNET_URL if testnet else self.MAINNET_URL
        
        self.ws = None
        self.running = False
        self.last_message_time = None
        
        # Buffer for latest klines
        self.kline_buffer: Dict[str, deque] = {
            symbol: deque(maxlen=100) for symbol in self.symbols
        }
    
    def _get_stream_url(self) -> str:
        """Build WebSocket URL for multiple symbols."""
        streams = [f"{symbol}@kline_{self.interval}" for symbol in self.symbols]
        stream_names = "/".join(streams)
        return f"{self.base_url}/{stream_names}"
    
    async def connect(self):
        """Connect to Binance WebSocket."""
        url = self._get_stream_url()
        logger.info(f"Connecting to {url}")
        
        try:
            self.ws = await websockets.connect(url, ping_interval=20, ping_timeout=10)
            self.running = True
            logger.info("✅ WebSocket connected")
            return True
        except Exception as e:
            logger.error(f"❌ Connection failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    async def _handle_message(self, message: str):
        """Process incoming WebSocket message."""
        try:
            data = json.loads(message)
            
            # Update last message time
            self.last_message_time = datetime.now()
            
            # Extract kline data
            if 'k' in data:
                kline = data['k']
                symbol = kline['s']
                
                # Parse kline
                parsed = {
                    'symbol': symbol,
                    'timestamp': datetime.fromtimestamp(kline['t'] / 1000),
                    'open': float(kline['o']),
                    'high': float(kline['h']),
                    'low': float(kline['l']),
                    'close': float(kline['c']),
                    'volume': float(kline['v']),
                    'is_closed': kline['x'],  # True when kline is finalized
                }
                
                # Store in buffer
                symbol_lower = symbol.lower()
                if symbol_lower in self.kline_buffer:
                    self.kline_buffer[symbol_lower].append(parsed)
                
                # Call user callback
                if self.on_kline and parsed['is_closed']:
                    await self.on_kline(parsed)
                    
        except Exception as e:
            logger.error(f"Error handling message: {e}")
    
    async def listen(self):
        """Main listening loop with auto-reconnect."""
        logger.info("🔄 Entering listen loop...")
        while self.running:
            try:
                if not self.ws:
                    logger.info("🔌 No connection, attempting to connect...")
                    connected = await self.connect()
                    if not connected:
                        logger.warning("Connection failed, retrying in 5s...")
                        await asyncio.sleep(5)
                        continue
                
                logger.info("📡 Starting message receive loop...")
                # Listen for messages
                async for message in self.ws:
                    await self._handle_message(message)
                    
            except websockets.exceptions.ConnectionClosed:
                logger.warning("⚠️ Connection closed, reconnecting...")
                self.ws = None
                await asyncio.sleep(2)
                
            except Exception as e:
                logger.error(f"❌ Error in listen loop: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(5)
        
        logger.info("🛑 Listen loop ended (running=False)")
    
    async def start(self):
        """Start WebSocket listener."""
        logger.info(f"Starting WebSocket for {self.symbols}")
        self.running = True
        await self.listen()
        logger.info("WebSocket start() completed")
    
    def stop(self):
        """Stop WebSocket."""
        logger.info("Stopping WebSocket...")
        self.running = False
        if self.ws:
            asyncio.create_task(self.ws.close())
    
    def get_latest_kline(self, symbol: str) -> Optional[Dict]:
        """Get most recent kline for symbol."""
        symbol_lower = symbol.lower()
        if symbol_lower in self.kline_buffer and self.kline_buffer[symbol_lower]:
            return self.kline_buffer[symbol_lower][-1]
        return None
    
    def get_klines(self, symbol: str, count: int = 50) -> List[Dict]:
        """Get recent klines for symbol."""
        symbol_lower = symbol.lower()
        if symbol_lower in self.kline_buffer:
            return list(self.kline_buffer[symbol_lower])[-count:]
        return []


# Example usage
async def example_callback(kline: Dict):
    """Example callback for new klines."""
    print(f"📊 {kline['symbol']} | Close: ${kline['close']:,.2f} | Vol: {kline['volume']:.0f}")


async def main():
    """Test WebSocket connection."""
    ws = BinanceWebSocket(
        symbols=["BTCUSDT", "ETHUSDT"],
        interval="1m",
        on_kline=example_callback,
    )
    
    try:
        await ws.start()
    except KeyboardInterrupt:
        print("\nStopping...")
        ws.stop()


if __name__ == "__main__":
    asyncio.run(main())
