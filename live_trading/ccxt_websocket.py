# -*- coding: utf-8 -*-
"""
CCXT Pro WebSocket Manager

Modern WebSocket manager using CCXT Pro for reliable connections.
Supports multiple symbols and timeframes with auto-reconnection.
"""

import asyncio
import pandas as pd
from typing import Dict, List, Optional, Callable
from collections import deque
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class CCXTWebSocketManager:
    """
    WebSocket manager using CCXT Pro.
    
    Features:
    - Auto-reconnection
    - Rate limiting
    - Multiple timeframes
    - Clean async API
    """
    
    def __init__(
        self,
        symbols: List[str],
        timeframes: List[str] = ["15m", "1h"],
        exchange_id: str = "binance",
        testnet: bool = False,
        buffer_size: int = 200,
    ):
        self.symbols = [s.replace("USDT", "/USDT") for s in symbols]
        self.timeframes = timeframes
        self.exchange_id = exchange_id
        self.testnet = testnet
        self.buffer_size = buffer_size
        
        self.exchange = None
        self.running = False
        
        # Data buffers: {symbol: {timeframe: deque}}
        self.buffers: Dict[str, Dict[str, deque]] = {}
        for symbol in self.symbols:
            self.buffers[symbol] = {}
            for tf in self.timeframes:
                self.buffers[symbol][tf] = deque(maxlen=buffer_size)
        
        # Callbacks
        self.on_candle_callbacks: List[Callable] = []
        
        logger.info(f"✅ CCXT WebSocket Manager: {self.symbols} x {self.timeframes}")
    
    async def initialize(self, api_key: str = None, secret: str = None):
        """Initialize exchange connection."""
        import ccxt.pro as ccxtpro
        
        config = {
            'enableRateLimit': True,
            'options': {'defaultType': 'future'},
        }
        
        if api_key and secret:
            config['apiKey'] = api_key
            config['secret'] = secret
        
        if self.testnet:
            config['options']['sandboxMode'] = True
        
        if self.exchange_id == "binance":
            self.exchange = ccxtpro.binance(config)
        else:
            ExchangeClass = getattr(ccxtpro, self.exchange_id)
            self.exchange = ExchangeClass(config)
        
        logger.info(f"✅ Exchange initialized: {self.exchange_id}")
    
    def add_candle_callback(self, callback: Callable):
        """Add callback for new candles."""
        self.on_candle_callbacks.append(callback)
    
    async def _watch_ohlcv(self, symbol: str, timeframe: str):
        """Watch OHLCV for a single symbol/timeframe."""
        logger.info(f"📡 Watching {symbol} {timeframe}")
        
        while self.running:
            try:
                ohlcv = await self.exchange.watch_ohlcv(symbol, timeframe)
                
                if ohlcv:
                    # Get latest candle
                    candle = ohlcv[-1]
                    kline = {
                        'symbol': symbol,
                        'timeframe': timeframe,
                        'timestamp': datetime.fromtimestamp(candle[0] / 1000),
                        'open': candle[1],
                        'high': candle[2],
                        'low': candle[3],
                        'close': candle[4],
                        'volume': candle[5],
                    }
                    
                    # Store
                    self.buffers[symbol][timeframe].append(kline)
                    
                    # Callbacks
                    for callback in self.on_candle_callbacks:
                        try:
                            if asyncio.iscoroutinefunction(callback):
                                await callback(kline)
                            else:
                                callback(kline)
                        except Exception as e:
                            logger.error(f"Callback error: {e}")
                            
            except Exception as e:
                logger.error(f"Error watching {symbol} {timeframe}: {e}")
                await asyncio.sleep(1)  # CCXT Pro auto-reconnects
    
    async def start(self):
        """Start watching all symbols and timeframes."""
        self.running = True
        
        tasks = []
        for symbol in self.symbols:
            for tf in self.timeframes:
                task = asyncio.create_task(self._watch_ohlcv(symbol, tf))
                tasks.append(task)
        
        logger.info(f"🚀 Started {len(tasks)} OHLCV streams")
        
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("Streams cancelled")
    
    async def stop(self):
        """Stop all streams."""
        self.running = False
        if self.exchange:
            await self.exchange.close()
        logger.info("🛑 WebSocket manager stopped")
    
    def get_df(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Get DataFrame for symbol/timeframe."""
        symbol = symbol.replace("USDT", "/USDT")
        
        if symbol not in self.buffers or timeframe not in self.buffers[symbol]:
            return None
        
        buffer = self.buffers[symbol][timeframe]
        if len(buffer) < 20:
            return None
        
        df = pd.DataFrame(list(buffer))
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    
    def get_latest_price(self, symbol: str) -> Optional[float]:
        """Get latest price from fastest timeframe."""
        symbol = symbol.replace("USDT", "/USDT")
        
        if symbol not in self.buffers:
            return None
        
        for tf in self.timeframes:
            buffer = self.buffers[symbol].get(tf, [])
            if buffer:
                return buffer[-1]['close']
        
        return None
    
    async def load_historical(self, lookback: int = 200):
        """Load historical candles for all symbols/timeframes."""
        for symbol in self.symbols:
            for tf in self.timeframes:
                try:
                    ohlcv = await self.exchange.fetch_ohlcv(symbol, tf, limit=lookback)
                    
                    for candle in ohlcv:
                        kline = {
                            'symbol': symbol,
                            'timeframe': tf,
                            'timestamp': datetime.fromtimestamp(candle[0] / 1000),
                            'open': candle[1],
                            'high': candle[2],
                            'low': candle[3],
                            'close': candle[4],
                            'volume': candle[5],
                        }
                        self.buffers[symbol][tf].append(kline)
                    
                    logger.info(f"📊 Loaded {len(ohlcv)} candles: {symbol} {tf}")
                    
                except Exception as e:
                    logger.error(f"Failed to load {symbol} {tf}: {e}")
                
                await asyncio.sleep(0.2)  # Rate limit


# Test
async def test_ccxt_ws():
    """Test CCXT WebSocket manager."""
    manager = CCXTWebSocketManager(
        symbols=["BTCUSDT"],
        timeframes=["15m", "1h"],
    )
    
    await manager.initialize()
    await manager.load_historical(50)
    
    def on_candle(kline):
        print(f"📊 {kline['symbol']} {kline['timeframe']} | ${kline['close']:,.2f}")
    
    manager.add_candle_callback(on_candle)
    
    try:
        await manager.start()
    except KeyboardInterrupt:
        await manager.stop()


if __name__ == "__main__":
    asyncio.run(test_ccxt_ws())
