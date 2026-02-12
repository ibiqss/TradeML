# -*- coding: utf-8 -*-
"""
Data fetcher: OHLCV candle data from exchange.
"""
from typing import Optional
from datetime import datetime

import pandas as pd
import ccxt

from .config import BotConfig


class DataFetcher:
    """Fetch and manage candle data."""
    
    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self.candles: Optional[pd.DataFrame] = None
    
    def fetch_candles(self, limit: int = 200) -> pd.DataFrame:
        """Fetch OHLCV data."""
        ohlcv = self.exchange.fetch_ohlcv(
            self.config.symbol,
            self.config.timeframe,
            limit=limit
        )
        
        df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        self.candles = df
        return df
    
    def get_last_price(self) -> float:
        """Get latest close price."""
        if self.candles is None or self.candles.empty:
            return 0.0
        return float(self.candles['close'].iloc[-1])
    
    def get_last_candle_time(self) -> Optional[datetime]:
        """Get timestamp of last candle."""
        if self.candles is None or len(self.candles) == 0:
            return None
        return self.candles.index[-1]
