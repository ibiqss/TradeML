# -*- coding: utf-8 -*-
"""
Data fetcher: OHLCV candle data from exchange with retry logic.
"""
import time
from typing import Optional
from datetime import datetime

import pandas as pd
import ccxt

from .config import BotConfig, logger


class DataFetcher:
    """Fetch and manage candle data with exponential backoff retry."""
    
    MAX_RETRIES = 3
    BASE_DELAY = 1.0  # seconds
    
    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self.candles: Optional[pd.DataFrame] = None
    
    def fetch_candles(self, limit: int = 200) -> pd.DataFrame:
        """Fetch OHLCV data with exponential backoff retry.
        
        Raises after MAX_RETRIES failures so the main loop can handle it.
        """
        last_error = None
        
        for attempt in range(self.MAX_RETRIES):
            try:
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
                df = df.set_index('timestamp')
                
                self.candles = df
                return df
                
            except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
                last_error = e
                delay = self.BASE_DELAY * (2 ** attempt)
                logger.warning(
                    f"Data fetch failed (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
                
            except ccxt.ExchangeError as e:
                # Non-retryable exchange error
                logger.error(f"Exchange error (non-retryable): {e}")
                raise
        
        # All retries exhausted
        logger.error(f"Data fetch failed after {self.MAX_RETRIES} retries")
        raise last_error
    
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
