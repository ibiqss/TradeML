"""
Data Collector - Fetch Historical Data from Binance

Downloads OHLCV data for training ML models.
"""

import ccxt
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCollector:
    """
    Fetch historical OHLCV data from Binance.
    """
    
    def __init__(self):
        self.exchange = ccxt.binance({
            'enableRateLimit': True,
        })
    
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = '5m',
        days: int = 180,  # 6 months
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data.
        
        Args:
            symbol: Trading pair (e.g., 'BTC/USDT')
            timeframe: Candle interval
            days: Number of days to fetch
        """
        logger.info(f"Fetching {symbol} {timeframe} data for {days} days...")
        
        all_data = []
        since = self.exchange.parse8601(
            (datetime.now() - timedelta(days=days)).isoformat()
        )
        
        while True:
            try:
                ohlcv = self.exchange.fetch_ohlcv(
                    symbol, 
                    timeframe, 
                    since=since,
                    limit=1000,
                )
                
                if not ohlcv:
                    break
                
                all_data.extend(ohlcv)
                since = ohlcv[-1][0] + 1
                
                logger.info(f"Fetched {len(all_data)} candles so far...")
                
                # Rate limiting
                time.sleep(0.5)
                
                # Check if we've reached current time
                if ohlcv[-1][0] > datetime.now().timestamp() * 1000 - 300000:
                    break
                    
            except Exception as e:
                logger.error(f"Error fetching: {e}")
                time.sleep(5)
                continue
        
        # Convert to DataFrame
        df = pd.DataFrame(all_data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume'
        ])
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Total: {len(df)} candles from {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        return df
    
    def fetch_multiple(
        self,
        symbols: list,
        timeframe: str = '5m',
        days: int = 180,
        output_dir: str = 'data/historical',
    ):
        """Fetch data for multiple symbols."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        for symbol in symbols:
            df = self.fetch_ohlcv(symbol, timeframe, days)
            
            # Save
            filename = f"{symbol.replace('/', '_')}_{timeframe}_{days}d.csv"
            filepath = Path(output_dir) / filename
            df.to_csv(filepath, index=False)
            
            logger.info(f"Saved: {filepath}")
        
        logger.info("All data fetched!")


def main():
    """Fetch training data."""
    collector = DataCollector()
    
    collector.fetch_multiple(
        symbols=['BTC/USDT', 'ETH/USDT'],
        timeframe='5m',
        days=180,  # 6 months
    )


if __name__ == "__main__":
    main()
