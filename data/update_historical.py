"""
Update historical data from Binance API.

Usage:
    python update_historical.py
"""

import ccxt
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def update_historical_data(
    symbol: str = "BTCUSDT",
    intervals: list = ["1m", "3m", "5m"],
    days: int = 7,
    output_dir: str = "data/historical"
):
    """Download recent historical data from Binance."""
    
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {'defaultType': 'future'}
    })
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    since = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
    
    for interval in intervals:
        try:
            logger.info(f"Fetching {symbol} {interval}...")
            
            all_candles = []
            current_since = since
            
            while True:
                candles = exchange.fetch_ohlcv(
                    symbol.replace("USDT", "/USDT"),
                    timeframe=interval,
                    since=current_since,
                    limit=1000
                )
                
                if not candles:
                    break
                
                all_candles.extend(candles)
                current_since = candles[-1][0] + 1
                
                if len(candles) < 1000:
                    break
                    
                logger.info(f"  Fetched {len(all_candles)} candles so far...")
            
            # Create DataFrame
            df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
            
            # Save
            filename = f"{symbol}_{interval}.csv"
            filepath = output_path / filename
            df.to_csv(filepath, index=False)
            
            logger.info(f"✅ Saved {len(df)} candles to {filepath}")
            logger.info(f"   Range: {df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}")
            
        except Exception as e:
            logger.error(f"❌ Error fetching {symbol} {interval}: {e}")


if __name__ == "__main__":
    symbols = ["BTCUSDT", "ETHUSDT"]
    intervals = ["1m", "3m", "5m"]
    
    for symbol in symbols:
        update_historical_data(symbol, intervals, days=7)
    
    print("\n✅ Data update complete!")
