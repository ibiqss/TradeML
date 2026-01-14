"""
Binance Data Fetcher Module

Fetches historical and real-time data from Binance API.
"""

import asyncio
from typing import List, Optional
from datetime import datetime, timedelta
from pathlib import Path
import csv
import os

try:
    from binance.client import Client
    from binance import AsyncClient
    BINANCE_AVAILABLE = True
except ImportError:
    BINANCE_AVAILABLE = False
    Client = None
    AsyncClient = None

from core.models import Bar, Tick


class BinanceDataFetcher:
    """
    Fetches historical OHLCV data from Binance.
    
    Features:
    - Historical kline data download
    - Real-time price updates
    - Auto-save to CSV
    """
    
    # Binance interval mappings
    INTERVALS = {
        '1m': '1m',
        '5m': '5m',
        '15m': '15m',
        '30m': '30m',
        '1h': '1h',
        '4h': '4h',
        '1d': '1d',
        '1w': '1w',
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = False,
    ):
        """
        Initialize Binance data fetcher.
        
        Args:
            api_key: Binance API key (optional for public endpoints)
            api_secret: Binance API secret
            testnet: Use testnet instead of mainnet
        """
        if not BINANCE_AVAILABLE:
            raise ImportError(
                "python-binance is not installed. "
                "Run: pip install python-binance"
            )
        
        # Try environment variables if not provided
        self.api_key = api_key or os.getenv('BINANCE_API_KEY', '')
        self.api_secret = api_secret or os.getenv('BINANCE_API_SECRET', '')
        self.testnet = testnet
        
        # Initialize client
        self._client = None
        self._async_client = None
    
    def connect(self) -> bool:
        """
        Connect to Binance API.
        
        Returns:
            True if connected successfully
        """
        try:
            if self.testnet:
                self._client = Client(
                    self.api_key,
                    self.api_secret,
                    testnet=True
                )
            else:
                self._client = Client(
                    self.api_key,
                    self.api_secret
                )
            
            # Test connection
            self._client.ping()
            print("✓ Connected to Binance API")
            return True
            
        except Exception as e:
            print(f"✗ Failed to connect to Binance: {e}")
            return False
    
    async def connect_async(self) -> bool:
        """Connect to Binance API (async)."""
        try:
            self._async_client = await AsyncClient.create(
                self.api_key,
                self.api_secret,
                testnet=self.testnet
            )
            return True
        except Exception as e:
            print(f"Failed to connect: {e}")
            return False
    
    async def disconnect_async(self) -> None:
        """Disconnect from Binance API (async)."""
        if self._async_client:
            await self._async_client.close_connection()
    
    def fetch_historical_klines(
        self,
        symbol: str,
        interval: str = '1h',
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Bar]:
        """
        Fetch historical kline/candlestick data.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            interval: Kline interval (1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w)
            start_date: Start date string (e.g., '2024-01-01')
            end_date: End date string
            limit: Max number of candles (max 1000 per request)
            
        Returns:
            List of Bar objects
        """
        if not self._client:
            raise RuntimeError("Not connected. Call connect() first.")
        
        binance_interval = self.INTERVALS.get(interval, '1h')
        
        # Build params
        params = {
            'symbol': symbol.upper(),
            'interval': binance_interval,
            'limit': limit,
        }
        
        if start_date:
            params['startTime'] = self._date_to_ms(start_date)
        if end_date:
            params['endTime'] = self._date_to_ms(end_date)
        
        # Fetch klines
        klines = self._client.get_klines(**params)
        
        # Convert to Bar objects
        bars = []
        for kline in klines:
            bar = Bar(
                symbol=symbol.upper(),
                timestamp=datetime.fromtimestamp(kline[0] / 1000),
                open=float(kline[1]),
                high=float(kline[2]),
                low=float(kline[3]),
                close=float(kline[4]),
                volume=float(kline[5]),
                timeframe=interval,
            )
            bars.append(bar)
        
        print(f"✓ Fetched {len(bars)} bars for {symbol} ({interval})")
        return bars
    
    def fetch_all_historical(
        self,
        symbol: str,
        interval: str = '1h',
        start_date: str = '2024-01-01',
        end_date: Optional[str] = None,
    ) -> List[Bar]:
        """
        Fetch all historical data between dates (handles pagination).
        
        Args:
            symbol: Trading pair
            interval: Kline interval
            start_date: Start date
            end_date: End date (defaults to now)
            
        Returns:
            List of all Bar objects
        """
        if not self._client:
            raise RuntimeError("Not connected. Call connect() first.")
        
        all_bars = []
        current_start = start_date
        
        while True:
            bars = self.fetch_historical_klines(
                symbol=symbol,
                interval=interval,
                start_date=current_start,
                end_date=end_date,
                limit=1000,
            )
            
            if not bars:
                break
            
            all_bars.extend(bars)
            
            # Check if we've reached the end
            if len(bars) < 1000:
                break
            
            # Move start to last bar timestamp + 1 interval
            last_timestamp = bars[-1].timestamp
            current_start = (last_timestamp + timedelta(hours=1)).strftime('%Y-%m-%d')
            
            # Rate limiting
            import time
            time.sleep(0.1)
        
        print(f"✓ Total: {len(all_bars)} bars fetched")
        return all_bars
    
    def save_to_csv(
        self,
        bars: List[Bar],
        filepath: str,
    ) -> None:
        """
        Save bars to CSV file.
        
        Args:
            bars: List of Bar objects
            filepath: Output file path
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'open', 'high', 'low', 'close', 'volume'
            ])
            
            for bar in bars:
                writer.writerow([
                    bar.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.volume,
                ])
        
        print(f"✓ Saved {len(bars)} bars to {filepath}")
    
    def get_current_price(self, symbol: str) -> float:
        """
        Get current price for symbol.
        
        Args:
            symbol: Trading pair
            
        Returns:
            Current price
        """
        if not self._client:
            raise RuntimeError("Not connected. Call connect() first.")
        
        ticker = self._client.get_symbol_ticker(symbol=symbol.upper())
        return float(ticker['price'])
    
    def get_all_symbols(self) -> List[str]:
        """Get all available trading symbols."""
        if not self._client:
            raise RuntimeError("Not connected. Call connect() first.")
        
        info = self._client.get_exchange_info()
        symbols = [s['symbol'] for s in info['symbols'] if s['status'] == 'TRADING']
        return symbols
    
    def get_usdt_pairs(self) -> List[str]:
        """Get all USDT trading pairs."""
        symbols = self.get_all_symbols()
        return [s for s in symbols if s.endswith('USDT')]
    
    def _date_to_ms(self, date_str: str) -> int:
        """Convert date string to milliseconds timestamp."""
        dt = datetime.strptime(date_str, '%Y-%m-%d')
        return int(dt.timestamp() * 1000)


def download_binance_data(
    symbols: List[str],
    interval: str = '1h',
    start_date: str = '2024-01-01',
    output_dir: str = 'data/historical',
) -> None:
    """
    Convenience function to download data for multiple symbols.
    
    Args:
        symbols: List of trading pairs
        interval: Kline interval
        start_date: Start date
        output_dir: Output directory
    """
    fetcher = BinanceDataFetcher()
    
    if not fetcher.connect():
        return
    
    for symbol in symbols:
        print(f"\n📊 Downloading {symbol}...")
        
        try:
            bars = fetcher.fetch_all_historical(
                symbol=symbol,
                interval=interval,
                start_date=start_date,
            )
            
            if bars:
                filepath = f"{output_dir}/{symbol}_{interval}.csv"
                fetcher.save_to_csv(bars, filepath)
                
        except Exception as e:
            print(f"✗ Error downloading {symbol}: {e}")
        
        # Rate limiting between symbols
        import time
        time.sleep(0.5)
    
    print("\n✓ Download complete!")


# CLI support
if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python binance_fetcher.py BTCUSDT [ETHUSDT ...]")
        print("       python binance_fetcher.py --all-usdt")
        sys.exit(1)
    
    if sys.argv[1] == '--all-usdt':
        fetcher = BinanceDataFetcher()
        if fetcher.connect():
            symbols = fetcher.get_usdt_pairs()[:20]  # Top 20
            download_binance_data(symbols)
    else:
        symbols = sys.argv[1:]
        download_binance_data(symbols)
