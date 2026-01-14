"""
Historical Data Feed Module

Loads historical OHLCV data for backtesting.
"""

from typing import List, Optional
from pathlib import Path
from datetime import datetime
import csv

from core.models import Bar


class HistoricalFeed:
    """
    Historical data feed for backtesting.
    
    Supports:
    - CSV files
    - Parquet files (if pyarrow installed)
    - Auto-detection of file format
    """
    
    def __init__(self, data_path: str = "data/historical"):
        """
        Initialize historical feed.
        
        Args:
            data_path: Base path for historical data files
        """
        self.data_path = Path(data_path)
        self._cache: dict[str, List[Bar]] = {}
    
    def load(
        self,
        symbol: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        timeframe: str = "1h",
    ) -> List[Bar]:
        """
        Load historical data for a symbol.
        
        Args:
            symbol: Trading symbol
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            timeframe: Data timeframe
            
        Returns:
            List of Bar objects
        """
        cache_key = f"{symbol}_{timeframe}"
        
        if cache_key in self._cache:
            bars = self._cache[cache_key]
        else:
            bars = self._load_from_file(symbol, timeframe)
            self._cache[cache_key] = bars
        
        # Filter by date range
        if start or end:
            bars = self._filter_by_date(bars, start, end)
        
        return bars
    
    def _load_from_file(self, symbol: str, timeframe: str) -> List[Bar]:
        """Load data from file."""
        # Try different file formats
        csv_path = self.data_path / f"{symbol}_{timeframe}.csv"
        parquet_path = self.data_path / f"{symbol}_{timeframe}.parquet"
        
        if csv_path.exists():
            return self._load_csv(csv_path, symbol, timeframe)
        elif parquet_path.exists():
            return self._load_parquet(parquet_path, symbol, timeframe)
        else:
            # Return sample data for development
            return self._generate_sample_data(symbol, timeframe)
    
    def _load_csv(self, path: Path, symbol: str, timeframe: str) -> List[Bar]:
        """Load data from CSV file."""
        bars = []
        
        with open(path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                bar = Bar(
                    symbol=symbol,
                    timestamp=self._parse_timestamp(row.get('timestamp', row.get('date', ''))),
                    open=float(row.get('open', 0)),
                    high=float(row.get('high', 0)),
                    low=float(row.get('low', 0)),
                    close=float(row.get('close', 0)),
                    volume=float(row.get('volume', 0)),
                    timeframe=timeframe,
                )
                bars.append(bar)
        
        return bars
    
    def _load_parquet(self, path: Path, symbol: str, timeframe: str) -> List[Bar]:
        """Load data from Parquet file."""
        try:
            import pandas as pd
            df = pd.read_parquet(path)
            
            bars = []
            for _, row in df.iterrows():
                bar = Bar(
                    symbol=symbol,
                    timestamp=row['timestamp'] if 'timestamp' in row else row.name,
                    open=float(row['open']),
                    high=float(row['high']),
                    low=float(row['low']),
                    close=float(row['close']),
                    volume=float(row.get('volume', 0)),
                    timeframe=timeframe,
                )
                bars.append(bar)
            
            return bars
        except ImportError:
            return []
    
    def _generate_sample_data(self, symbol: str, timeframe: str, count: int = 1000) -> List[Bar]:
        """Generate sample data for development/testing."""
        import random
        
        bars = []
        price = 100.0
        
        base_time = datetime(2024, 1, 1)
        
        for i in range(count):
            # Random walk
            change = random.uniform(-2, 2)
            open_price = price
            close_price = price + change
            high_price = max(open_price, close_price) + random.uniform(0, 1)
            low_price = min(open_price, close_price) - random.uniform(0, 1)
            volume = random.uniform(1000, 10000)
            
            bar = Bar(
                symbol=symbol,
                timestamp=base_time,
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                volume=volume,
                timeframe=timeframe,
            )
            bars.append(bar)
            
            price = close_price
            
            # Increment time based on timeframe
            if timeframe == "1m":
                from datetime import timedelta
                base_time += timedelta(minutes=1)
            elif timeframe == "1h":
                from datetime import timedelta
                base_time += timedelta(hours=1)
            elif timeframe == "1d":
                from datetime import timedelta
                base_time += timedelta(days=1)
        
        return bars
    
    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """Parse timestamp string to datetime."""
        formats = [
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%SZ",
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(timestamp_str, fmt)
            except ValueError:
                continue
        
        # Try parsing as Unix timestamp
        try:
            return datetime.fromtimestamp(float(timestamp_str))
        except (ValueError, OSError):
            return datetime.now()
    
    def _filter_by_date(
        self,
        bars: List[Bar],
        start: Optional[str],
        end: Optional[str]
    ) -> List[Bar]:
        """Filter bars by date range."""
        if start:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            bars = [b for b in bars if b.timestamp >= start_dt]
        
        if end:
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            bars = [b for b in bars if b.timestamp <= end_dt]
        
        return bars
    
    def clear_cache(self) -> None:
        """Clear data cache."""
        self._cache.clear()
