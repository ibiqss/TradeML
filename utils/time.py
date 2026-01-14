"""
Time Utilities Module

Timestamp utilities and timezone handling.
"""

from datetime import datetime, timezone, timedelta
from typing import Optional, Union


def utc_now() -> datetime:
    """Get current UTC datetime."""
    return datetime.now(timezone.utc)


def to_utc(dt: datetime) -> datetime:
    """
    Convert datetime to UTC.
    
    Args:
        dt: Datetime to convert
        
    Returns:
        UTC datetime
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def from_timestamp(ts: Union[int, float]) -> datetime:
    """
    Convert Unix timestamp to UTC datetime.
    
    Args:
        ts: Unix timestamp (seconds or milliseconds)
        
    Returns:
        UTC datetime
    """
    # Handle milliseconds
    if ts > 1e12:
        ts = ts / 1000
    
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def to_timestamp(dt: datetime) -> int:
    """
    Convert datetime to Unix timestamp (milliseconds).
    
    Args:
        dt: Datetime to convert
        
    Returns:
        Unix timestamp in milliseconds
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def parse_datetime(dt_str: str) -> Optional[datetime]:
    """
    Parse datetime string in various formats.
    
    Args:
        dt_str: Datetime string
        
    Returns:
        Parsed datetime or None
    """
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%d",
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(dt_str, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    
    return None


def format_datetime(dt: datetime, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    Format datetime to string.
    
    Args:
        dt: Datetime to format
        format_str: Output format
        
    Returns:
        Formatted string
    """
    return dt.strftime(format_str)


def get_interval_start(dt: datetime, interval: str) -> datetime:
    """
    Get the start of the interval containing the datetime.
    
    Args:
        dt: Datetime
        interval: Interval string (1m, 5m, 15m, 1h, 4h, 1d)
        
    Returns:
        Interval start datetime
    """
    interval_minutes = {
        "1m": 1,
        "5m": 5,
        "15m": 15,
        "30m": 30,
        "1h": 60,
        "4h": 240,
        "1d": 1440,
    }
    
    minutes = interval_minutes.get(interval, 60)
    
    # Calculate start of interval
    total_minutes = dt.hour * 60 + dt.minute
    interval_start_minutes = (total_minutes // minutes) * minutes
    
    hour = interval_start_minutes // 60
    minute = interval_start_minutes % 60
    
    return dt.replace(hour=hour, minute=minute, second=0, microsecond=0)


def get_interval_end(dt: datetime, interval: str) -> datetime:
    """
    Get the end of the interval containing the datetime.
    
    Args:
        dt: Datetime
        interval: Interval string
        
    Returns:
        Interval end datetime
    """
    interval_minutes = {
        "1m": 1,
        "5m": 5,
        "15m": 15,
        "30m": 30,
        "1h": 60,
        "4h": 240,
        "1d": 1440,
    }
    
    minutes = interval_minutes.get(interval, 60)
    start = get_interval_start(dt, interval)
    
    return start + timedelta(minutes=minutes)


def is_market_open(dt: Optional[datetime] = None, market: str = "crypto") -> bool:
    """
    Check if market is open.
    
    Args:
        dt: Datetime to check (default: now)
        market: Market type (crypto, nasdaq, bist)
        
    Returns:
        True if market is open
    """
    if dt is None:
        dt = utc_now()
    
    if market == "crypto":
        return True  # 24/7
    
    elif market == "nasdaq":
        # NYSE/NASDAQ: 9:30 AM - 4:00 PM ET (14:30 - 21:00 UTC)
        weekday = dt.weekday()
        if weekday >= 5:  # Weekend
            return False
        hour = dt.hour
        minute = dt.minute
        time_total = hour * 60 + minute
        return 14 * 60 + 30 <= time_total < 21 * 60
    
    elif market == "bist":
        # BIST: 10:00 AM - 6:00 PM Turkey time (07:00 - 15:00 UTC in winter)
        weekday = dt.weekday()
        if weekday >= 5:  # Weekend
            return False
        hour = dt.hour
        return 7 <= hour < 15
    
    return True
