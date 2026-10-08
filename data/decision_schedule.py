"""One versioned clock for observed-receipt research and shadow decisions."""
from datetime import datetime, timedelta, timezone

VERSION = "observed_receipt_next_open_v1"


def entry_open(bar_open, available_at, latency_bars):
    if type(latency_bars) is not int or not 0 <= latency_bars <= 10000:
        raise ValueError("bounded integer entry latency required")
    def utc(value):
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError("decision schedule requires timezone-aware timestamps")
        return stamp.astimezone(timezone.utc)
    opened, observed = utc(bar_open), utc(available_at)
    if opened.minute or opened.second or opened.microsecond:
        raise ValueError("hourly candle open must align with UTC grid")
    closed = opened + timedelta(hours=1)
    if observed < closed:
        raise ValueError("observed receipt precedes closed candle")
    rounded = observed.replace(minute=0, second=0, microsecond=0)
    if observed != rounded:
        rounded += timedelta(hours=1)
    return (rounded + timedelta(hours=latency_bars)).isoformat()
