"""Versioned, restart-safe closed-bar entry clock shared by bundle and paper runtime."""
from datetime import datetime, timedelta, timezone
import re

VERSION = "closed_bar_delayed_entry_v1"


def entry_due_at(signal_time: str, timeframe: str, latency: int) -> str:
    if type(latency) is not int or not 0 <= latency <= 168:
        raise ValueError("entry latency must be an integer in [0, 168]")
    match = re.fullmatch(r"([1-9][0-9]*)(m|h|d)", timeframe)
    if not match:
        raise ValueError("unsupported entry timeframe")
    stamp = datetime.fromisoformat(str(signal_time).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("signal timestamp must include timezone")
    seconds = int(match[1]) * {"m": 60, "h": 3600, "d": 86400}[match[2]]
    return (stamp.astimezone(timezone.utc) + timedelta(seconds=seconds * (latency + 1))).isoformat()


def validate_schedule(profile: dict, parameters: dict) -> None:
    latency = profile.get("entry_latency_bars", 0)
    if type(latency) is not int or not 0 <= latency <= 168:
        raise ValueError("invalid entry latency")
    if latency and parameters.get("entry_schedule_version") != VERSION:
        raise ValueError("delayed entry requires versioned entry schedule")
    entry_due_at("2000-01-01T00:00:00+00:00", profile.get("timeframe", ""), latency)
