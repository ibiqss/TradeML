"""XIST session and leakage-safe KAP publication mapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd


LOCAL_TIMEZONE = "Europe/Istanbul"
DEFAULT_DECISION_BAR_MINUTES = 15


@lru_cache(maxsize=1)
def calendar():
    """Return the maintained XIST calendar shipped by exchange-calendars."""

    return xcals.get_calendar("XIST")


def _utc(value: str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return stamp.tz_convert("UTC")


def session_label(value: date | str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.normalize()


def session_open(session: date | str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(calendar().session_open(session_label(session)))


def session_close(session: date | str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(calendar().session_close(session_label(session)))


def next_session(value: date | str | pd.Timestamp, *, strictly_after: bool = False) -> pd.Timestamp:
    label = session_label(value)
    if strictly_after and calendar().is_session(label):
        return pd.Timestamp(calendar().session_offset(label, 1))
    return pd.Timestamp(calendar().date_to_session(label, direction="next"))


@dataclass(frozen=True)
class EventTiming:
    effective_session_date: str
    decision_at_utc: str
    earliest_fill_at_utc: str
    timing_bucket: str
    deferred_to_next_session: bool
    bar_minutes: int
    mapping_rule: str = "FIRST_CLOSED_BAR_STRICTLY_AFTER_PUBLICATION_V1"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _first_session_decision(session: pd.Timestamp, bar_minutes: int) -> pd.Timestamp:
    return session_open(session) + pd.Timedelta(minutes=bar_minutes)


def _strict_next_bar_boundary(
    published: pd.Timestamp,
    opened: pd.Timestamp,
    bar_minutes: int,
) -> pd.Timestamp:
    elapsed_minutes = (published - opened).total_seconds() / 60.0
    completed_bars = int(elapsed_minutes // bar_minutes)
    return opened + pd.Timedelta(minutes=(completed_bars + 1) * bar_minutes)


def map_publication_to_session(
    published_at: str | pd.Timestamp,
    *,
    bar_minutes: int = DEFAULT_DECISION_BAR_MINUTES,
) -> EventTiming:
    """Map a KAP publication to the first leakage-safe BIST decision boundary.

    `exchange_calendars` models regular trading and excludes the auctions, which
    is exactly the V1 fill policy.  The decision boundary is strictly later than
    publication.  A boundary at the continuous close is not treated as a fill.
    """

    if bar_minutes <= 0 or 60 % bar_minutes != 0:
        raise ValueError("bar_minutes must be a positive divisor of 60")

    published = _utc(published_at)
    local_day = published.tz_convert(LOCAL_TIMEZONE).date()
    label = session_label(local_day)

    if not calendar().is_session(label):
        target = next_session(label)
        decision = _first_session_decision(target, bar_minutes)
        return EventTiming(
            effective_session_date=target.date().isoformat(),
            decision_at_utc=decision.isoformat(),
            earliest_fill_at_utc=decision.isoformat(),
            timing_bucket="non_session",
            deferred_to_next_session=True,
            bar_minutes=bar_minutes,
        )

    opened = session_open(label)
    closed = session_close(label)
    if published < opened:
        decision = _first_session_decision(label, bar_minutes)
        local_time = published.tz_convert(LOCAL_TIMEZONE).time()
        bucket = "opening_auction" if local_time.hour == 9 and local_time.minute >= 40 else "pre_session"
        return EventTiming(
            effective_session_date=label.date().isoformat(),
            decision_at_utc=decision.isoformat(),
            earliest_fill_at_utc=decision.isoformat(),
            timing_bucket=bucket,
            deferred_to_next_session=False,
            bar_minutes=bar_minutes,
        )

    if published < closed:
        decision = _strict_next_bar_boundary(published, opened, bar_minutes)
        if decision < closed:
            return EventTiming(
                effective_session_date=label.date().isoformat(),
                decision_at_utc=decision.isoformat(),
                earliest_fill_at_utc=decision.isoformat(),
                timing_bucket="continuous_session",
                deferred_to_next_session=False,
                bar_minutes=bar_minutes,
            )
        bucket = "late_session_deferred"
    else:
        bucket = "post_session"

    target = next_session(label, strictly_after=True)
    decision = _first_session_decision(target, bar_minutes)
    return EventTiming(
        effective_session_date=target.date().isoformat(),
        decision_at_utc=decision.isoformat(),
        earliest_fill_at_utc=decision.isoformat(),
        timing_bucket=bucket,
        deferred_to_next_session=True,
        bar_minutes=bar_minutes,
    )

