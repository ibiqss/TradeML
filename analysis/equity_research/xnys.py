"""XNYS session mapping and the frozen event timing contract."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd


ET = "America/New_York"


@lru_cache(maxsize=1)
def calendar():
    return xcals.get_calendar("XNYS")


def session_label(value: date | str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.normalize()


def sessions_in_range(start: date | str, end: date | str) -> pd.DatetimeIndex:
    return calendar().sessions_in_range(session_label(start), session_label(end))


def session_offset(session: date | str | pd.Timestamp, count: int) -> pd.Timestamp:
    return calendar().session_offset(session_label(session), count)


def session_open(session: date | str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(calendar().session_open(session_label(session)))


def session_close(session: date | str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(calendar().session_close(session_label(session)))


def expected_regular_minutes(session: date | str | pd.Timestamp) -> int:
    return int((session_close(session) - session_open(session)).total_seconds() // 60)


def local_time_utc(session: date | str | pd.Timestamp, hour: int, minute: int) -> pd.Timestamp:
    label = session_label(session)
    local = pd.Timestamp(
        year=label.year, month=label.month, day=label.day, hour=hour, minute=minute, tz=ET
    )
    return local.tz_convert("UTC")


@dataclass(frozen=True)
class EventTiming:
    decision_session: str | None
    cutoff_at_utc: str | None
    decision_at_utc: str | None
    entry_at_utc: str | None
    timing_bucket: str
    eligibility_status: str
    missing_data_reason: str | None


def map_acceptance_to_session(accepted_at_utc: str | pd.Timestamp) -> EventTiming:
    """Map a SEC acceptance timestamp without using future calendar information.

    Eligible acceptances start at the prior XNYS close and end at 09:15 ET on
    the decision session. An acceptance after a close is considered for the next
    session; weekend/holiday acceptances naturally map to the next session.
    """

    accepted = pd.Timestamp(accepted_at_utc)
    if accepted.tzinfo is None:
        accepted = accepted.tz_localize("UTC")
    else:
        accepted = accepted.tz_convert("UTC")
    local_day = accepted.tz_convert(ET).date()
    nearby = sessions_in_range(local_day - pd.Timedelta(days=10), local_day + pd.Timedelta(days=10))
    candidates = [s for s in nearby if session_close(s) <= accepted]
    if not candidates:
        return EventTiming(None, None, None, None, "unresolved", "EXCLUDED", "CALENDAR_UNRESOLVED")
    prior = candidates[-1]
    decision_session = session_offset(prior, 1)
    cutoff = local_time_utc(decision_session, 9, 15)
    decision = local_time_utc(decision_session, 9, 45)
    entry = local_time_utc(decision_session, 10, 0)
    if accepted <= cutoff:
        bucket = "postmarket" if accepted.date() == session_close(prior).date() else "premarket"
        return EventTiming(
            decision_session.date().isoformat(), cutoff.isoformat(), decision.isoformat(),
            entry.isoformat(), bucket, "ELIGIBLE", None,
        )

    # If acceptance is before/during the next close, it misses this event day.
    reason = "AFTER_0915_ET_OR_REGULAR_SESSION"
    return EventTiming(
        decision_session.date().isoformat(), cutoff.isoformat(), decision.isoformat(),
        entry.isoformat(), "late", "EXCLUDED", reason,
    )

