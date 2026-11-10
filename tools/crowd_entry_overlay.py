"""Entry-only price rejection overlay; no execution or admission decisions.

Hourly timestamps are *close* times, on the hour, and timezone-aware.  A
daily bar labeled D contains closes in (D - 24 hours, D], representing
the UTC trading day [D - 24 hours, D).  The caller is responsible for
supplying only data actually available at D, including any publication delay.
These helpers do not validate exchange provenance, run a book, or grant
research or shadow approval.
"""

import numpy as np
import pandas as pd


def _utc_index(index, name):
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError(f"{name} must have a timezone-aware DatetimeIndex")
    if index.hasnans:
        raise ValueError(f"{name} index contains NaT")
    return index.tz_convert("UTC")


def _daily_index(index, name):
    index = _utc_index(index, name)
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be unique and increasing")
    if not (index == index.normalize()).all():
        raise ValueError(f"{name} index must be at 00:00 UTC")
    return index


def price_rejection(hourly):
    """Return daily `long`, `short`, `valid` booleans indexed by decision UTC.

    Each of the two compared days must contain exactly the 24 expected unique
    hourly close timestamps and finite, positive, internally consistent OHLC.
    Invalid or missing days block both directions, and equality never confirms.
    Missing entire days are included as invalid; a partially supplied final day
    remains invalid. Input order is immaterial and duplicate hours invalidate
    their day. The previous day's bar is never filled across a gap.
    """
    if not isinstance(hourly, pd.DataFrame):
        raise TypeError("hourly must be a DataFrame")
    columns = ["open", "high", "low", "close"]
    if not hourly.columns.is_unique or not set(columns).issubset(hourly.columns):
        raise ValueError("hourly must have unique open, high, low, close columns")
    frame = hourly.loc[:, columns].copy()
    frame.index = _utc_index(frame.index, "hourly")
    if frame.empty:
        return pd.DataFrame(index=frame.index, columns=["long", "short", "valid"], dtype=bool)
    frame = frame.apply(pd.to_numeric, errors="coerce").sort_index()
    days = pd.date_range(frame.index.min().ceil("D"), frame.index.max().ceil("D"), freq="D")
    daily = pd.DataFrame(index=days, columns=["high", "low", "close"], dtype=float)
    valid = pd.Series(False, index=days, dtype=bool)
    for day, bars in frame.groupby(frame.index.ceil("D"), sort=True):
        expected = pd.date_range(day - pd.Timedelta(hours=23), day, freq="h")
        if len(bars) != 24 or not bars.index.equals(expected):
            continue
        values = bars.to_numpy(dtype=float)
        if not np.isfinite(values).all() or not (values > 0).all():
            continue
        if not ((bars["high"] >= bars[["open", "close", "low"]].max(axis=1)).all()
                and (bars["low"] <= bars[["open", "close", "high"]].min(axis=1)).all()):
            continue
        daily.loc[day] = [bars["high"].max(), bars["low"].min(), bars["close"].iloc[-1]]
        valid.loc[day] = True
    both_valid = valid & valid.shift(1, fill_value=False)
    reference_high = daily["high"].shift(1)
    reference_low = daily["low"].shift(1)
    return pd.DataFrame({
        "long": both_valid & (daily["low"] < reference_low) & (daily["close"] > reference_low),
        "short": both_valid & (daily["high"] > reference_high) & (daily["close"] < reference_high),
        "valid": both_valid,
    }, index=days)


def gate_episodes(baseline, confirmation):
    """Gate whole baseline episodes and return weight, episode_start, verdict.

    Inputs are daily UTC-indexed series/dataframes. Baseline must include its
    uninterrupted warmup from a known flat state: the first nonzero target is
    treated as an entry. Same-sign sizing changes follow the baseline exactly
    only if that episode was accepted. Flips start a new episode; flat resets
    the state. Missing/invalid confirmation blocks entry, never enables a late
    entry. The verdict persists for each episode and is None while flat.
    """
    if not isinstance(baseline, pd.Series):
        raise TypeError("baseline must be a Series")
    baseline = baseline.copy()
    baseline.index = _daily_index(baseline.index, "baseline")
    if len(baseline) > 1 and not (baseline.index[1:] - baseline.index[:-1] == pd.Timedelta(days=1)).all():
        raise ValueError("baseline must have every daily decision, including warmup")
    baseline = pd.to_numeric(baseline, errors="raise")
    if not np.isfinite(baseline.to_numpy(dtype=float)).all():
        raise ValueError("baseline targets must be finite")
    if not isinstance(confirmation, pd.DataFrame):
        raise TypeError("confirmation must be a DataFrame")
    if not confirmation.columns.is_unique or not {"long", "short", "valid"}.issubset(confirmation.columns):
        raise ValueError("confirmation must have unique long, short, valid columns")
    confirmation = confirmation.loc[:, ["long", "short", "valid"]].copy()
    confirmation.index = _daily_index(confirmation.index, "confirmation")
    for column in confirmation:
        if not confirmation[column].dropna().map(lambda x: isinstance(x, (bool, np.bool_))).all():
            raise ValueError("confirmation values must be boolean or missing")
    confirmation = confirmation.reindex(baseline.index)
    weights, starts, verdicts = [], [], []
    previous_sign = 0
    verdict = None
    for value, (_, row) in zip(baseline, confirmation.iterrows()):
        sign = int(np.sign(value))
        start = sign != 0 and sign != previous_sign
        if sign == 0:
            verdict = None
        elif start:
            direction = "long" if sign > 0 else "short"
            if pd.isna(row["valid"]) or not row["valid"] or pd.isna(row[direction]):
                verdict = "blocked_missing"
            elif row[direction]:
                verdict = "accepted"
            else:
                verdict = "blocked_confirmation"
        weights.append(value if verdict == "accepted" else 0.0)
        starts.append(start)
        verdicts.append(verdict)
        previous_sign = sign
    return pd.DataFrame({"weight": weights, "episode_start": starts, "episode_verdict": verdicts}, index=baseline.index)
