"""Research-only point-in-time context contract; no signals, fits or execution.

Adapters must supply actual availability timestamps. Candle close alone does
not prove when a context source was published. Missing inputs remain unknown.
"""
from dataclasses import dataclass
import math
from typing import Mapping

import pandas as pd


FAMILIES = {
    'LONG_FROZEN_CORE_69K': 'structure_expansion_long',
    'LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER': 'barrier_path_long',
    'LONG_TRANSITION_BARRIER_PATH_CLASSIFIER': 'barrier_path_long',
    'SHORT_70K_SIDEWAYS_FEATURE_GUARD': 'return_ranker_short',
    'SHORT_70K_TARGETED_CAUSAL_RANKER': 'return_ranker_short',
}
SYMBOLS = ('BTC', 'ETH', 'SOL')


def utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError('Explicit timezone-aware timestamp required')
    return stamp.tz_convert('UTC')


@dataclass(frozen=True)
class Observation:
    value: float
    observed_at: object
    available_at: object
    source_hash: str

    def __post_init__(self):
        observed, available = utc(self.observed_at), utc(self.available_at)
        if observed > available:
            raise ValueError('Observation cannot precede its information interval end')
        if not math.isfinite(self.value):
            raise ValueError('Non-finite observation')
        if len(self.source_hash) != 64 or any(c not in '0123456789abcdef' for c in self.source_hash):
            raise ValueError('Immutable source SHA-256 required')
        object.__setattr__(self, 'observed_at', observed)
        object.__setattr__(self, 'available_at', available)


def snapshot(candidate_id: str, symbol: str, decision_at, inputs: Mapping[str, Observation],
             required_max_age: Mapping[str, pd.Timedelta]):
    """Validate a declared context schema, without interpreting it as alpha.

    Freshness uses observation time, not ingestion time. No implicit forward
    fill, per-coin thresholds, neutral missing values or live approval.
    """
    if candidate_id not in FAMILIES or symbol not in SYMBOLS:
        raise ValueError('Unknown candidate or symbol')
    if not required_max_age:
        raise ValueError('Explicit nonempty required context schema needed')
    when = utc(decision_at)
    values, lineage, issues = {}, {}, []
    for name, age in required_max_age.items():
        age = pd.Timedelta(age)
        if pd.isna(age) or age <= pd.Timedelta(0):
            raise ValueError('Positive finite freshness bound required')
        item = inputs.get(name)
        if item is None:
            issues.append(f'{name}:MISSING')
            continue
        lineage[name] = dict(source_hash=item.source_hash, observed_at=item.observed_at.isoformat(),
                             available_at=item.available_at.isoformat())
        if item.available_at > when:
            issues.append(f'{name}:NOT_YET_AVAILABLE')
        elif when - item.observed_at > age:
            issues.append(f'{name}:STALE')
        else:
            values[name] = item.value
    return dict(schema_version='shared_context_v1', candidate_id=candidate_id,
                mechanism_family=FAMILIES[candidate_id], symbol=symbol,
                decision_at=when.isoformat(), status='NON_COMPARABLE' if issues else 'CONTEXT_AVAILABLE',
                values=values, lineage=lineage, issues=issues,
                observation_permission='NOT_EVALUATED', live_eligibility='BLOCKED')


def price_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Closed 1h OHLCV features, indexed by interval END (not publication).

    Pure trailing arithmetic. Gaps and malformed OHLCV fail rather than being
    forward-filled. These features alone do not certify source availability.
    """
    frame = bars.copy()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError('UTC-aware open-time index required')
    if len(frame) < 2 or not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError('Ordered unique bars required')
    if not (frame.index.to_series().diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise ValueError('Incomplete 1h candle continuity')
    needed = ['open', 'high', 'low', 'close', 'volume']
    raw = frame[needed]
    if not raw.map(lambda x: isinstance(x, (int, float)) and math.isfinite(x)).all().all():
        raise ValueError('Finite OHLCV required')
    if (raw[['open','high','low','close']] <= 0).any().any() or (raw.volume < 0).any():
        raise ValueError('Invalid OHLCV sign')
    if ((raw.high < raw[['open','close','low']].max(axis=1)) |
        (raw.low > raw[['open','close','high']].min(axis=1))).any():
        raise ValueError('Inconsistent candle envelope')
    c = raw.close
    tr = pd.concat([raw.high-raw.low, (raw.high-c.shift()).abs(),
                    (raw.low-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    travel = c.diff().abs().rolling(24, min_periods=24).sum().replace(0, float('nan'))
    out = pd.DataFrame({
        'return_24': c / c.shift(24) - 1,
        'efficiency_24': (c-c.shift(24)).abs() / travel,
        'distance_mean24_atr': (c-c.rolling(24, min_periods=24).mean()) / atr.replace(0,float('nan')),
        'range_expansion': tr / atr.shift().replace(0,float('nan')),
    }, index=frame.index)
    out.index = out.index.tz_convert('UTC') + pd.Timedelta(hours=1)
    out.index.name = 'observed_at'
    return out


def peer_features(features: Mapping[str, pd.DataFrame]):
    """Same-timestamp three-coin context. A missing peer invalidates the basket."""
    if set(features) != set(SYMBOLS):
        raise ValueError('BTC/ETH/SOL required; no silent universe reduction')
    for frame in features.values():
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None or frame.index.has_duplicates:
            raise ValueError('Unique timezone-aware peer timestamps required')
    returns = pd.concat({s: features[s]['return_24'] for s in SYMBOLS}, axis=1)
    complete = returns.notna().all(axis=1)
    basket = returns.mean(axis=1).where(complete)
    breadth = returns.gt(0).mean(axis=1).where(complete)
    return {s: pd.DataFrame({'peer_basket_return_24': basket,
                            'relative_strength_24': returns[s]-basket,
                            'positive_breadth': breadth}) for s in SYMBOLS}
