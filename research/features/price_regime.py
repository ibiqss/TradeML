"""Fixed, causal hourly price regimes on the SOURCE asset's native clock.

These are context, not signals, forecasts, fitted clusters or admission evidence.
Never roll a peer's forward-filled prices on the recipient's decision clock.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json

import numpy as np
import pandas as pd

KIND = "price_regime_1h"
FIELDS = ("direction_code", "volatility_code", "regime_code")
HISTORY = 745
LABELS = {
    0: "DOWN_NORMAL", 1: "DOWN_HIGH", 2: "NEUTRAL_TRANSITION_NORMAL",
    3: "NEUTRAL_TRANSITION_HIGH", 4: "UP_NORMAL", 5: "UP_HIGH",
}


def contract():
    """A fresh serializable specification; no mutable global policy object."""
    return dict(schema_version="fixed_price_regime_v1", timeframe="1h",
        price="native_closed_ohlcv_close", return_basis="simple_pct_change",
        trend_fast_bars=24, trend_slow_bars=168, trend_slope_lag_bars=24,
        trend_volatility_bars=168, trend_volatility_scale_hours=24,
        trend_threshold=0.5, trend_confirmation_bars=3,
        volatility_bars=24, volatility_reference_bars=720,
        volatility_reference="previous_720_volatility_values_excluding_current",
        volatility_high_threshold=1.5, std_ddof=1, required_contiguous_closes=HISTORY,
        direction_codes={"DOWN": -1, "NEUTRAL_TRANSITION": 0, "UP": 1},
        volatility_codes={"NORMAL": 0, "HIGH": 1},
        labels={str(k): v for k, v in LABELS.items()}, unknown="null_blocks_entry",
        availability="maximum_receipt_of_all_745_dependency_closes",
        provenance="contract_and_exact_dependency_window", fitted=False)


def contract_hash():
    return hashlib.sha256(json.dumps(contract(), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def numeric_regimes(source):
    """Vectorized production calculation; all fields wait for complete history."""
    if source.empty:
        return pd.DataFrame(columns=[*FIELDS, "trend_score", "volatility_ratio", "reason"])
    close = pd.Series([float(v) if not isinstance(v, (bool, np.bool_)) and
                       isinstance(v, (int, float, np.number)) else np.nan
                       for v in source.value], dtype=float)
    close = close.where(np.isfinite(close) & (close > 0))
    observed = pd.DatetimeIndex(source.observed_at)
    times = np.array([pd.Timestamp(t).value for t in observed], dtype=np.int64)
    # Check every edge, not merely the last two bars or a compressed row count.
    good_edge = pd.Series(np.r_[True, np.diff(times) == 3600 * 10**9])
    on_grid = pd.Series(times % (3600 * 10**9) == 0)
    full = close.rolling(HISTORY).count().eq(HISTORY)
    continuous = good_edge.rolling(HISTORY - 1).sum().eq(HISTORY - 1)
    continuous &= on_grid.rolling(HISTORY).sum().eq(HISTORY)
    returns = close.pct_change(fill_method=None)
    fast, slow = close.rolling(24).mean(), close.rolling(168).mean()
    daily_vol = returns.rolling(168).std(ddof=1) * np.sqrt(24.)
    trend = (fast / slow - 1.) / daily_vol.where(daily_vol > 0)
    up = trend.ge(.5) & fast.gt(fast.shift(24))
    down = trend.le(-.5) & fast.lt(fast.shift(24))
    direction = up.rolling(3).sum().eq(3).astype(float) - down.rolling(3).sum().eq(3).astype(float)
    vol = returns.rolling(24).std(ddof=1)
    baseline = vol.shift(1).rolling(720).mean()
    ratio = vol / baseline.where(baseline > 0)
    valid = full & continuous & np.isfinite(trend) & np.isfinite(ratio)
    reason = pd.Series("AVAILABLE", index=close.index)
    reason.loc[~np.isfinite(trend) | ~np.isfinite(ratio)] = "UNDEFINED_VOLATILITY"
    reason.loc[~full] = "INVALID_SOURCE_WINDOW"
    reason.loc[~continuous] = "SOURCE_GAP"
    reason.iloc[:HISTORY - 1] = "WARMUP"
    direction = direction.where(valid)
    volatility = ratio.gt(1.5).astype(float).where(valid)
    return pd.DataFrame(dict(direction_code=direction, volatility_code=volatility,
        regime_code=(direction + 1) * 2 + volatility, trend_score=trend.where(valid),
        volatility_ratio=ratio.where(valid), reason=reason))


def envelope(source, values, field):
    """Shared provider packaging ONLY; the independent oracle supplies its maths.

Receipt maxima use integer nanoseconds (float rolling maxima lose precision).
    Only the dependency window enters the hash: unavailable observations older
than it cannot affect a current fact, and runtime may retain bounded history.
"""
    if field not in FIELDS or len(values) != len(source):
        raise ValueError("exact regime field/source alignment required")
    rows, latest, proof_window, hashes = [], deque(), deque(), deque(maxlen=HISTORY)
    spec_hash = contract_hash().encode()
    proof_count = 0
    for i, row in enumerate(source.itertuples(index=False)):
        observation, receipt = pd.Timestamp(row.observed_at), pd.Timestamp(row.available_at)
        while latest and latest[0][0] <= i - HISTORY:
            latest.popleft()
        while latest and latest[-1][1] <= receipt.value:
            latest.pop()
        latest.append((i, receipt.value))
        proof_window.append(bool(row.proven))
        proof_count += bool(row.proven)
        if len(proof_window) > HISTORY:
            proof_count -= proof_window.popleft()
        numeric = row.value
        numeric = float(numeric) if isinstance(numeric, (int, float, np.number)) and np.isfinite(numeric) else None
        hashes.append(hashlib.sha256(json.dumps([observation.isoformat(), receipt.isoformat(), row.source_hash,
                                  bool(row.proven), numeric], separators=(",", ":"), allow_nan=False).encode()).digest())
        digest = hashlib.sha256(spec_hash + field.encode() + b"".join(hashes)).hexdigest()
        rows.append(dict(observed_at=observation, available_at=pd.Timestamp(latest[0][1], tz="UTC"),
            value=float(values[field].iloc[i]), source_hash=digest,
            proven=proof_count == HISTORY))
    return pd.DataFrame(rows, columns=["observed_at", "available_at", "value", "source_hash", "proven"])


def derive(source, field, *, values=None):
    # Import here to avoid a provider registry import cycle.
    from research.features.market_context import validate_source
    validate_source(source)
    return envelope(source, numeric_regimes(source) if values is None else values, field)
