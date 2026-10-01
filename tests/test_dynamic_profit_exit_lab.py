from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.strategy_factory.dynamic_profit_exit_lab import DynamicPolicy, _path_state
from analysis.strategy_factory.dynamic_profit_renewal_lab import RenewalPolicy, _continuation
from analysis.strategy_factory.dynamic_profit_exit_5m_lab import _features, _policies as _five_minute_policies


def _frame(closes: list[float]) -> pd.DataFrame:
    values = np.asarray(closes, dtype=float)
    frame = pd.DataFrame(
        {
            "open": values,
            "high": values + 0.1,
            "low": values - 0.1,
            "close": values,
            "ema20": pd.Series(values).ewm(span=3, adjust=False).mean(),
            "flow3": -0.2,
            "oi6_bps": -50.0,
        },
        index=pd.date_range("2026-01-01", periods=len(values), freq="1h", tz="UTC"),
    )
    return frame


def test_price_state_requires_multiple_causal_decay_votes():
    frame = _frame([100, 102, 103, 102, 101, 100, 99])
    policy = DynamicPolicy("x", "price", maximum_extension_bars=18, stale_bars=3, giveback_bps=200)
    state = _path_state(frame, start=0, index=6, entry=100.0, policy=policy)
    assert state["price_vote_count"] >= 3
    assert state["state"] == "INVALIDATED"


def test_context_cannot_create_exit_when_context_is_missing():
    frame = _frame([100, 101, 102, 103, 104, 105, 106])
    frame["flow3"] = np.nan
    frame["oi6_bps"] = np.nan
    policy = DynamicPolicy("x", "context", maximum_extension_bars=18, use_participation_confirmation=True)
    state = _path_state(frame, start=0, index=6, entry=100.0, policy=policy)
    assert not state["participation_available"]
    assert not state["invalidated"]


def test_renewal_uses_only_information_available_at_checkpoint():
    frame = _frame([100, 101, 102, 103, 104, 105, 106])
    policy = RenewalPolicy("x", maximum_extra_bars=6, renewal_interval_bars=3, minimum_return_bps=400, maximum_bars_since_high=1)
    state = _continuation(frame, 0, 6, 100.0, policy)
    assert state["passed"]


def test_five_minute_features_use_prior_structure_and_closed_bar_context():
    frame = pd.DataFrame(
        {
            "open": [100, 101, 102, 101],
            "high": [101, 103, 102.5, 101.5],
            "low": [99, 100, 101, 98],
            "close": [100, 102, 101.5, 99],
            "momentum15_bps": [np.nan, np.nan, np.nan, -100],
            "momentum30_bps": [np.nan, np.nan, np.nan, -200],
            "momentum60_bps": [np.nan, np.nan, np.nan, -300],
            "prior_1h_low": [np.nan, np.nan, np.nan, 99.5],
            "flow15": [np.nan, np.nan, np.nan, -0.2],
            "oi15_bps": [np.nan, np.nan, np.nan, -20],
        },
        index=pd.date_range("2026-01-01", periods=4, freq="5min", tz="UTC"),
    )
    feature = _features(frame, 0, 3, 100.0, anchored_pv=1000.0, anchored_volume=10.0)
    assert feature["votes"]["structure_break"]
    assert feature["votes"]["below_avwap"]
    assert feature["votes"]["negative_flow"]
    assert feature["votes"]["adverse_oi"]


def test_five_minute_research_is_small_pre_registered_family_set():
    policies = _five_minute_policies()
    assert len(policies) == 8
    assert {policy.family for policy in policies} == {
        "hour_warning_5m_confirm",
        "native_two_stage",
        "structure_break",
        "post_static_renewal",
    }
