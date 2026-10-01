import numpy as np
import pandas as pd

from analysis.strategy_factory import cross_venue_spot_absorption_pilot as pilot


def _frame(index):
    close = np.linspace(100.0, 120.0, len(index))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "ret4_bps": -100.0,
            "large_delta_ratio_10k": -0.5,
            "premium_z96": -1.0,
        },
        index=index,
    )


def test_candidate_features_are_causal_and_declustered(monkeypatch):
    index = pd.date_range("2025-11-01", periods=24 * 180, freq="h")
    frame = _frame(index)
    monkeypatch.setattr(pilot, "context_frame", lambda symbol: frame.copy())
    built = pilot.build_candidate_frame("SOL")
    events = built.index[built["binance_deleveraging_candidate"]]
    if len(events) > 1:
        positions = built.index.get_indexer(events)
        assert np.diff(positions).min() > pilot.DECLUSTER_HOURS
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("ret4_bps")] = -1_000_000.0
    monkeypatch.setattr(pilot, "context_frame", lambda symbol: changed)
    rebuilt = pilot.build_candidate_frame("SOL")
    pd.testing.assert_series_equal(
        built["binance_deleveraging_candidate"].iloc[:-1],
        rebuilt["binance_deleveraging_candidate"].iloc[:-1],
    )


def test_external_confirmation_requires_both_venues(tmp_path):
    event = pd.Timestamp("2026-01-01 00:00:00")
    schedule = pd.DataFrame(
        [
            {
                "symbol": "SOL",
                "event_timestamp": event,
                "binance_event_return_bps": -50.0,
            }
        ]
    )
    path = pilot._event_path("SOL", event, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "venue": "coinbase",
                "complete": True,
                "trades": 10,
                "taker_delta_ratio": 0.2,
                "event_return_bps": 20.0,
            },
            {
                "venue": "kraken",
                "complete": True,
                "trades": 10,
                "taker_delta_ratio": -0.1,
                "event_return_bps": 10.0,
            },
        ]
    ).to_parquet(path, index=False)
    features = pilot.load_external_event_features(schedule, output_dir=tmp_path)
    assert bool(features.loc[0, "two_venue_absorption"]) is False


def test_report_contract_is_research_only(monkeypatch):
    index = pd.date_range("2026-01-01", periods=2000, freq="h")
    frames = {symbol: _frame(index) for symbol in pilot.SYMBOLS}
    for frame in frames.values():
        frame["binance_deleveraging_candidate"] = False
    schedule = pd.DataFrame(
        columns=["symbol", "event_timestamp", "binance_event_return_bps"]
    )
    monkeypatch.setattr(
        pilot,
        "build_candidate_schedule",
        lambda: (schedule, frames),
    )
    report = pilot.build_report(fetch=False)
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["pilot_contract"]["independent_from_short"] is True
    assert report["pilot_contract"]["oi_used"] is False
