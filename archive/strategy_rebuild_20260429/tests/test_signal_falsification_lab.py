# -*- coding: utf-8 -*-

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import analysis.signal_falsification_lab as sf  # noqa: E402


def _df(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 120.0, n)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 100.0),
        },
        index=idx,
    )


def _features(index: pd.Index) -> pd.DataFrame:
    f = pd.DataFrame(index=index)
    f["market_type"] = "trend_up"
    f["volatility_bucket"] = "normal"
    f["mtf_trend_alignment"] = "bullish"
    f["mtf_no_trade"] = False
    return f


def test_collect_signal_sets_builds_task_validation_and_mtf_names(monkeypatch):
    df = _df()
    features = _features(df.index)
    spec = SimpleNamespace(name="synthetic_task")
    rule = {"id": "synthetic_rule", "trigger": "synthetic_task", "side": "SHORT", "conditions": []}
    base_signals = pd.Series(np.nan, index=df.index, dtype=object)
    base_signals.iloc[10] = "SHORT"

    monkeypatch.setattr(sf, "load_historical_ohlcv", lambda *args, **kwargs: df)
    monkeypatch.setattr(sf, "_load_references", lambda *args, **kwargs: {})
    monkeypatch.setattr(sf, "build_task_indicator_frame", lambda *args, **kwargs: features)
    monkeypatch.setattr(sf, "add_mtf_context", lambda f, base: f)
    monkeypatch.setattr(sf, "TASK_SPECS", [spec])
    monkeypatch.setattr(sf, "VALIDATION_RULES", [rule])
    monkeypatch.setattr(sf, "MTF_VARIANTS", ("baseline_15m", "mtf_1h_soft"))
    monkeypatch.setattr(sf, "generate_task_signals", lambda *args, **kwargs: base_signals)
    monkeypatch.setattr(sf, "generate_rule_signals", lambda *args, **kwargs: base_signals)
    monkeypatch.setattr(sf, "apply_mtf_gate", lambda signals, features, mode: signals.where(signals != "SHORT", "SHORT"))

    out = sf.collect_signal_sets("SOL", "data/historical")

    assert "task::synthetic_task::S5" in out["signal_sets"]
    assert "validation_rule::synthetic_rule" in out["signal_sets"]
    assert "mtf::synthetic_rule::baseline_15m" in out["signal_sets"]
    assert "mtf::synthetic_rule::mtf_1h_soft" in out["signal_sets"]


def test_forward_uses_signal_bar_then_next_bar_open_for_entry():
    df = _df(30)
    df.iloc[11, df.columns.get_loc("open")] = 100.0
    df.iloc[15, df.columns.get_loc("close")] = 104.0
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[10] = "LONG"

    out = sf.analyze_forward_excursions(df, _features(df.index), signals, horizons=(4,))
    event = out["events"].iloc[0]

    assert event["signal_time"] == df.index[10]
    assert event["entry_time"] == df.index[11]
    assert event["entry_price"] == pytest.approx(100.0)
    assert event["forward_bps_4"] == pytest.approx(400.0)


def test_forward_return_and_mfe_mae_are_directional_for_long_and_short():
    idx = pd.date_range("2026-01-01", periods=10, freq="15min")
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 100.0}, index=idx)
    df.loc[idx[2:5], "high"] = [103.0, 106.0, 104.0]
    df.loc[idx[2:5], "low"] = [99.0, 98.0, 97.0]
    df.loc[idx[4], "close"] = 104.0
    signals = pd.Series(np.nan, index=idx, dtype=object)
    signals.loc[idx[1]] = "LONG"
    signals.loc[idx[5]] = "SHORT"
    df.loc[idx[6], "open"] = 100.0
    df.loc[idx[7:9], "high"] = [101.0, 102.0]
    df.loc[idx[7:9], "low"] = [96.0, 95.0]
    df.loc[idx[8], "close"] = 96.0

    events = sf.analyze_forward_excursions(df, _features(idx), signals, horizons=(2,))["events"]
    long = events[events["side"] == "LONG"].iloc[0]
    short = events[events["side"] == "SHORT"].iloc[0]

    assert long["forward_bps_2"] == pytest.approx(400.0)
    assert long["mfe_bps_2"] == pytest.approx(600.0)
    assert long["mae_bps_2"] == pytest.approx(300.0)
    assert short["forward_bps_2"] == pytest.approx(416.6667)
    assert short["mfe_bps_2"] == pytest.approx(500.0)
    assert short["mae_bps_2"] == pytest.approx(200.0)


def test_null_baseline_preserves_signal_count_side_mix_and_seed():
    df = _df(120)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[10, 20, 30]] = "LONG"
    signals.iloc[[40, 50]] = "SHORT"

    a = sf.run_null_baselines(df, signals, seed=7, null_runs=8, features=_features(df.index), horizons=(4,))
    b = sf.run_null_baselines(df, signals, seed=7, null_runs=8, features=_features(df.index), horizons=(4,))

    assert a["sample"] == 5
    assert a["side_counts"] == {"LONG": 3, "SHORT": 2}
    assert a["distribution"] == b["distribution"]


def test_last_bar_change_does_not_change_past_event_metrics():
    df = _df(40)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[5] = "LONG"
    baseline = sf.analyze_forward_excursions(df, _features(df.index), signals, horizons=(4,))["summary"]
    changed = df.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] = 999.0
    after = sf.analyze_forward_excursions(changed, _features(changed.index), signals, horizons=(4,))["summary"]

    assert baseline == after


def test_regime_split_marks_small_buckets_insufficient_sample():
    df = _df(50)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[5, 10]] = "LONG"
    out = sf.analyze_forward_excursions(df, _features(df.index), signals, horizons=(4,))

    assert out["by_regime"]["market_type"][0]["decision"] == "INSUFFICIENT_SAMPLE"


def test_classification_labels_edge_exit_problem_and_random_like():
    edge_forward = {
        "summary": {
            "sample": 80,
            "horizons": {"16": {"mean_forward_bps": 30.0, "mfe_mae_ratio": 1.4}},
        },
        "by_regime": {},
    }
    nulls = {"distribution": {"16": {"mean_forward_bps": {"p75": 5.0, "p90": 10.0}, "mfe_mae_ratio": {"p75": 1.0, "p90": 1.1}}}}

    assert sf.classify_signal_family(edge_forward, nulls, {"profit_factor": 1.2, "total_pnl_pct": 2.0}) == "SIGNAL_HAS_EDGE"
    assert sf.classify_signal_family(edge_forward, nulls, {"profit_factor": 0.8, "total_pnl_pct": -1.0}) == "EXIT_PROBLEM"

    weak_forward = {
        "summary": {
            "sample": 80,
            "horizons": {"16": {"mean_forward_bps": -1.0, "mfe_mae_ratio": 0.9}},
        },
        "by_regime": {},
    }
    assert sf.classify_signal_family(weak_forward, nulls, {"profit_factor": 0.7, "total_pnl_pct": -2.0}) == "KILL_SIGNAL_FAMILY"


def test_regime_only_edge_classification():
    forward = {
        "summary": {
            "sample": 100,
            "horizons": {"16": {"mean_forward_bps": 0.0, "mfe_mae_ratio": 1.0}},
        },
        "by_regime": {
            "market_type": [
                {
                    "bucket": "trend_up",
                    "sample": 35,
                    "horizons": {"16": {"mean_forward_bps": 25.0, "mfe_mae_ratio": 1.3}},
                }
            ]
        },
    }
    nulls = {"distribution": {"16": {"mean_forward_bps": {"p75": 5.0, "p90": 10.0}, "mfe_mae_ratio": {"p75": 1.0, "p90": 1.2}}}}

    assert sf.classify_signal_family(forward, nulls, {"profit_factor": 1.1, "total_pnl_pct": 1.0}) == "REGIME_ONLY_EDGE"


def test_build_report_is_research_only(monkeypatch):
    df = _df(80)
    features = _features(df.index)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[10, 20, 30, 40, 50]] = "LONG"

    monkeypatch.setattr(
        sf,
        "collect_signal_sets",
        lambda *args, **kwargs: {
            "df": df,
            "features": features,
            "signal_sets": {"task::synthetic::S5": {"family": "task", "source": "synthetic", "exit_profile": "baseline", "signals": signals}},
        },
    )
    monkeypatch.setattr(sf, "_realized_summary", lambda *args, **kwargs: {"profit_factor": 1.1, "total_pnl_pct": 1.0})
    report = sf.build_report("SOL", "data/historical", null_runs=5)

    assert report["schema_version"] == "signal_falsification_lab_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["contract"]["legacy_combo_scope"] is False
