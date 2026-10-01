import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from live_trading.strategies.three_reference import long_setup, short_features, SHORT_FEATURES, build_adapter


def frame():
    rng = np.random.default_rng(5821)
    index = pd.date_range("2026-01-01", periods=400, freq="h", tz="UTC")
    data = pd.DataFrame({col:rng.uniform(.1,1.5,400) for col in SHORT_FEATURES},index=index)
    data["close"] = 100*np.exp(np.cumsum(rng.normal(.0002,.002,400)))
    data["open"] = data["close"]*.999
    data["high"],data["low"] = data["close"]*1.02,data["close"]*.99
    data["ema24"],data["ema96"] = data["close"].ewm(span=24).mean(),data["close"].ewm(span=96).mean()
    data["return24"] = data["close"].pct_change(24,fill_method=None)
    data["oi_pct_6"] = rng.normal(0,.01,400)
    data["oi_pct_24"] = rng.normal(0,.01,400)
    data["volume"] = 1000.
    return data


def test_short_feature_equations_match_reference():
    from analysis.strategy_factory.short_70k_causal_ranker import _features
    source = frame()
    pd.testing.assert_frame_equal(short_features(source), _features(source))


def test_long_exact_recipe_matches_reference_on_synthetic_path():
    from analysis.strategy_factory.long_50k_trade_autopsy import _choice_masks
    from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply
    from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays
    root = Path(__file__).resolve().parents[1]
    recipe = json.loads((root/"analysis/reports/bt_strategy_refs_20260907_v3_long/frozen_recipes.json").read_text())["LONG_FROZEN_CORE_69K"]
    frames = {s:frame() for s in ("BTC","ETH","SOL")}
    source = dict(scope=dict(scope_start=frames["BTC"].index[0].isoformat()),results=[dict(mechanism_research=dict(choices=recipe["choices"]))])
    masks = _choice_masks(frames,source)
    arrays = _arrays(frames)
    for gate in recipe["gates"]:
        _apply(masks,arrays,gate)
    for symbol,data in frames.items():
        actual = long_setup(data,symbol,recipe)
        np.testing.assert_array_equal(actual.to_numpy(),masks[symbol])
        assert actual.any(), "synthetic test must exercise positive setups too"
        for end in (180,240,320):
            pd.testing.assert_series_equal(long_setup(data.iloc[:end],symbol,recipe),actual.iloc[:end])


def test_prepare_long_payloads_match_governance_wrapper_without_rereading(tmp_path, monkeypatch):
    from analysis.strategy_factory import three_reference_strategy_backtrader as replay

    root = Path(__file__).resolve().parents[1]
    recipe = json.loads((root/"analysis/reports/bt_strategy_refs_20260907_v3_long/frozen_recipes.json").read_text())["LONG_FROZEN_CORE_69K"]
    frames = {s: frame() for s in ("BTC", "ETH", "SOL")}
    source = dict(
        scope=dict(scope_start=frames["BTC"].index[0].isoformat()),
        results=[dict(mechanism_research=dict(choices=recipe["choices"]))],
    )
    gates = dict(results=[dict(gates=recipe["gates"])])
    source_path = tmp_path / "long_source.json"
    gates_path = tmp_path / "long_gates.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    gates_path.write_text(json.dumps(gates), encoding="utf-8")
    source_from_file = json.loads(source_path.read_text(encoding="utf-8"))
    gates_from_file = json.loads(gates_path.read_text(encoding="utf-8"))

    start_at = frames["BTC"].index[50]
    end_at = frames["BTC"].index[370]
    signal_start_at = frames["BTC"].index[210]
    monkeypatch.setattr(replay, "LONG_SOURCE", source_path)
    monkeypatch.setattr(replay, "LONG_GATES", gates_path)
    monkeypatch.setattr(replay, "START", start_at)
    monkeypatch.setattr(replay, "END", end_at)
    monkeypatch.setattr(replay, "SIGNAL_START", signal_start_at)

    expected = replay.prepare_long(frames)

    # Deliberately make the module defaults disagree with the explicit inputs:
    # otherwise this comparison would pass even if prepare_long ignored them.
    monkeypatch.setattr(replay, "START", frames["BTC"].index[100])
    monkeypatch.setattr(replay, "END", frames["BTC"].index[150])
    monkeypatch.setattr(replay, "SIGNAL_START", frames["BTC"].index[250])

    def reject_governance_read(*args, **kwargs):
        raise AssertionError("explicit payload route attempted a governance path read")

    monkeypatch.setattr(replay.governance, "read", reject_governance_read)
    actual = replay.prepare_long(
        frames,
        source_payload=source_from_file,
        gates_payload=gates_from_file,
        start=start_at,
        end=end_at,
        signal_start=signal_start_at,
    )

    assert set(actual) == set(expected)
    for symbol in expected:
        pd.testing.assert_frame_equal(actual[symbol], expected[symbol])

    # None is an intentional override, not "use the global default". The
    # non-null default below would suppress every setup if that override were
    # ignored; positive setups before it prove the explicit None was honored.
    monkeypatch.setattr(replay, "SIGNAL_START", frames["BTC"].index[-1])
    without_signal_cutoff = replay.prepare_long(
        frames,
        source_payload=source_from_file,
        gates_payload=gates_from_file,
        start=start_at,
        end=end_at,
        signal_start=None,
    )
    assert any(
        bool((value["setup"] > 0).any())
        for value in without_signal_cutoff.values()
    )


def test_wrong_legacy_identity_has_no_factory_fallback():
    with pytest.raises(ValueError,match="identity mismatch"):
        build_adapter("SHORT_HIGHVOL_SWEEP_FLOW_SOFT",".",dict(candidate_id="SHORT_HIGHVOL_SWEEP_FLOW_SOFT"),decision_at="2026-09-08T00:00:00Z")
