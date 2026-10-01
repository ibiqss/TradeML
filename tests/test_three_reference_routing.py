from types import SimpleNamespace
import pandas as pd
import pytest
from live_trading.strategies import build_strategy, StrategyDecision
from live_trading.strategies.three_reference import ThreeReferenceShadowStrategy
from live_trading.core.signal_engine import SignalEngine


def test_reference_cannot_be_primary():
    with pytest.raises(RuntimeError, match="no_trade primary"):
        build_strategy("three_reference_shadow", SimpleNamespace(strategy_mode="three_reference_shadow"))


def test_reference_cannot_start_without_explicit_bundles():
    with pytest.raises(ValueError, match="bundle paths required"):
        build_strategy("three_reference_shadow", SimpleNamespace(strategy_mode="no_trade"))


def test_preload_is_complete_and_atomic(monkeypatch):
    import live_trading.strategies.three_reference as module
    strategy=ThreeReferenceShadowStrategy.__new__(ThreeReferenceShadowStrategy)
    strategy.bundles={key:('root',{}) for key in module.ADAPTERS}
    strategy.adapters={}
    calls=[]
    def build(candidate,*args,**kwargs):
        calls.append(candidate)
        return SimpleNamespace(models={} if candidate==module.LONG else {s:object() for s in ('BTC','ETH','SOL')})
    monkeypatch.setattr(module,'build_adapter',build)
    strategy.preload(decision_at='2026-09-09T00:00Z')
    assert len(calls)==3 and len(strategy.adapters)==3
    original=strategy.adapters
    def fail(*args,**kwargs): raise ValueError('bad model')
    monkeypatch.setattr(module,'build_adapter',fail)
    with pytest.raises(ValueError,match='bad model'): strategy.preload(decision_at='2026-09-09T00:00Z')
    assert strategy.adapters is original


def test_legacy_feature_frame_is_not_inference_input():
    strategy = ThreeReferenceShadowStrategy.__new__(ThreeReferenceShadowStrategy)
    with pytest.raises(ValueError, match="feature contract missing"):
        strategy.analyze_candidates(pd.DataFrame({"close": [100.]}))


def test_signal_engine_does_not_hide_reference_failure():
    engine = SignalEngine.__new__(SignalEngine)
    engine.primary_strategy = SimpleNamespace(analyze=lambda frame: StrategyDecision())
    def fail(frame):
        raise ValueError("missing funding context")
    engine.shadow_strategy = SimpleNamespace(fail_closed_on_error=True, analyze_candidates=fail)
    engine.last_shadow_decision = {"signal": "LONG"}
    engine.last_shadow_decisions = {"old": engine.last_shadow_decision}
    with pytest.raises(RuntimeError, match="inference failed closed"):
        engine.analyze(pd.DataFrame({"close": [100.] * 100}))
    assert engine.last_shadow_decisions == {}
    assert engine.last_shadow_decision is None
    assert engine.last_shadow_report["status"] == "BLOCKED"
