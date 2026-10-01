import copy
import pytest
from live_trading.core.reference_exit import VERSION, checkpoint
from live_trading.core.reference_exit import resolve_policy


def test_symbol_policy_does_not_leak_extension_or_mutate_bundle():
    policy = dict(version=VERSION, extensions={"BTC": position()["reference_exit"]["extension"]})
    original = copy.deepcopy(policy)
    btc = resolve_policy(policy, candidate_id="LONG_FROZEN_CORE_69K", symbol="BTC/USDT")
    eth = resolve_policy(policy, candidate_id="LONG_FROZEN_CORE_69K", symbol="ETHUSDT")
    assert btc["extension"]["horizon"] == 96
    assert eth["extension"] is None
    btc["extension"]["horizon"] = 120
    assert policy == original


@pytest.mark.parametrize("candidate,symbol", [
    ("LONG_FROZEN_CORE_69K", "ETH"), ("SHORT_CAUSAL_RANKER_SIDEWAYS_H96", "BTC")])
def test_forbidden_extension(candidate, symbol):
    with pytest.raises(ValueError, match="extension forbidden"):
        resolve_policy(position()["reference_exit"], candidate_id=candidate, symbol=symbol)


def position():
    return dict(bars_held=48, exit_bars=48, entry_price=100.,
        reference_exit=dict(version=VERSION, extension=dict(horizon=96, conditions=[
            dict(feature="shock", operator="ge", threshold=0.9)])))


def test_extension_then_scheduled_next_open():
    pos = position()
    bar = dict(timestamp="2026-09-01T00:00:00Z", close=102., shock_ratio=1.)
    assert checkpoint(pos, bar) == "extension"
    assert pos["exit_bars"] == 96 and "deferred_exit_reason" not in pos
    restored = copy.deepcopy(pos)
    restored["bars_held"] = 96
    assert checkpoint(restored, bar) == "exit_scheduled"
    assert restored["deferred_exit_reason"] == "MAX_TIME_EXTENDED"


def test_failed_extension_schedules_normal_exit():
    pos = position()
    assert checkpoint(pos, dict(timestamp="2026-09-01T00:00:00Z", close=100., shock_ratio=0.8)) == "exit_scheduled"
    assert pos["deferred_exit_reason"] == "MAX_TIME"


def test_missing_context_does_not_turn_into_false_condition():
    pos = position()
    original = copy.deepcopy(pos)
    with pytest.raises(RuntimeError, match="context missing"):
        checkpoint(pos, dict(timestamp="t", close=100.))
    assert pos == original
