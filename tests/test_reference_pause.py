import copy
from live_trading.core.reference_pause import VERSION, record, paused


def trade(symbol, exit_time, pnl=-10):
    return dict(candidate_id="LONG_FROZEN_CORE_69K", candidate_version="v1",
        reference_pause=VERSION, symbol=symbol, signal_time="2026-09-01T00:00:00Z",
        exit_time=exit_time, net_return_bps=pnl)


def test_realized_cross_coin_pause_and_exact_boundary():
    state = {}
    first = trade("BTC", "2026-09-01T01:00:00Z")
    second = trade("SOL", "2026-09-02T01:00:00Z")
    record(state, first)
    assert not paused(state, first, "2026-09-02T00:00:00Z")
    record(state, second)
    restored = copy.deepcopy(state)
    assert paused(restored, first, "2026-09-04T00:59:00Z")
    assert not paused(restored, first, "2026-09-04T01:00:00Z")
    record(restored, second)
    assert restored == state


def test_winners_and_old_losses_do_not_trigger_pause():
    state = {}
    first = trade("BTC", "2026-09-01T01:00:00Z")
    record(state, first)
    record(state, trade("ETH", "2026-09-02T01:00:00Z", 50))
    record(state, trade("SOL", "2026-09-03T02:00:00Z"))
    assert not paused(state, first, "2026-09-03T02:00:00Z")
