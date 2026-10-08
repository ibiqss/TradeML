import copy
import json

import pandas as pd
import numpy as np
import pytest

from research.execution.rule_lifecycle import (
    CHECKPOINT_SCHEMA, LOSS_SCHEMA, ClosedLossPause, checkpoint_decision,
    validate_checkpoint_policy, validate_loss_policy,
)


def policy():
    return dict(schema_version=LOSS_SCHEMA, loss_count=2, window_hours=48, pause_hours=48)


def time(hour):
    return (pd.Timestamp("2024-01-01T00:00:00Z") + pd.Timedelta(float(hour) * 3600, unit="s")).isoformat()


def record(state, identifier, outcome, observed=None, net=-1):
    return state.record(trade_id=identifier, net_return_bps=net,
        outcome_available_at=time(outcome), observed_at=time(outcome if observed is None else observed))


def test_frozen_two_losses_inclusive_window_and_exact_expiry():
    state = ClosedLossPause(policy())
    assert record(state, "first", 0)
    assert not state.blocked(time(0))
    assert record(state, "second", 48)
    assert state.pause_until == time(96)
    assert state.blocked(time(95.999))
    assert not state.blocked(time(96))


def test_losses_outside_window_zero_and_winners_do_not_trigger():
    state = ClosedLossPause(policy())
    record(state, "first", 0)
    record(state, "zero", 1, net=0)
    record(state, "winner", 2, net=10)
    record(state, "outside", 48.001)
    assert state.pause_until is None
    assert not state.blocked(time(49))


def test_new_loss_extends_pause_and_cash_net_not_gross_is_used():
    state = ClosedLossPause(policy())
    record(state, "one", 0, net=-.0001)
    record(state, "two", 1, net=-.01)
    record(state, "three", 20, net=-2)
    assert state.pause_until == time(68)


def test_restart_idempotent_same_trade_and_changed_trade_rejected():
    state = ClosedLossPause(policy())
    record(state, "one", 0)
    record(state, "two", 1)
    assert state.blocked(time(2))
    snapshot = json.loads(json.dumps(state.snapshot(), allow_nan=False))
    restored = ClosedLossPause.restore(snapshot, expected_policy=policy())
    assert restored.snapshot() == snapshot
    assert not record(restored, "two", 1, observed=3)
    assert len(restored.snapshot()["events"]) == 2
    assert restored.pause_until == time(49)
    with pytest.raises(ValueError, match="changed"):
        record(restored, "two", 1, observed=3, net=-3)
    with pytest.raises(ValueError, match="changed"):
        record(restored, "two", 2, observed=3)


def test_future_result_and_past_decision_with_future_state_rejected():
    state = ClosedLossPause(policy())
    with pytest.raises(ValueError, match="future/unclosed"):
        record(state, "future", 10, observed=9)
    assert not state.snapshot()["events"]
    record(state, "first", 10)
    with pytest.raises(ValueError, match="historical decision"):
        state.blocked(time(9))
    assert not state.blocked(time(11))
    with pytest.raises(ValueError, match="backwards"):
        record(state, "late_clock", 9, observed=10)


def test_late_out_of_order_outcomes_do_not_retroactively_rewrite_entry():
    state = ClosedLossPause(policy())
    record(state, "later_outcome", 40)
    assert not state.blocked(time(50))
    record(state, "earlier_but_late_receipt", 0, observed=60)
    assert state.pause_until == time(88)
    assert state.blocked(time(60))
    with pytest.raises(ValueError): state.blocked(time(50))
    assert ClosedLossPause.restore(state.snapshot(), expected_policy=policy()).snapshot() == state.snapshot()


def test_stale_pair_cannot_make_a_new_48_hour_pause_at_receipt_time():
    state = ClosedLossPause(policy())
    record(state, "later_outcome", 40)
    record(state, "stale", 0, observed=200)
    assert state.pause_until == time(88)
    assert not state.blocked(time(200))


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(pause_until=time(500)),
    lambda s: s.update(clock=None),
    lambda s: s.update(clock=time(-1)),
    lambda s: s["events"].append(copy.deepcopy(s["events"][0])),
    lambda s: s.update(schema_version="invented"),
])
def test_tampered_restart_snapshot_rejected(mutate):
    state = ClosedLossPause(policy())
    record(state, "one", 0)
    record(state, "two", 1)
    snapshot = state.snapshot()
    mutate(snapshot)
    with pytest.raises(ValueError): ClosedLossPause.restore(snapshot, expected_policy=policy())


@pytest.mark.parametrize("key,value", [("loss_count", True), ("loss_count", 0), ("loss_count", 101),
    ("window_hours", 0), ("window_hours", 48.5), ("pause_hours", 10_001), ("extra", 1)])
def test_invalid_loss_policies_rejected(key, value):
    bad = policy()
    bad[key] = value
    with pytest.raises(ValueError): validate_loss_policy(bad)


@pytest.mark.parametrize("net", [True, float("nan"), float("inf"), "-1"])
def test_invalid_closed_return_never_updates_state(net):
    state = ClosedLossPause(policy())
    with pytest.raises(ValueError): record(state, "bad", 0, net=net)
    assert not state.snapshot()["events"]


def checkpoint():
    return dict(schema_version=CHECKPOINT_SCHEMA, checkpoint_bars=48, horizon_bars=96,
        conditions=[dict(feature="oi6", op="ge", threshold=.0010801461861917883),
                    dict(feature="shock", op="ge", threshold=.7290683712425301),
                    dict(feature="position_return_bps", op="ge", threshold=-100)])


def measurements():
    return {"oi6": dict(value=.002, available_at=time(48)),
            "shock": dict(value=1, available_at=time(48)),
            "position_return_bps": dict(value=-100, available_at=time(48))}


def decide(values, age=48):
    return checkpoint_decision(checkpoint(), base_horizon=48, age=age,
                               decision_at=time(age), measurements=values)


def test_checkpoint_exact_age_full_available_mask_and_inclusive_return():
    assert decide(measurements(), 47)["status"] == "NOT_DUE"
    assert decide(measurements(), 47)["horizon_bars"] is None
    result = decide(measurements())
    assert result["status"] == "EXTENDED" and result["horizon_bars"] == 96
    assert decide(measurements(), 49)["status"] == "NOT_DUE"
    assert decide(measurements(), 49)["horizon_bars"] is None
    values = measurements()
    values["position_return_bps"]["value"] = -100.001
    result = decide(values)
    assert result["status"] == "KEPT" and result["horizon_bars"] == 48


@pytest.mark.parametrize("change", [
    lambda m: m.pop("oi6"),
    lambda m: m["shock"].update(value=float("nan")),
    lambda m: m["shock"].update(value=float("inf")),
    lambda m: m["shock"].update(value=True),
    lambda m: m["shock"].update(available_at=time(48.001)),
])
def test_missing_nonfinite_or_late_measurement_cannot_extend(change):
    values = measurements()
    change(values)
    result = decide(values)
    assert result["status"] == "BLOCKED" and result["horizon_bars"] == 48
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(horizon_bars=48),
    lambda p: p.update(checkpoint_bars=47),
    lambda p: p.update(horizon_bars=True),
    lambda p: p.update(conditions=[]),
    lambda p: p["conditions"][0].update(feature="future_exit_pnl"),
    lambda p: p["conditions"][0].update(op=[]),
    lambda p: p["conditions"][0].update(threshold=float("nan")),
    lambda p: p.update(extra="ad_hoc"),
])
def test_invalid_checkpoint_policy_fails_closed(mutate):
    candidate = checkpoint()
    mutate(candidate)
    with pytest.raises(ValueError):
        validate_checkpoint_policy(candidate, base_horizon=48,
            features={"oi6", "shock", "position_return_bps"})


def test_no_naive_or_nonutc_availability_and_policy_not_mutated():
    values = measurements()
    values["shock"]["available_at"] = "2024-01-03T00:00:00"
    with pytest.raises(ValueError, match="UTC"): decide(values)
    candidate = checkpoint()
    old = copy.deepcopy(candidate)
    checkpoint_decision(candidate, base_horizon=48, age=48, decision_at=time(48), measurements=measurements())
    assert candidate == old


def test_declaring_a_future_outcome_does_not_make_it_a_checkpoint_feature():
    candidate = checkpoint()
    candidate["conditions"][0]["feature"] = "future_exit_pnl"
    with pytest.raises(ValueError, match="contemporaneous"):
        validate_checkpoint_policy(candidate, base_horizon=48,
            features={"future_exit_pnl", "shock", "position_return_bps"})


@pytest.mark.parametrize("seed", range(12))
def test_every_decision_matches_separate_oracle_with_late_receipts_and_restart(seed):
    from research.validation.rule_lifecycle_reference import reference_loss_pause
    rng = np.random.default_rng(seed)
    selected = policy()
    selected.update(loss_count=int(rng.integers(1, 5)), window_hours=int(rng.integers(1, 49)),
                    pause_hours=int(rng.integers(1, 49)))
    events = []
    for i in range(40):
        outcome = int(rng.integers(0, 100))
        events.append(dict(trade_id=f"{seed}-{i}", net_return_bps=float(rng.integers(-2, 3)),
            outcome_available_at=time(outcome), observed_at=time(outcome + int(rng.integers(0, 36)))))
    events.sort(key=lambda item: pd.Timestamp(item["observed_at"]))
    decisions = [time(i) for i in range(180)]
    expected = reference_loss_pause(selected, events, decisions)
    state, cursor = ClosedLossPause(selected), 0
    for i, (decision_at, oracle) in enumerate(zip(decisions, expected)):
        while cursor < len(events) and pd.Timestamp(events[cursor]["observed_at"]) <= pd.Timestamp(decision_at):
            state.record(**events[cursor])
            cursor += 1
        assert state.blocked(decision_at) == oracle["blocked"]
        assert state.pause_until == oracle["pause_until"]
        if i % 13 == 0:
            state = ClosedLossPause.restore(json.loads(json.dumps(state.snapshot(), allow_nan=False)), expected_policy=selected)


def test_duplicate_delivery_cannot_rewind_monotonic_clock():
    state = ClosedLossPause(policy())
    record(state, "one", 0)
    assert not record(state, "one", 0, observed=10)
    with pytest.raises(ValueError, match="historical"):
        state.blocked(time(9))
    with pytest.raises(ValueError, match="backwards"):
        record(state, "one", 0, observed=5)


def test_restart_cannot_silently_upgrade_registered_policy():
    state = ClosedLossPause(policy())
    record(state, "one", 0)
    record(state, "two", 1)
    snapshot = state.snapshot()
    snapshot["policy"]["loss_count"] = 1
    with pytest.raises(ValueError, match="registered policy"):
        ClosedLossPause.restore(snapshot, expected_policy=policy())


@pytest.mark.parametrize("seed", range(8))
def test_checkpoint_decisions_match_separate_reference_for_every_case(seed):
    from research.validation.rule_lifecycle_reference import reference_checkpoint
    rng = np.random.default_rng(seed)
    for age in (47, 48, 49):
        for _ in range(20):
            values = measurements()
            values["oi6"]["value"] = float(rng.uniform(-.005, .005))
            values["shock"]["value"] = float(rng.uniform(0, 2))
            values["position_return_bps"]["value"] = float(rng.uniform(-200, 200))
            if rng.random() < .2: values["shock"]["available_at"] = time(49)
            if rng.random() < .1: values.pop("oi6")
            actual = decide(values, age)
            expected = reference_checkpoint(checkpoint(), age=age, decision_at=time(age), measurements=values)
            assert (actual["status"], actual["horizon_bars"]) == expected
