from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from analysis.strategy_factory import registered_walk_forward_execution as wf
from analysis.strategy_factory import registered_long_execution as long
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_trial_inputs import RegisteredTrialInputs, VerifiedRegisteredInput
from analysis.strategy_factory.temporal_validation import CONTINUOUS_FORWARD_POLICY, FIXED_RULE_FORWARD_METHOD, walk_forward_schedule_hash
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS
from tests.test_registered_short_execution import _fixture


ROOT = Path(__file__).resolve().parents[1]


def _case(monkeypatch, *, fixed=False, gap=False, short_tail=False, rows=120):
    plan, spec, receipt, inputs, prepared = _fixture(rows=rows)
    if fixed:
        plan["candidate_id"] = IDS[0]
        plan["candidate_version"] = long.LONG_REGISTERED_EXECUTION_VERSION
        identity = {k: v for k, v in plan["strategy_identity"].items() if k != "identity_hash"}
        identity.update(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"])
        identity["identity_hash"] = gov.digest(identity)
        plan["strategy_identity"] = identity
        receipt["strategy_identity_hash"] = identity["identity_hash"]
    frames = {s: f.copy() for s, f in prepared.engine_frames.items()}
    for f in frames.values():
        f["setup"] = False
    frames["BTC"].iloc[3, frames["BTC"].columns.get_loc("setup")] = True
    frames["BTC"].iloc[5, frames["BTC"].columns.get_loc("setup")] = True
    frames["BTC"].iloc[9, frames["BTC"].columns.get_loc("setup")] = True
    frames["BTC"].iloc[40, frames["BTC"].columns.get_loc("setup")] = True  # outside folds: suppressed
    start = frames["BTC"].index[0]
    end = start + pd.Timedelta(hours=50 if short_tail else rows)
    plan["scope"]["start"] = (start - pd.Timedelta(days=20)).isoformat()
    plan["scope"]["end"] = end.isoformat()
    plan["split"].update(purge_bars=96, evaluation_start=start.isoformat(), holdout_start=end.isoformat())
    plan["execution"] = {"walk_forward_lifecycle": CONTINUOUS_FORWARD_POLICY,
                         "walk_forward_min_net_bps": 0.0, "max_label_horizon_bars": 96}
    folds, refits = [], []
    for symbol in sorted(frames):
        for i, (lo, hi) in enumerate(((0, 4), (8 if gap else 4, 12))):
            fold = {"fold_id": f"{symbol}-{i}", "symbol": symbol,
                    "train_start": (start - pd.Timedelta(days=20)).isoformat(),
                    "train_end_exclusive": (start - pd.Timedelta(hours=100)).isoformat(),
                    "test_start": (start + pd.Timedelta(hours=lo)).isoformat(),
                    "test_end_exclusive": (start + pd.Timedelta(hours=hi)).isoformat()}
            folds.append(fold)
            refits.append({"symbol": symbol, "training_interval": {"start": fold["train_start"], "end_exclusive": fold["train_end_exclusive"]},
                "calibration_interval": {"start": fold["train_end_exclusive"], "end_exclusive": fold["test_start"]},
                "inference_interval": {"start": fold["test_start"], "end_exclusive": fold["test_end_exclusive"]},
                "training_max_label_available_at_plus_embargo": (start - pd.Timedelta(hours=101)).isoformat(),
                "calibration_label_uses": "none", "fixed_parameters": {"horizon_bars": 96,
                "label_available_after_bars": 97, "model": "HistGradientBoostingRegressor"}})
    schedule = {"schema_version": "registered_walk_forward_schedule_v1",
                "method": FIXED_RULE_FORWARD_METHOD if fixed else "purged_rolling_raw_execution_v1",
                "timeframe": "1h", "purge_bars": 96, "embargo_bars": 3, "label_horizon_bars": 96, "folds": folds}
    schedule["schedule_sha256"] = walk_forward_schedule_hash(schedule)
    plan["walk_forward_schedule"] = schedule
    entries = list(inputs.verified_inputs)
    for relative in ("analysis/strategy_factory/registered_walk_forward_execution.py", "analysis/strategy_factory/temporal_validation.py"):
        if any(ref["path"] == relative for ref in plan["inputs"]):
            continue
        raw = (ROOT / relative).read_bytes()
        ref = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "role": "code"}
        plan["inputs"].append(ref)
        entries.append(VerifiedRegisteredInput(json.dumps(ref, sort_keys=True, separators=(",", ":")), ROOT / relative, raw))
    inputs = RegisteredTrialInputs(tuple(entries))
    prepared = SimpleNamespace(engine_frames=frames, input_hashes=prepared.input_hashes,
                               observed_available_at=prepared.observed_available_at,
                               embargo_bars=3, rolling_evidence=refits)
    config = dict(side="LONG" if fixed else "SHORT", delay=0, horizon=96, extensions=None,
                  loss_pause=False, legacy_reservations=False, cost_bps=20.0, exit_mode="next_open")
    # These are lifecycle tests with controlled masks, not fit/alpha/PIT proof.
    monkeypatch.setattr(wf, "_verify_executable_source_bindings", lambda *a: None)
    monkeypatch.setattr(wf, "prepare_registered_short_inputs", lambda *a: prepared)
    monkeypatch.setattr(wf, "_validate_prepared_inputs", lambda *a, **k: frames)
    monkeypatch.setattr(wf, "_execution_contract", lambda *a: ({"round_trip_cost_bps": 20.0}, config))
    if fixed:
        import analysis.strategy_factory.registered_long_input_adapter as adapter
        monkeypatch.setattr(long, "_verify_trial_claim", lambda *a: None)
        monkeypatch.setattr(long, "_verify_executable_source_bindings", lambda *a: None)
        monkeypatch.setattr(long, "_execution_contract", lambda *a: ({"side": "LONG"}, config))
        monkeypatch.setattr(adapter, "prepare_registered_long_inputs", lambda *a: prepared)
    registration = {"plan": plan, "registration_hash": "c" * 64}
    return plan, registration, spec, receipt, inputs


def _run(case):
    plan, registration, spec, receipt, inputs = case
    return wf.replay_registered_walk_forward_folds(registration, spec, receipt, {"path": "result.json", "sha256": "e" * 64}, inputs)


@pytest.mark.parametrize("fixed", [False, True])
def test_one_broker_carries_position_across_folds_and_attributes_trade_once(monkeypatch, fixed):
    case = _case(monkeypatch, fixed=fixed)
    original, calls = wf.run_engine, []
    def run(frames, **config):
        calls.append(frames)
        return original(frames, **config)
    monkeypatch.setattr(wf, "run_engine", run)
    replay = _run(case)
    assert len(calls) == 1
    parent = replay["continuous_execution"]
    assert parent["lifecycle_status"] == "COMPLETE"
    assert len(parent["ledger_rows"]) == 1
    btc = [f for f in replay["folds"] if f["symbol"] == "BTC"]
    assert len(btc[0]["artifacts"]["trade_ledger"]["rows"]) == 1
    assert btc[1]["artifacts"]["trade_ledger"]["rows"] == []
    trade = parent["ledger_rows"][0]
    assert pd.Timestamp(trade["exit_time"]) >= pd.Timestamp(btc[1]["test_end_exclusive"])
    assert any(r["record"]["decision"] == "BLOCKED" for r in btc[1]["artifacts"]["decision_trace"]["rows"])
    if fixed:
        assert all(not r["fit_performed"] for r in parent["fold_rule_evidence"].values())
    baseline = original(calls[0], **parent["engine_config"])
    assert baseline == parent["engine_result"]


def test_gap_and_runoff_process_exits_but_cannot_open_new_trades(monkeypatch):
    replay = _run(_case(monkeypatch, gap=True))
    trace = replay["continuous_execution"]["decision_trace"]["rows"]
    assert all(not r["setup"] for r in trace if pd.Timestamp(r["record"]["bar_open"]).hour in (5,)
               and r["record"]["bar_open"].startswith("2025-01-01"))
    assert len(replay["continuous_execution"]["ledger_rows"]) == 1


def test_insufficient_runoff_preserves_open_position_and_never_fakes_zero_pnl(monkeypatch):
    replay = _run(_case(monkeypatch, short_tail=True))
    assert replay["validation_status"] == "NOT_VALIDATED"
    parent = replay["continuous_execution"]
    assert parent["lifecycle_status"] == "NON_COMPARABLE"
    assert parent["engine_result"]["unfinished"]["open"] == ["BTC"]
    assert parent["ledger_rows"] == []


@pytest.mark.parametrize("tamper", ["omit_bar", "ledger", "fold_view", "runoff_signal", "fake_complete", "method"])
def test_rehashed_metadata_cannot_hide_broken_continuous_content(monkeypatch, tamper):
    case = _case(monkeypatch, short_tail=tamper == "fake_complete")
    replay = copy.deepcopy(_run(case))
    parent = replay["continuous_execution"]
    if tamper == "omit_bar":
        parent["decision_trace"]["rows"].pop()
        parent["decision_trace"]["trace_hash"] = gov.digest({
            k: v for k, v in parent["decision_trace"].items() if k != "trace_hash"})
    elif tamper == "ledger":
        parent["ledger_rows"][0]["net_return_bps"] += 1
        parent["ledger_hash"] = gov.digest(parent["ledger_rows"])
    elif tamper == "fold_view":
        replay["folds"][0]["artifacts"]["signal_rows"]["rows"].pop()
    elif tamper == "runoff_signal":
        parent["decision_trace"]["rows"][-1]["setup"] = True
    elif tamper == "fake_complete":
        parent["lifecycle_status"] = "COMPLETE"
    else:
        parent["schedule_method"] = FIXED_RULE_FORWARD_METHOD
    parent["execution_sha256"] = gov.digest({k: v for k, v in parent.items() if k != "execution_sha256"})
    replay["replay_sha256"] = gov.digest({k: v for k, v in replay.items() if k != "replay_sha256"})
    with pytest.raises(ValueError):
        wf.validate_registered_walk_forward_replay(replay, case[0])


def test_continuous_plan_rejects_wrong_method_missing_source_and_missing_symbol(monkeypatch):
    plan = _case(monkeypatch)[0]
    gov._validate_walk_forward_schedule_plan(plan)
    wrong = copy.deepcopy(plan)
    wrong["walk_forward_schedule"]["method"] = FIXED_RULE_FORWARD_METHOD
    wrong["walk_forward_schedule"]["schedule_sha256"] = walk_forward_schedule_hash(wrong["walk_forward_schedule"])
    with pytest.raises(ValueError, match="registered LONG"):
        gov._validate_walk_forward_schedule_plan(wrong)
    wrong = copy.deepcopy(plan)
    wrong["inputs"] = [r for r in wrong["inputs"] if not r["path"].endswith("registered_walk_forward_execution.py")]
    with pytest.raises(ValueError, match="uniquely pinned"):
        gov._validate_walk_forward_schedule_plan(wrong)
    wrong = copy.deepcopy(plan)
    wrong["scope"]["symbols"].append("XRP")
    with pytest.raises(ValueError, match="every scope symbol"):
        gov._validate_walk_forward_schedule_plan(wrong)


def test_missing_forward_source_pin_blocks_before_engine(monkeypatch):
    case = _case(monkeypatch)
    case[0]["inputs"] = [r for r in case[0]["inputs"] if not r["path"].endswith("registered_walk_forward_execution.py")]
    monkeypatch.setattr(wf, "run_engine", lambda *a, **k: pytest.fail("must reject before execution"))
    with pytest.raises(ValueError, match="one source pin"):
        _run(case)


def test_long_forward_runs_real_raw_adapter_without_mocking_authentication_or_signals(tmp_path):
    from tests.test_registered_long_execution import _execution_fixture
    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs

    plan, refs, spec, receipt = _execution_fixture(tmp_path, scope_bars=160)
    plan["schema_version"] = "research_plan_v2"
    start = pd.Timestamp(plan["scope"]["start"])
    receipt["receipt_hash"] = "d" * 64
    plan["split"] = dict(purge_bars=48, embargo_bars=3,
        evaluation_start=(start + pd.Timedelta(hours=52)).isoformat(), holdout_start=plan["scope"]["end"])
    plan["execution"] = {"walk_forward_lifecycle": CONTINUOUS_FORWARD_POLICY,
                         "walk_forward_min_net_bps": 0.0, "max_label_horizon_bars": 48}
    for relative in ("analysis/strategy_factory/registered_walk_forward_execution.py", "analysis/strategy_factory/temporal_validation.py"):
        if any(ref["path"] == relative for ref in refs):
            continue
        raw = (ROOT / relative).read_bytes()
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        refs.append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "role": "code"})
    schedule = {"schema_version": "registered_walk_forward_schedule_v1", "method": FIXED_RULE_FORWARD_METHOD,
        "timeframe": "1h", "purge_bars": 48, "embargo_bars": 3, "label_horizon_bars": 48,
        "folds": [{"fold_id": f"{s}-{i}", "symbol": s, "train_start": start.isoformat(),
                  "train_end_exclusive": (start + pd.Timedelta(hours=1)).isoformat(),
                  "test_start": (start + pd.Timedelta(hours=lo)).isoformat(),
                  "test_end_exclusive": (start + pd.Timedelta(hours=hi)).isoformat()}
                 for s in sorted(plan["scope"]["symbols"]) for i, (lo, hi) in enumerate(((52, 56), (56, 60)))]}
    schedule["schedule_sha256"] = walk_forward_schedule_hash(schedule)
    plan["walk_forward_schedule"] = schedule
    gov._validate_walk_forward_schedule_plan(plan)
    inputs = verify_registered_inputs(tmp_path, refs)
    replay = wf.replay_registered_walk_forward_folds({"plan": plan, "registration_hash": "c" * 64},
        spec, receipt, {"path": "result.json", "sha256": "e" * 64}, inputs)
    assert replay["schema_version"] == "registered_walk_forward_replay_v2"
    assert replay["continuous_execution"]["lifecycle_status"] == "COMPLETE"
    assert replay["continuous_execution"]["schedule_method"] == FIXED_RULE_FORWARD_METHOD
    assert replay["validation_status"] == "NOT_VALIDATED"


def test_extension_survives_fold_boundary_and_sets_the_runoff_length(monkeypatch):
    case = _case(monkeypatch, rows=160)
    config = wf._execution_contract(case[0], case[2])[1]
    config["extensions"] = {"BTC": {"horizon": 120, "conditions": []}}
    replay = _run(case)
    parent = replay["continuous_execution"]
    assert parent["lifecycle_status"] == "COMPLETE"
    assert any(e["event"] == "extension" for e in parent["engine_result"]["events"])
    assert parent["ledger_rows"][0]["exit_reason"] == "MAX_TIME_EXTENDED"
    assert pd.Timestamp(parent["required_end_exclusive"]) == pd.Timestamp("2025-01-06T14:00:00Z")


def test_global_loss_pause_carries_across_symbols_and_later_fold(monkeypatch):
    case = _case(monkeypatch, rows=240)
    plan = case[0]
    prepared = wf.prepare_registered_short_inputs(plan, case[-1])
    config = wf._execution_contract(plan, case[2])[1]
    config["loss_pause"] = True
    prepared.engine_frames["ETH"].loc[pd.Timestamp("2025-01-01T03:00:00Z"), "setup"] = True
    prepared.engine_frames["SOL"].loc[pd.Timestamp("2025-01-05T09:00:00Z"), "setup"] = True
    for symbol in sorted(prepared.engine_frames):
        previous = next(f for f in plan["walk_forward_schedule"]["folds"] if f["symbol"] == symbol)
        fold = {**previous, "fold_id": f"{symbol}-2", "test_start": "2025-01-05T08:00:00Z",
                "test_end_exclusive": "2025-01-05T12:00:00Z"}
        plan["walk_forward_schedule"]["folds"].append(fold)
        refit = copy.deepcopy(next(r for r in prepared.rolling_evidence if r["symbol"] == symbol))
        refit["calibration_interval"]["end_exclusive"] = fold["test_start"]
        refit["inference_interval"] = {"start": fold["test_start"], "end_exclusive": fold["test_end_exclusive"]}
        prepared.rolling_evidence.append(refit)
    plan["walk_forward_schedule"]["schedule_sha256"] = walk_forward_schedule_hash(plan["walk_forward_schedule"])
    replay = _run(case)
    record = next(r["record"] for r in replay["continuous_execution"]["decision_trace"]["rows"]
                  if r["record"]["symbol"] == "SOL" and pd.Timestamp(r["record"]["bar_open"]) == pd.Timestamp("2025-01-05T09:00:00Z"))
    assert record["decision"] == "BLOCKED" and record["reason"] == "loss_pause"
