from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_short_execution import (
    execute_registered_short_trial,
    validate_registered_short_execution_artifacts,
)
from analysis.strategy_factory.registered_short_input_adapter import (
    SHORT_CANDIDATE_REGIMES,
    SHORT_CANDIDATE_VERSION,
    prepare_registered_short_inputs,
)
from analysis.strategy_factory.registered_trial_inputs import (
    RegisteredTrialInputs,
    verify_registered_inputs,
)
from analysis.strategy_factory.registered_trial_runner import (
    _publish_json_artifact,
    _publish_short_execution_artifacts,
)
from analysis.strategy_factory.registered_trial_inputs import VerifiedRegisteredInput
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS
from test_registered_short_execution import _fixture as _execution_fixture
from test_registered_short_input_adapter import (
    _fixture as _captured_raw_fixture,
)


@pytest.mark.parametrize("tail_bars", [0, 17])
def test_registered_short_captured_raw_to_backtrader_ledger_e2e(tmp_path, tail_bars):
    candidate_id = IDS[1]
    candidate_pair = (candidate_id, SHORT_CANDIDATE_VERSION)
    total_bars = 485 * 24 - tail_bars
    raw_plan, raw_refs, index, _, _ = _captured_raw_fixture(
        tmp_path,
        candidate_pair,
        history_bars=total_bars,
        scope_start_bar=0,
        scope_bars=total_bars,
        history_start="2024-01-01",
    )
    raw_inputs = verify_registered_inputs(tmp_path, raw_refs)

    execution_plan, trial_spec, receipt, execution_inputs, _ = _execution_fixture(
        candidate_id=candidate_id,
    )
    code_entries = tuple(
        entry
        for entry in execution_inputs.verified_inputs
        if entry.reference.get("role") == "code"
    )
    code_refs = [entry.reference for entry in code_entries]
    oracle_source_path = "analysis/strategy_factory/registered_short_signal_reference.py"
    oracle_source = (gov.ROOT / oracle_source_path).read_bytes()
    oracle_copy = tmp_path / oracle_source_path
    oracle_copy.parent.mkdir(parents=True, exist_ok=True)
    oracle_copy.write_bytes(oracle_source)
    oracle_ref = {
        "path": oracle_source_path,
        "sha256": hashlib.sha256(oracle_source).hexdigest(),
        "role": "code",
    }
    code_refs.append(oracle_ref)
    # The independent verifier resolves the immutable plan's complete input
    # roster from the temporary project root, so materialize the captured
    # runtime sources there as well as retaining their verified byte entries.
    for entry in code_entries:
        copied_source = tmp_path / entry.reference["path"]
        copied_source.parent.mkdir(parents=True, exist_ok=True)
        copied_source.write_bytes(entry.verified_bytes)
    plan = dict(execution_plan)
    plan["scope"] = raw_plan["scope"]
    plan["input_time_policy"] = raw_plan["input_time_policy"]
    if tail_bars:
        plan["execution"] = {
            **plan.get("execution", {}),
            "rolling_final_inference_policy": "score_observed_prefix",
        }
    plan["inputs"] = [*raw_refs, *code_refs]
    from analysis.pipeline_contracts import strategy_definition_inputs
    identity = dict(plan["strategy_identity"])
    identity["definition_inputs"] = strategy_definition_inputs(plan["inputs"])
    identity["identity_hash"] = gov.digest({key: value for key, value in identity.items() if key != "identity_hash"})
    plan["strategy_identity"] = identity
    receipt = {**receipt, "strategy_identity_hash": identity["identity_hash"]}
    plan["split"] = {**plan["split"], "evaluation_start": index[395 * 24].isoformat()}
    oracle_entry = VerifiedRegisteredInput(
        json.dumps(oracle_ref, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        oracle_copy,
        oracle_source,
    )
    inputs = RegisteredTrialInputs((*raw_inputs.verified_inputs, *code_entries, oracle_entry))

    regime_id = SHORT_CANDIDATE_REGIMES[candidate_pair]
    # Keep the production causal regime classifier in this end-to-end test.
    # The independent raw oracle also derives regime labels from OHLC; a test
    # stub here would train/calibrate the rolling model on a different history
    # and make the raw-mask comparison meaningless.
    prepared = prepare_registered_short_inputs(plan, inputs)
    execution = execute_registered_short_trial(
        plan, trial_spec, receipt, inputs, prepared
    )
    payload = execution.to_payload()

    scope_end = index[-1] + pd.Timedelta(hours=1)
    expected_scope = pd.date_range(index[0], scope_end, freq="1h", inclusive="left")
    assert len(expected_scope) == total_bars
    assert execution.status == "RESEARCH_MORE"
    assert execution.status != "PASS"
    assert "scientific acceptance remain unresolved" in execution.reason

    trace = execution.decision_trace.rows
    assert len(trace) == len(SYMBOLS) * total_bars
    trace_by_key = {
        (row.record.symbol, row.record.bar_open): row
        for row in trace
    }
    assert len(trace_by_key) == len(trace)
    expected_keys = {
        (symbol, stamp.isoformat())
        for symbol in SYMBOLS
        for stamp in expected_scope
    }
    assert set(trace_by_key) == expected_keys

    first_inference = index[365 * 24 + 30 * 24]
    if tail_bars:
        from research.execution.short_inputs import prepare_registered_short_prefix_inputs
        from research.validation.causality import _PrefixInputs
        # Real fitted production SHORT prefixes straddle the first model
        # boundary: neither a future model nor a precomputed mask is supplied.
        for cutoff in (first_inference, first_inference + pd.Timedelta(hours=5)):
            prefix_plan = json.loads(json.dumps(plan))
            prefix_plan["scope"]["end"] = cutoff.isoformat()
            prefix = prepare_registered_short_prefix_inputs(prefix_plan, _PrefixInputs(inputs._entries, cutoff))
            for symbol, frame in prefix.engine_frames.items():
                expected = prepared.engine_frames[symbol].loc[prepared.engine_frames[symbol].index < cutoff]
                assert frame.equals(expected)
            assert bool(prefix.rolling_evidence) is (cutoff > first_inference)
    assert len(prepared.rolling_evidence) == len(SYMBOLS) * 3
    for symbol in SYMBOLS:
        frame = prepared.engine_frames[symbol]
        assert frame.index.equals(expected_scope)
        assert frame["setup"].dtype == bool
        assert not frame.loc[frame.index < first_inference, "setup"].any()
        assert frame["setup"].any()
        for stamp, setup in frame["setup"].items():
            row = trace_by_key[(symbol, stamp.isoformat())]
            assert row.setup is bool(setup)
            if not bool(frame.loc[stamp, "context_available"]):
                assert not setup
                assert row.record.decision == "BLOCKED"
                assert row.record.reason == "required_context_unavailable"
            elif setup:
                assert row.record.decision in {"SIGNAL", "BLOCKED"}
                assert row.record.reason in {
                    "scheduled",
                    "scheduler_cooldown",
                    "position_occupied",
                    "loss_pause",
                }
            else:
                assert row.record.decision == "NO_SIGNAL"
                assert row.record.reason == "setup_false"

    for fold in execution.prepared_inputs.rolling_evidence:
        symbol = fold["symbol"]
        fold_number = fold["fold"]
        interval = fold["inference_interval"]
        fold_start = pd.Timestamp(interval["start"])
        fold_end = pd.Timestamp(interval["end_exclusive"])
        assert fold_number in (1, 2, 3)
        assert fold_start == index[365 * 24 + (30 + 30 * (fold_number - 1)) * 24]
        assert fold_end == fold_start + pd.Timedelta(days=30)
        assert fold_end - fold_start == pd.Timedelta(days=30)
        assert fold["registered_scope_rows"] == int(
            ((expected_scope >= fold_start) & (expected_scope < fold_end)).sum()
        )
        assert fold["registered_scope_setup_rows"] == int(
            prepared.engine_frames[symbol].loc[
                (prepared.engine_frames[symbol].index >= fold_start)
                & (prepared.engine_frames[symbol].index < fold_end),
                "setup",
            ].sum()
        )
        assert pd.Timestamp(fold["training_max_label_available_at_plus_embargo"]) < pd.Timestamp(
            fold["fit_cutoff"]
        )
        assert fold["calibration_label_uses"] == "none"

    engine_decisions = {
        (row["symbol"], row["bar_open"]): row
        for row in execution.engine_result["decisions"]
    }
    assert set(engine_decisions) == expected_keys
    for key, trace_row in trace_by_key.items():
        decision = engine_decisions[key]
        assert decision["setup"] is trace_row.setup
        assert decision["decision"] == trace_row.record.decision
        assert decision["reason"] == trace_row.record.reason

    ledger = list(execution.ledger_rows)
    assert ledger
    assert len(ledger) == len(execution.engine_result["trades"])
    assert len({row["trade_id"] for row in ledger}) == len(ledger)
    for row, engine_trade in zip(ledger, execution.engine_result["trades"], strict=True):
        signal_stamp = pd.Timestamp(row["signal_time"])
        signal = trace_by_key[(row["symbol"], signal_stamp.isoformat())]
        assert signal.setup
        assert row["side"] == "SHORT"
        assert pd.Timestamp(row["entry_time"]) == signal_stamp + pd.Timedelta(hours=1)
        assert pd.Timestamp(row["exit_time"]) == signal_stamp + pd.Timedelta(hours=97)
        assert row["bars_held"] == 96
        assert row["aggregate_round_trip_cost_bps"] == 20.0
        assert row["funding_status"] == "NOT_MODELED"
        assert row["net_return_bps"] == pytest.approx(row["gross_return_bps"] - 20.0)
        assert all(row[key] == value for key, value in engine_trade.items())

    registration = {"plan": plan}
    artifact_refs = _publish_short_execution_artifacts(
        tmp_path,
        registration,
        receipt,
        payload,
        execution_started_at="2025-01-01T00:00:00Z",
    )
    result = {
        "status": execution.status,
        "train_score": None,
        "execution_artifacts": {
            key: value
            for key, value in artifact_refs.items()
            if key != "portfolio_diagnostic"
        },
    }
    validate_registered_short_execution_artifacts(tmp_path, result, receipt, plan)
    saved_ledger = gov._read_verified_json(tmp_path, artifact_refs["ledger"])
    assert saved_ledger["rows"] == ledger

    selected_result_ref = _publish_json_artifact(
        tmp_path,
        "analysis/research_protocol/selected_short_result.json",
        result,
    )
    registration = {"registration_hash": "a" * 64, "plan": plan}
    selected_context = {
        "selected_trial_id": receipt["trial_id"],
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": selected_result_ref["sha256"],
        "selected_result_ref": selected_result_ref,
        "selected_execution_ref": artifact_refs["execution"],
        "selected_result": result,
        "selected_receipt": receipt,
        "registration_hash": registration["registration_hash"],
        "registration": registration,
    }
    evaluation_start = index[395 * 24]
    mask_by_symbol = {}
    for symbol in SYMBOLS:
        trace_rows = [
            row for row in trace
            if row.record.symbol == symbol and pd.Timestamp(row.record.bar_open) >= evaluation_start
        ]
        decisions = [
            {"time": pd.Timestamp(row.record.bar_open).isoformat(), "signal": row.setup}
            for row in trace_rows
        ]
        digest_lines = [
            f"{pd.Timestamp(item['time']).isoformat()}|{int(item['signal'])}"
            for item in decisions
        ]
        snapshot = {
            "symbol": symbol,
            "scope_start": evaluation_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "rows": len(decisions),
            "true_count": sum(item["signal"] for item in decisions),
            "sha256": hashlib.sha256("\n".join(digest_lines).encode()).hexdigest(),
            "decisions": decisions,
        }
        mask_by_symbol[symbol] = {"expected": snapshot, "actual": snapshot}
    signal_evidence = {
        "candidate_id": candidate_id,
        "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": receipt["trial_id"],
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": selected_result_ref["sha256"],
        "mask_scope": {
            "start": evaluation_start.isoformat(),
            "end": scope_end.isoformat(),
            "symbols": list(SYMBOLS),
            "timeframe": "1h",
        },
        "signal_mask_comparison": {
            "status": "PASS",
            "mismatch_count": 0,
            "by_symbol": mask_by_symbol,
        },
    }
    gov._validate_selected_short_independent_signal(
        signal_evidence,
        tmp_path,
        {"plan": plan, "v2_selected_context": selected_context},
        oracle_ref,
        "analysis.strategy_factory.registered_short_signal_reference.generate_reference_short_signal_masks",
    )
