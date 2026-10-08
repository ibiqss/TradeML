from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from analysis.pipeline_contracts import DecisionRecord, StrategyIdentity, canonical_hash
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_long_input_adapter as long_adapter
from analysis.strategy_factory import registered_short_input_adapter as short_adapter
from analysis.strategy_factory import registered_short_raw_reference as raw_reference
from analysis.strategy_factory import registered_short_execution
from analysis.strategy_factory.decision_trace import BoundDecisionTrace, DecisionTraceRow
from analysis.strategy_factory.registered_long_input_adapter import (
    _find_ref,
    _load_context,
    _registered_market_scope,
    _validate_context_availability_for_hourly_decisions,
    _validate_oi_observations,
)
from analysis.strategy_factory.registered_short_input_adapter import (
    SHORT_CANDIDATE_REGIMES,
    _json_payload,
    _preregistered_quantiles,
    _quantile_source_ref,
    _registered_embargo,
)
from analysis.strategy_factory.registered_short_signal_reference import (
    generate_reference_short_signal_masks,
)
from analysis.strategy_factory.registered_trial_inputs import (
    RegisteredTrialInputs,
    verify_registered_inputs,
)
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS
from test_registered_short_input_adapter import _fixture as _raw_fixture
from test_registered_short_execution import _fixture as _execution_fixture
from test_research_governance_v2 import _plan as _v2_plan_fixture


_ORACLE_PATH = "analysis/strategy_factory/registered_short_signal_reference.py"
_ORACLE_NAME = (
    "analysis.strategy_factory.registered_short_signal_reference."
    "generate_reference_short_signal_masks"
)


def _write_json_ref(root, relative: str, value: dict) -> dict:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}


def _make_plan(root, *, oi_gap: str = "none"):
    candidate_id = IDS[2]
    candidate_version = short_adapter.SHORT_CANDIDATE_VERSION
    candidate_pair = (candidate_id, candidate_version)
    history_bars = 485 * 24
    raw_plan, raw_refs, index, _quantiles, _source_bytes = _raw_fixture(
        root,
        candidate_pair,
        history_bars=history_bars,
        scope_start_bar=0,
        scope_bars=history_bars,
        history_start="2024-01-01",
    )
    if oi_gap != "none":
        if oi_gap in {"interior", "final", "zero_close"}:
            metrics_ref = next(
                reference for reference in raw_refs
                if reference.get("input_kind") == "oi_metrics_5m"
                and reference.get("symbol") == "BTC"
            )
            metrics_path = root / metrics_ref["path"]
            metrics = pd.read_parquet(metrics_path)
            metric_clock = pd.DatetimeIndex(
                pd.to_datetime(metrics[metrics_ref["timestamp_column"]], utc=True)
            )
            missing_close = (
                index[460 * 24 + 100] + pd.Timedelta(minutes=55)
                if oi_gap in {"interior", "zero_close"}
                else index[-1] + pd.Timedelta(minutes=55)
            )
            if oi_gap == "final":
                metrics = metrics.loc[metric_clock <= missing_close]
                metric_clock = pd.DatetimeIndex(
                    pd.to_datetime(metrics[metrics_ref["timestamp_column"]], utc=True)
                )
            if oi_gap == "zero_close":
                metrics.loc[metric_clock == missing_close, "sum_open_interest"] = 0.0
            else:
                metrics = metrics.loc[metric_clock != missing_close]
            metrics.to_parquet(metrics_path, index=False)
            metrics_ref["sha256"] = gov.file_hash(metrics_path)
        elif oi_gap == "funding_tail":
            scope_end = pd.Timestamp(raw_plan["scope"]["end"])
            for funding_ref in (
                reference for reference in raw_refs
                if reference.get("input_kind") == "funding"
            ):
                funding_path = root / funding_ref["path"]
                funding = pd.read_parquet(funding_path)
                funding_clock = pd.DatetimeIndex(
                    pd.to_datetime(funding["timestamp"], utc=True)
                )
                funding = funding.loc[funding_clock < scope_end]
                funding.to_parquet(funding_path, index=False)
                funding_ref["sha256"] = gov.file_hash(funding_path)
        else:
            raise ValueError("unsupported raw input fault fixture")

    execution_plan, trial_spec, _, execution_inputs, _ = _execution_fixture(
        candidate_id=candidate_id,
    )
    identity_source_paths = {
        reference["path"]
        for reference in execution_plan["executable_source_artifacts"].values()
    }
    code_refs = []
    for entry in execution_inputs.verified_inputs:
        reference = dict(entry.reference)
        if reference.get("role") == "code" and reference.get("path") in identity_source_paths:
            destination = root / reference["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(entry.verified_bytes)
            code_refs.append(reference)

    oracle_bytes = (gov.ROOT / _ORACLE_PATH).read_bytes()
    oracle_ref = {
        "path": _ORACLE_PATH,
        "sha256": hashlib.sha256(oracle_bytes).hexdigest(),
        "role": "code",
    }
    oracle_copy = root / _ORACLE_PATH
    oracle_copy.parent.mkdir(parents=True, exist_ok=True)
    oracle_copy.write_bytes(oracle_bytes)
    code_refs.append(oracle_ref)

    plan = _v2_plan_fixture(root)
    plan.update(
        {
            "experiment_id": "registered_short_raw_governance_oracle",
            "candidate_id": candidate_id,
            "candidate_version": registered_short_execution.SHORT_REGISTERED_EXECUTION_VERSION,
            "candidate_family": candidate_id,
            "scope": raw_plan["scope"],
            "input_time_policy": raw_plan["input_time_policy"],
            "seed": trial_spec["seed"],
            "trial_specs": [trial_spec],
            "executable_source_artifacts": {
                role: dict(reference)
                for role, reference in execution_plan["executable_source_artifacts"].items()
            },
        }
    )
    plan["split"] = {
        "train_end": index[365 * 24].isoformat(),
        "evaluation_start": index[395 * 24].isoformat(),
        "holdout_start": index[455 * 24].isoformat(),
        "purge_bars": 96,
        "embargo_bars": 3,
        "holdout_previously_seen": True,
    }
    plan["execution"]["max_label_horizon_bars"] = 96
    plan["execution"]["entry_latency_bars"] = 0
    plan["selection"]["max_trials"] = 1
    plan["evaluated_periods"] = [{
        "period_id": "registered_validation_window",
        "start": plan["split"]["evaluation_start"],
        "end": plan["scope"]["end"],
        "previously_seen": True,
    }]
    plan["inputs"] = [
        *(reference for reference in plan["inputs"] if reference.get("role") != "code"),
        *raw_refs,
        *code_refs,
    ]
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = candidate_id
    identity["candidate_version"] = plan["candidate_version"]
    identity["executable_sources"] = {
        role: reference["sha256"]
        for role, reference in plan["executable_source_artifacts"].items()
    }
    identity.pop("identity_hash", None)
    from analysis.pipeline_contracts import strategy_definition_inputs
    identity["definition_inputs"] = strategy_definition_inputs(plan["inputs"])
    identity["identity_hash"] = canonical_hash(identity)
    plan["strategy_identity"] = identity

    registration_path = gov.register(plan, root)
    registration = gov.registration(root, registration_path)
    return plan, raw_refs, code_refs, registration, candidate_pair


def _verified_raw_tables(plan, raw_refs, root):
    inputs = verify_registered_inputs(root, plan["inputs"])
    scope = _registered_market_scope(plan, inputs, adapter="SHORT")
    tables = {}
    for symbol in SYMBOLS:
        ohlcv_ref = _find_ref(scope.refs, input_kind="ohlcv_1h", symbol=symbol, adapter="SHORT")
        flow_ref = _find_ref(scope.refs, input_kind="flow_1h", symbol=symbol, adapter="SHORT")
        metrics_ref = _find_ref(scope.refs, input_kind="oi_metrics_5m", symbol=symbol, adapter="SHORT")
        funding_ref = _find_ref(scope.refs, input_kind="funding", symbol=symbol, adapter="SHORT")
        assert ohlcv_ref is not None and flow_ref is not None
        assert metrics_ref is not None and funding_ref is not None
        ohlcv = inputs.load_ohlcv(
            ohlcv_ref,
            timeframe="1h",
            naive_timezone=scope.naive_timezone,
            expected_symbol=symbol,
            observed_available_at_column=ohlcv_ref.get("availability_column"),
        )
        assert ohlcv.attrs.get("observed_available_at") is not None
        if "timestamp" in ohlcv.columns:
            ohlcv = ohlcv.set_index("timestamp")
        ohlcv.index = pd.DatetimeIndex(pd.to_datetime(ohlcv.index, utc=True))
        flow, _, flow_clocks = _load_context(
            inputs, flow_ref, input_kind="flow_1h", symbol=symbol,
            naive_timezone=scope.naive_timezone,
            scope_start=scope.scope_start,
            scope_end=scope.scope_end,
            unknown_context_availability=scope.unknown_context_availability,
            adapter="SHORT",
        )
        metrics, _, metrics_clocks = _load_context(
            inputs, metrics_ref, input_kind="oi_metrics_5m", symbol=symbol,
            naive_timezone=scope.naive_timezone,
            scope_start=scope.scope_start,
            scope_end=scope.scope_end,
            unknown_context_availability=scope.unknown_context_availability,
            adapter="SHORT",
        )
        _validate_oi_observations(metrics, symbol=symbol, input_kind="oi_metrics_5m", adapter="SHORT")
        funding, _, funding_clocks = _load_context(
            inputs, funding_ref, input_kind="funding", symbol=symbol,
            naive_timezone=scope.naive_timezone,
            scope_start=scope.scope_start,
            scope_end=scope.scope_end,
            unknown_context_availability=scope.unknown_context_availability,
            adapter="SHORT",
        )
        for kind, clocks in (
            ("flow_1h", flow_clocks),
            ("oi_metrics_5m", metrics_clocks),
            ("funding", funding_clocks),
        ):
            _validate_context_availability_for_hourly_decisions(kind, clocks, ohlcv.index)
        tables[symbol] = raw_reference.ShortRawReferenceTables(
            ohlcv=ohlcv,
            flow=flow,
            oi_metrics_5m=metrics,
            funding=funding,
        )
    return inputs, scope, tables


@pytest.mark.parametrize("oi_gap", ["none", "interior", "final", "funding_tail", "zero_close"])
def test_governance_short_oracle_rebuilds_and_compares_full_raw_mask(
    tmp_path, monkeypatch, oi_gap
):
    plan, raw_refs, code_refs, registration, candidate_pair = _make_plan(
        tmp_path, oi_gap=oi_gap
    )
    inputs, scope, tables = _verified_raw_tables(plan, raw_refs, tmp_path)
    for reference in raw_refs:
        if reference.get("input_kind") == "ohlcv_1h":
            assert reference.get("availability_column") == "received_at"

    independent_frames = raw_reference.prepare_registered_short_raw_reference(tables)
    generator_index = pd.date_range(
        max(frame.index[0] for frame in independent_frames.values()),
        scope.scope_end,
        freq="1h",
        inclusive="left",
    )
    generator_frames = {
        symbol: frame.reindex(generator_index).copy()
        for symbol, frame in independent_frames.items()
    }
    regime_id = SHORT_CANDIDATE_REGIMES[candidate_pair]
    source_ref = _quantile_source_ref(plan["inputs"])
    source_payload = _json_payload(inputs, source_ref, "quantile source", adapter="SHORT")
    quantiles = _preregistered_quantiles(source_payload, regime_id=regime_id)
    masks = generate_reference_short_signal_masks(
        generator_frames,
        regime_id=regime_id,
        quantiles=quantiles,
        embargo_bars=_registered_embargo(plan),
    )
    if oi_gap in {"interior", "final", "zero_close"}:
        gap_stamp = (
            scope.expected_scope[460 * 24 + 100]
            if oi_gap in {"interior", "zero_close"}
            else scope.expected_scope[-1]
        )
        assert not masks["BTC"].loc[gap_stamp]

    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    engine_input_hash = "e" * 64
    trace_rows = []
    expected_index = scope.expected_scope
    for symbol in SYMBOLS:
        for stamp in expected_index:
            setup = bool(masks[symbol].loc[stamp])
            bar_open = stamp.isoformat()
            bar_close = (stamp + pd.Timedelta(hours=1)).isoformat()
            trace_rows.append(
                DecisionTraceRow(
                    record=DecisionRecord(
                        candidate_id=plan["candidate_id"],
                        symbol=symbol,
                        timeframe="1h",
                        decision="SIGNAL" if setup else "NO_SIGNAL",
                        reason="scheduled" if setup else "setup_false",
                        bar_open=bar_open,
                        bar_close=bar_close,
                        decision_at=bar_close,
                        strategy_identity_hash=identity.identity_hash,
                    ),
                    setup=setup,
                )
            )
    trace_payload = BoundDecisionTrace(
        strategy_identity=identity,
        rows=tuple(trace_rows),
        engine_input_hash=engine_input_hash,
    ).to_dict()

    execution_ref = _write_json_ref(
        tmp_path,
        "synthetic/independent_execution.json",
        {"engine_input_hash": engine_input_hash},
    )
    trace_ref = _write_json_ref(tmp_path, "synthetic/decision_trace.json", trace_payload)
    result = {"execution_artifacts": {"execution": execution_ref, "decision_trace": trace_ref}}
    result_ref = _write_json_ref(tmp_path, "synthetic/selected_result.json", result)
    trial_id = plan["trial_specs"][0]["trial_id"]
    receipt = {
        "trial_id": trial_id,
        "strategy_identity_hash": identity.identity_hash,
        "parameter_hash": plan["trial_specs"][0]["trial_config_hash"],
    }
    receipt["receipt_hash"] = canonical_hash(receipt)
    selected = {
        "registration": registration,
        "selected_result_ref": result_ref,
        "selected_result_sha256": result_ref["sha256"],
        "selected_result": result,
        "selected_receipt": receipt,
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_trial_id": trial_id,
        "selected_execution_ref": execution_ref,
    }
    evaluation_start = pd.Timestamp(plan["split"]["evaluation_start"])
    by_symbol = {}
    for symbol in SYMBOLS:
        decisions = [
            {"time": stamp.isoformat(), "signal": bool(masks[symbol].loc[stamp])}
            for stamp in expected_index
            if evaluation_start <= stamp < scope.scope_end
        ]
        by_symbol[symbol] = {
            "expected": {"decisions": decisions},
            "actual": {"decisions": list(decisions)},
        }
    evidence = {
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": identity.identity_hash,
        "selected_trial_id": trial_id,
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_ref["sha256"],
        "signal_mask_comparison": {"by_symbol": by_symbol},
    }
    context = {"plan": plan, "v2_selected_context": selected}

    raw_calls = []
    ohlcv_availability_calls = []
    prepare_raw = raw_reference.prepare_registered_short_raw_reference
    load_ohlcv = RegisteredTrialInputs.load_ohlcv

    def observed_load_ohlcv(registered_inputs, reference, **kwargs):
        frame = load_ohlcv(registered_inputs, reference, **kwargs)
        if reference.get("input_kind") == "ohlcv_1h":
            observed = frame.attrs.get("observed_available_at")
            assert observed is not None
            available = pd.DatetimeIndex(pd.to_datetime(observed, utc=True))
            candle_clock = (
                pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
                if "timestamp" in frame.columns
                else pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
            )
            assert not available.hasnans
            assert not (available > candle_clock + pd.Timedelta(hours=1)).any()
            captured = registered_inputs.require(reference)
            assert hashlib.sha256(captured.verified_bytes).hexdigest() == reference["sha256"]
            assert reference.get("availability_column") == "received_at"
            ohlcv_availability_calls.append(reference["symbol"])
        return frame

    def observed_raw_prepare(verified_tables):
        raw_calls.append(tuple(sorted(verified_tables)))
        for symbol in SYMBOLS:
            assert verified_tables[symbol].flow["available_at"].notna().all()
            assert verified_tables[symbol].oi_metrics_5m["available_at"].notna().all()
            assert verified_tables[symbol].funding["available_at"].notna().all()
        return prepare_raw(verified_tables)

    monkeypatch.setattr(raw_reference, "prepare_registered_short_raw_reference", observed_raw_prepare)
    monkeypatch.setattr(RegisteredTrialInputs, "load_ohlcv", observed_load_ohlcv)
    monkeypatch.setattr(
        long_adapter,
        "_prepare_registered_market_frames",
        lambda *_args, **_kwargs: pytest.fail("production feature preparation reached the SHORT oracle"),
    )
    monkeypatch.setattr(
        short_adapter,
        "_generator_frames",
        lambda *_args, **_kwargs: pytest.fail("production generator-frame builder reached the SHORT oracle"),
    )
    # This direct test targets raw signal reconstruction/comparison. Execution
    # artifact semantics are independently covered by the execution suite.
    monkeypatch.setattr(
        registered_short_execution,
        "validate_registered_short_execution_artifacts",
        lambda *_args, **_kwargs: None,
    )

    gov._validate_selected_short_independent_signal(
        evidence,
        tmp_path,
        context,
        next(reference for reference in code_refs if reference["path"] == _ORACLE_PATH),
        _ORACLE_NAME,
    )

    assert raw_calls == [tuple(SYMBOLS)]
    assert sorted(ohlcv_availability_calls) == sorted(SYMBOLS)
    assert set(masks) == set(SYMBOLS)
    assert all(mask.index.equals(expected_index) for mask in masks.values())
