"""Selected-trial independent signal validation; governance owns admission."""
from __future__ import annotations
import hashlib
from pathlib import Path
import types
from typing import Any
from analysis.strategy_factory import research_governance as gov

def _validate_selected_short_independent_signal(
    evidence: dict[str, Any],
    root: Path,
    context: dict[str, Any],
    implementation_source_ref: dict[str, Any],
    implementation_name: str,
) -> None:
    """Run the pinned SHORT reference generator over captured market inputs.

    The reference implementation is a fixed, separately maintained module;
    no report-provided code is imported or executed. Its source must be a
    hash-verified code input in the immutable registration. The result is
    compared against the selected trial's persisted all-candle decision trace.
    """
    selected = context.get("v2_selected_context")
    plan = context.get("plan")
    if not isinstance(selected, dict) or not isinstance(plan, dict):
        raise ValueError(
            "CAPABILITY_REQUIRED: independent_signal requires a selected v2 trial and registered raw inputs"
        )
    if not gov._is_registered_short_execution_plan(plan):
        raise ValueError(
            "CAPABILITY_REQUIRED: independent_signal reference replay currently supports registered SHORT H96 only"
        )

    source_path = "analysis/strategy_factory/registered_short_signal_reference.py"
    references = plan.get("inputs")
    source_refs = [
        reference
        for reference in references
        if isinstance(reference, dict)
        and reference.get("role") == "code"
        and reference.get("path") == source_path
    ] if isinstance(references, list) else []
    if (
        len(source_refs) != 1
        or source_refs[0].get("role") != "code"
        or source_refs[0].get("path") != implementation_source_ref.get("path")
        or source_refs[0].get("sha256") != implementation_source_ref.get("sha256")
    ):
        raise ValueError(
            "CAPABILITY_REQUIRED: the independent SHORT reference source must be uniquely pinned by registration"
        )

    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs

    captured_inputs = verify_registered_inputs(root, references)
    captured_source = captured_inputs.require(source_refs[0])
    live_source_path = (root / source_path).resolve(strict=True)
    try:
        live_source_path.relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise ValueError("independent SHORT reference source escaped the project root") from exc
    live_source = live_source_path.read_bytes()
    trusted_source_path = Path(gov.__file__).resolve().parent / Path(source_path).name
    try:
        trusted_source = trusted_source_path.read_bytes()
    except OSError as exc:
        raise ValueError(
            "independent SHORT trusted reference implementation is unavailable"
        ) from exc
    if captured_source.verified_bytes != trusted_source:
        raise ValueError(
            "independent SHORT reference source does not match the validator-pinned trusted implementation"
        )
    if (
        hashlib.sha256(captured_source.verified_bytes).hexdigest() != source_refs[0].get("sha256")
        or captured_source.verified_bytes != live_source
        or hashlib.sha256(live_source).hexdigest() != source_refs[0].get("sha256")
        or implementation_name
        != "analysis.strategy_factory.registered_short_signal_reference.generate_reference_short_signal_masks"
    ):
        raise ValueError("independent SHORT reference source drifted or implementation identity mismatched")

    identity = plan.get("strategy_identity")
    registration = selected.get("registration")
    result_ref = selected.get("selected_result_ref")
    result = selected.get("selected_result")
    receipt = selected.get("selected_receipt")
    if (
        not isinstance(identity, dict)
        or not isinstance(registration, dict)
        or not isinstance(result_ref, dict)
        or not isinstance(result, dict)
        or not isinstance(receipt, dict)
        or result_ref.get("sha256") != selected.get("selected_result_sha256")
        or selected.get("selected_result_sha256") != evidence.get("selected_result_sha256")
        or receipt.get("receipt_hash") != selected.get("selected_receipt_hash")
        or receipt.get("trial_id") != selected.get("selected_trial_id")
        or receipt.get("strategy_identity_hash") != identity.get("identity_hash")
    ):
        raise ValueError("independent_signal selected result/receipt provenance is malformed")
    expected_binding = {
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "experiment_id": plan.get("experiment_id"),
        "registration_hash": registration.get("registration_hash"),
        "strategy_identity_hash": identity.get("identity_hash"),
        "selected_trial_id": selected.get("selected_trial_id"),
        "selected_receipt_hash": receipt.get("receipt_hash"),
        "selected_result_sha256": result_ref.get("sha256"),
    }
    if any(evidence.get(key) != value for key, value in expected_binding.items()):
        raise ValueError("independent_signal evidence differs from the selected registered trial")
    persisted_result = gov._read_verified_json(root, result_ref)
    if persisted_result != result:
        raise ValueError("independent_signal selected result differs from its verified artifact")

    execution_artifacts = result.get("execution_artifacts")
    if not isinstance(execution_artifacts, dict):
        raise ValueError("independent_signal selected SHORT trial has no execution artifacts")
    execution_ref = execution_artifacts.get("execution")
    trace_ref = execution_artifacts.get("decision_trace")
    if (
        not isinstance(execution_ref, dict)
        or not isinstance(trace_ref, dict)
        or selected.get("selected_execution_ref") != execution_ref
    ):
        raise ValueError("independent_signal selected SHORT execution/trace references are malformed")

    from analysis.strategy_factory.registered_short_execution import (
        validate_registered_short_execution_artifacts,
    )

    if "portfolio_diagnostic" in execution_artifacts:
        gov.validate_registered_trial_result(root, result, receipt, plan)
    else:
        validate_registered_short_execution_artifacts(root, result, receipt, plan)
    execution = gov._read_verified_json(root, execution_ref)
    trace_payload = gov._read_verified_json(root, trace_ref)
    from analysis.strategy_factory.decision_trace import deserialize_decision_trace

    trace = deserialize_decision_trace(
        trace_payload,
        expected_strategy_identity_hash=identity.get("identity_hash"),
        expected_engine_input_hash=execution.get("engine_input_hash"),
    )

    from analysis.strategy_factory.registered_long_input_adapter import (
        _find_ref,
        _load_context,
        _registered_market_scope,
        _validate_context_availability_for_hourly_decisions,
        _validate_oi_metric_value_availability,
        _validate_oi_observations,
    )
    from analysis.strategy_factory.registered_short_raw_reference import (
        SYMBOLS as SHORT_RAW_SYMBOLS,
        ShortRawReferenceTables,
        prepare_registered_short_raw_reference,
    )
    from analysis.strategy_factory.registered_short_input_adapter import (
        SHORT_CANDIDATE_REGIMES,
        _json_payload,
        _preregistered_quantiles,
        _quantile_source_ref,
        _registered_embargo,
    )
    # Execute precisely the bytes already captured and hash-verified above.
    # Loading by path here would reopen a TOCTOU window and could consult stale
    # bytecode even though the registered source bytes passed verification.
    reference_module = types.ModuleType(
        "_tradebotu_registered_short_signal_reference_pinned"
    )
    reference_module.__file__ = str(live_source_path)
    try:
        compiled_reference = compile(
            captured_source.verified_bytes,
            str(live_source_path),
            "exec",
        )
        exec(compiled_reference, reference_module.__dict__)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError("independent SHORT pinned reference source cannot be compiled") from exc
    generate_reference_short_signal_masks = getattr(
        reference_module, "generate_reference_short_signal_masks", None
    )
    if not callable(generate_reference_short_signal_masks):
        raise ValueError("independent SHORT reference implementation entry point is missing")

    candidate = (plan.get("candidate_id"), plan.get("candidate_version"))
    regime_id = SHORT_CANDIDATE_REGIMES.get(candidate)
    if not isinstance(regime_id, str):
        raise ValueError("independent_signal selected SHORT candidate has no registered regime")
    from research.validation.raw_reference import rebuild_registered_reference_frames
    import pandas as pd
    market_scope, generator_frames = rebuild_registered_reference_frames(plan, captured_inputs)
    source_ref = _quantile_source_ref(references)
    source_payload = _json_payload(
        captured_inputs, source_ref, "quantile source", adapter="SHORT"
    )
    quantiles = _preregistered_quantiles(source_payload, regime_id=regime_id)
    reference_masks = generate_reference_short_signal_masks(
        generator_frames,
        regime_id=regime_id,
        quantiles=quantiles,
        embargo_bars=_registered_embargo(plan),
        final_inference_policy=plan.get("execution", {}).get("rolling_final_inference_policy", "require_complete"),
    )

    scope = plan.get("scope")
    split = plan.get("split")
    if not isinstance(scope, dict) or not isinstance(split, dict):
        raise ValueError("independent_signal registered scope/split is malformed")
    scope_start = gov._evidence_time(scope.get("start"), "independent_signal scope start")
    scope_end = gov._evidence_time(scope.get("end"), "independent_signal scope end")
    expected_index = market_scope.expected_scope
    expected_keys = {
        (symbol, stamp.isoformat())
        for symbol in scope.get("symbols", [])
        for stamp in expected_index
    }
    trace_masks: dict[str, dict[str, bool]] = {symbol: {} for symbol in scope.get("symbols", [])}
    for row in trace.rows:
        key = (row.record.symbol, row.record.bar_open)
        if row.record.symbol not in trace_masks or key[1] in trace_masks[row.record.symbol]:
            raise ValueError("independent_signal selected decision trace contains unknown or duplicate bars")
        trace_masks[row.record.symbol][key[1]] = row.setup
    if {
        (symbol, stamp)
        for symbol, decisions in trace_masks.items()
        for stamp in decisions
    } != expected_keys:
        raise ValueError("independent_signal selected trace does not cover every registered candle")

    full_true_count = 0
    for symbol in sorted(trace_masks):
        mask = reference_masks.get(symbol)
        if mask is None or not expected_index.isin(mask.index).all():
            raise ValueError(f"independent_signal oracle omitted registered bars for {symbol}")
        expected_values = mask.reindex(expected_index).astype(bool).tolist()
        actual_values = [trace_masks[symbol][stamp.isoformat()] for stamp in expected_index]
        if expected_values != actual_values:
            mismatch_count = sum(left != right for left, right in zip(expected_values, actual_values, strict=True))
            raise ValueError(
                f"independent_signal raw-mask parity failed for {symbol}: {mismatch_count} mismatches"
            )
        full_true_count += sum(expected_values)

    mask_comparison = evidence.get("signal_mask_comparison")
    by_symbol = mask_comparison.get("by_symbol") if isinstance(mask_comparison, dict) else None
    if not isinstance(by_symbol, dict) or set(by_symbol) != set(trace_masks):
        raise ValueError("independent_signal mask evidence does not cover the selected trace symbols")
    evaluation_start = gov._evidence_time(
        split.get("evaluation_start", scope.get("start")),
        "independent_signal evaluation start",
    )
    if not scope_start <= evaluation_start < scope_end:
        raise ValueError("independent_signal evaluation window is outside its registered scope")
    for symbol, detail in by_symbol.items():
        if not isinstance(detail, dict):
            raise ValueError("independent_signal per-symbol mask evidence is malformed")
        expected_snapshot, actual_snapshot = detail.get("expected"), detail.get("actual")
        for snapshot, mask_is_reference in (
            (expected_snapshot, True),
            (actual_snapshot, False),
        ):
            if not isinstance(snapshot, dict):
                raise ValueError("independent_signal mask snapshot is malformed")
            decisions = snapshot.get("decisions")
            if not isinstance(decisions, list):
                raise ValueError("independent_signal mask snapshot decisions are missing")
            expected_decisions = [
                (stamp.to_pydatetime(), bool(reference_masks[symbol].loc[stamp]))
                if mask_is_reference
                else (stamp.to_pydatetime(), trace_masks[symbol][stamp.isoformat()])
                for stamp in expected_index
                if evaluation_start <= stamp.to_pydatetime() < scope_end
            ]
            observed_decisions = [
                (
                    gov._evidence_time(
                        decision.get("time", decision.get("timestamp")),
                        f"independent_signal {symbol} snapshot time",
                    ),
                    decision.get("signal"),
                )
                for decision in decisions
                if isinstance(decision, dict)
            ]
            if observed_decisions != expected_decisions:
                raise ValueError(
                    f"independent_signal {symbol} mask snapshot is not derived from the registered raw replay"
                )

    if full_true_count <= 0:
        raise ValueError("independent_signal oracle emitted no registered setup decisions")


def validate_independent_signal_gate(name, evidence, root, context, expected_status):
    if evidence.get('source_read_guard') != 'PASS' or evidence.get('parity_comparison') != 'PASS':
        raise ValueError('independent_signal PASS requires source-read and parity PASS evidence')
    generated = evidence.get('generated_event_count')
    if type(generated) is not int or generated <= 0:
        raise ValueError('independent_signal PASS requires positive generated event count')
    implementation_ref = evidence.get('implementation_artifact')
    comparison_ref = evidence.get('comparison_artifact')
    if not isinstance(implementation_ref, dict):
        raise ValueError('independent_signal PASS requires hashed implementation_artifact')
    if not isinstance(comparison_ref, dict):
        raise ValueError('independent_signal PASS requires hashed comparison_artifact')
    implementation_path, implementation = gov._read_structured_artifact(root, implementation_ref, 'independent_signal implementation artifact')
    gov._check_embedded_identity(implementation, evidence, 'independent_signal implementation artifact', required=True)
    implementation_source_ref = gov._first_artifact(implementation, ('implementation_source', 'source_artifact', 'source_code_artifact'))
    if implementation_source_ref is None:
        raise ValueError('independent_signal implementation artifact requires a hashed source artifact')
    implementation_source_path = gov.reference(root, implementation_source_ref)
    if implementation_source_path == implementation_path:
        raise ValueError('independent_signal implementation source must be distinct from its report')
    if implementation_source_path.suffix.lower() not in {'.py', '.pyw', '.ipynb'}:
        raise ValueError('independent_signal implementation source must be executable source')
    implementation_name = next((implementation.get(key) for key in ('implementation', 'implementation_path', 'signal_implementation') if isinstance(implementation.get(key), str) and implementation.get(key).strip()), None)
    if implementation_name is None:
        raise ValueError('independent_signal implementation artifact content missing implementation')
    if 'source_read_guard' in implementation and implementation.get('source_read_guard') != 'PASS':
        raise ValueError('independent_signal implementation artifact source-read guard failed')
    implementation_events = implementation.get('generated_event_count')
    if implementation_events is not None and (type(implementation_events) is not int or implementation_events <= 0):
        raise ValueError('independent_signal implementation artifact event count invalid')
    if implementation_events is not None and implementation_events != generated:
        raise ValueError('independent_signal implementation artifact event count mismatch')
    comparison_path, comparison = gov._read_structured_artifact(root, comparison_ref, 'independent_signal comparison artifact')
    gov._check_embedded_identity(comparison, evidence, 'independent_signal comparison artifact', required=True)
    comparison_source_ref = gov._first_artifact(comparison, ('source_artifact', 'input_artifact', 'baseline_artifact'))
    comparison_generated_ref = gov._first_artifact(comparison, ('generated_artifact', 'output_artifact', 'events_artifact'))
    if comparison_source_ref is None or comparison_generated_ref is None:
        raise ValueError('independent_signal comparison artifact requires hashed source and generated artifacts')
    comparison_source_path = gov.reference(root, comparison_source_ref)
    comparison_generated_path = gov.reference(root, comparison_generated_ref)
    if comparison_source_path == comparison_generated_path:
        raise ValueError('independent_signal comparison source and generated artifacts must be distinct')
    if comparison_source_path == comparison_path or comparison_generated_path == comparison_path:
        raise ValueError('independent_signal comparison inputs must be distinct from its report')
    if comparison.get('status') != 'PASS':
        raise ValueError('independent_signal comparison artifact must report PASS')
    for artifact in (evidence, implementation, comparison):
        if any((artifact.get(key) == 'same_implementation_reproducibility' for key in ('evidence_kind', 'provenance_kind', 'validation_kind'))) or artifact.get('independent_signal_implementation') is False:
            raise ValueError('same-implementation provenance cannot satisfy independent_signal')
    gov._validate_signal_comparison_artifacts(evidence, root, generated)
    count_keys = ('expected_count', 'actual_count', 'mismatch_count')
    return_keys = ('expected_net_bps', 'actual_net_bps')
    typed_counts = all((type(comparison.get(key)) is int for key in count_keys))
    typed_returns = all((type(comparison.get(key)) in {int, float} and gov.math.isfinite(comparison[key]) for key in return_keys))
    if any((key in comparison for key in count_keys)) and (not typed_counts):
        raise ValueError('independent_signal comparison artifact contains malformed parity counts')
    if any((key in comparison for key in return_keys)) and (not typed_returns):
        raise ValueError('independent_signal comparison artifact contains malformed parity returns')
    if not typed_counts and (not typed_returns):
        raise ValueError('independent_signal comparison artifact content missing parity measurements')
    if typed_counts and (comparison['expected_count'] < 0 or comparison['actual_count'] < 0 or comparison['mismatch_count'] < 0 or (comparison['mismatch_count'] > max(comparison['expected_count'], comparison['actual_count'])) or (comparison['expected_count'] != comparison['actual_count']) or (comparison['expected_count'] != generated)):
        raise ValueError('independent_signal comparison artifact contains inconsistent parity counts')
    if comparison.get('mismatch_count') is not None and comparison.get('mismatch_count') != 0:
        raise ValueError('independent_signal comparison artifact contains mismatches')
    if typed_returns and (not gov.math.isclose(comparison['expected_net_bps'], comparison['actual_net_bps'], abs_tol=1e-06)):
        raise ValueError('independent_signal comparison artifact contains inconsistent parity returns')
    mask_comparison = evidence.get('signal_mask_comparison')
    if not isinstance(mask_comparison, dict) or mask_comparison.get('status') != 'PASS':
        raise ValueError('independent_signal PASS requires full signal-mask parity')
    if type(mask_comparison.get('mismatch_count')) is not int or mask_comparison['mismatch_count'] != 0:
        raise ValueError('independent_signal full signal-mask comparison contains mismatches')
    by_symbol = mask_comparison.get('by_symbol')
    if not isinstance(by_symbol, dict) or not by_symbol:
        raise ValueError('independent_signal full signal-mask comparison requires symbol details')
    expected_start = expected_end = None
    expected_bar_seconds = None
    if isinstance(context, dict):
        plan = context.get('plan')
        scope = plan.get('scope') if isinstance(plan, dict) else None
        split = plan.get('split') if isinstance(plan, dict) else None
        mask_scope = evidence.get('mask_scope')
        if not isinstance(scope, dict) or not isinstance(split, dict) or (not isinstance(mask_scope, dict)):
            raise ValueError('independent_signal full signal-mask comparison requires registered scope metadata')
        expected_start = gov._evidence_time(split.get('evaluation_start', scope.get('start')), 'independent_signal registered mask start')
        expected_end = gov._evidence_time(scope.get('end'), 'independent_signal registered mask end')
        declared_start = gov._evidence_time(mask_scope.get('start'), 'independent_signal mask_scope.start')
        declared_end = gov._evidence_time(mask_scope.get('end'), 'independent_signal mask_scope.end')
        if declared_start != expected_start or declared_end != expected_end:
            raise ValueError('independent_signal mask scope does not match the registered validation window')
        expected_symbols = scope.get('symbols')
        if not isinstance(expected_symbols, list) or set(by_symbol) != set(expected_symbols):
            raise ValueError('independent_signal full signal-mask comparison does not cover registered symbols')
        if mask_scope.get('symbols') is not None and set(mask_scope.get('symbols', [])) != set(expected_symbols):
            raise ValueError('independent_signal mask scope symbols do not match the registered scope')
        if mask_scope.get('timeframe') != scope.get('timeframe'):
            raise ValueError('independent_signal mask scope timeframe does not match the registered scope')
        expected_bar_seconds = {'1h': 3600, '5m': 300}.get(scope.get('timeframe'))
    for symbol, detail in by_symbol.items():
        if not isinstance(symbol, str) or not isinstance(detail, dict):
            raise ValueError('independent_signal full signal-mask comparison is malformed')
        expected = detail.get('expected')
        actual = detail.get('actual')
        if not isinstance(expected, dict) or not isinstance(actual, dict):
            raise ValueError('independent_signal full signal-mask comparison lacks hashes')
        if expected.get('symbol') != symbol or actual.get('symbol') != symbol:
            raise ValueError('independent_signal signal-mask artifact is not bound to its symbol')
        for snapshot in (expected, actual):
            gov._validate_mask_snapshot(snapshot, f'independent_signal full signal-mask comparison {symbol}', expected_start=expected_start, expected_end=expected_end, bar_seconds=expected_bar_seconds)
            if expected['rows'] != actual['rows'] or expected['sha256'] != actual['sha256'] or expected.get('true_count') != actual.get('true_count'):
                raise ValueError('independent_signal full signal-mask comparison is not equal')
    selected_context = context.get('v2_selected_context') if isinstance(context, dict) else None
    if isinstance(selected_context, dict):
        validator = gov._validate_selected_short_independent_signal
        if gov._is_registered_long_execution_plan(context.get('plan', {})):
            from research.validation.long_independent_signal import validate_selected_long_independent_signal
            validator = validate_selected_long_independent_signal
        validator(evidence, root, context, implementation_source_ref, implementation_name)
        return
    raise ValueError('independent_signal PASS requires executing a distinct signal implementation over registered raw inputs')
