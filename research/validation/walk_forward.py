"""Method-specific evidence validator. Governance remains the admission boundary."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from typing import Any
from analysis.strategy_factory import research_governance as gov


def _selected_walk_forward_replay(evidence: dict[str, Any], root: Path, context: dict[str, Any], report_folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recompute supported SHORT folds and bind persisted evidence and summaries."""
    selected = context.get('v2_selected_context')
    plan = context.get('plan')
    replay_ref = evidence.get(gov._SELECTED_WALK_FORWARD_REPLAY_FIELD)
    if not isinstance(replay_ref, dict) or set(replay_ref) != {'path', 'sha256'}:
        gov._walk_forward_capability_required('the selected trial has no persisted replay manifest')
    if not isinstance(selected, dict) or not isinstance(plan, dict):
        gov._walk_forward_capability_required('v2 selected-trial provenance is unavailable')
    if not (gov._is_registered_short_execution_plan(plan) or (gov._is_registered_long_execution_plan(plan) and plan.get('walk_forward_schedule', {}).get('method') == 'fixed_rule_forward_raw_execution_v1' and (plan.get('execution', {}).get('walk_forward_lifecycle') == 'continuous_shared_engine_v1'))):
        gov._walk_forward_capability_required('only the registered SHORT H96 fold-refit adapter is supported')
    registration = selected.get('registration')
    registration_ref = selected.get('registration_ref')
    trial_spec = selected.get('trial_spec')
    receipt = selected.get('selected_receipt')
    selected_result = selected.get('selected_result')
    result_ref = selected.get('selected_result_ref')
    if not isinstance(registration, dict) or not isinstance(registration_ref, dict) or set(registration_ref) != {'path', 'sha256'} or (not isinstance(plan.get('inputs'), list)) or (not plan['inputs']) or (registration.get('schema_version') != 'research_registration_v2') or (registration.get('plan') != plan) or (registration.get('registration_hash') != selected.get('registration_hash')) or (registration.get('registration_hash') != evidence.get('registration_hash')) or (not isinstance(trial_spec, dict)) or (not isinstance(receipt, dict)) or (not isinstance(selected_result, dict)) or (not isinstance(result_ref, dict)) or (set(result_ref) != {'path', 'sha256'}):
        raise ValueError('selected walk-forward registration or trial context is malformed')
    trial_specs = gov._trial_specs_by_id(plan)
    registered_spec = trial_specs.get(selected.get('selected_trial_id')) if trial_specs is not None else None
    selected_trial_id = selected.get('selected_trial_id')
    if not isinstance(registered_spec, dict) or registered_spec != trial_spec or trial_spec.get('trial_id') != selected_trial_id or (receipt.get('trial_id') != selected_trial_id) or (receipt.get('receipt_hash') != selected.get('selected_receipt_hash')) or (receipt.get('parameter_hash') != trial_spec.get('trial_config_hash')) or (receipt.get('strategy_identity_hash') != plan.get('strategy_identity', {}).get('identity_hash')) or (result_ref.get('sha256') != selected.get('selected_result_sha256')) or (selected.get('selected_result_sha256') != evidence.get('selected_result_sha256')) or (selected.get('selected_receipt_hash') != evidence.get('selected_receipt_hash')):
        raise ValueError('selected walk-forward winner differs from its registered trial')
    persisted_result = gov._read_verified_json(root, result_ref)
    if persisted_result != selected_result or persisted_result.get('trial_id') != selected_trial_id or persisted_result.get('receipt_hash') != receipt.get('receipt_hash') or (persisted_result.get('parameter_hash') != receipt.get('parameter_hash')):
        raise ValueError('selected walk-forward result differs from its verified receipt')
    manifest = gov._read_verified_json(root, replay_ref)
    if not isinstance(manifest, dict) or set(manifest) != gov._SELECTED_WALK_FORWARD_MANIFEST_FIELDS:
        raise ValueError('selected walk-forward replay manifest has an unsupported field set')
    if manifest.get('status') == 'CAPABILITY_REQUIRED':
        gov._walk_forward_capability_required('the persisted selected-trial replay is capability required')
    identity = plan.get('strategy_identity')
    schedule = plan.get('walk_forward_schedule')
    schedule_hash = schedule.get('schedule_sha256') if isinstance(schedule, dict) else None
    expected_manifest_bindings = {'artifact_kind': 'registered_selected_trial_walk_forward_replay', 'schema_version': 'selected_trial_walk_forward_replay_v1', 'status': 'EXECUTED', 'validation_status': 'NOT_VALIDATED', 'experiment_id': plan.get('experiment_id'), 'candidate_id': plan.get('candidate_id'), 'candidate_version': plan.get('candidate_version'), 'strategy_identity_hash': identity.get('identity_hash') if isinstance(identity, dict) else None, 'registration_hash': registration.get('registration_hash'), 'selected_trial_id': selected_trial_id, 'selected_receipt_hash': receipt.get('receipt_hash'), 'selected_result_sha256': result_ref.get('sha256'), 'fold_schedule_sha256': schedule_hash, 'registration_artifact': registration_ref}
    if any((manifest.get(key) != value for key, value in expected_manifest_bindings.items())):
        raise ValueError('selected walk-forward replay manifest binding mismatch')
    if not isinstance(manifest.get('report_sha256'), str) or not gov.re.fullmatch('[0-9a-f]{64}', manifest['report_sha256']) or (not isinstance(manifest.get('reason'), str)) or (not isinstance(manifest.get('folds'), list)):
        raise ValueError('selected walk-forward replay manifest is malformed')
    source_ref = manifest.get('source_replay_artifact')
    if not isinstance(source_ref, dict) or set(source_ref) != {'path', 'sha256'} or (not isinstance(manifest.get('source_replay_sha256'), str)) or (not gov.re.fullmatch('[0-9a-f]{64}', manifest['source_replay_sha256'])):
        raise ValueError('selected walk-forward source replay reference is malformed')
    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
    from analysis.strategy_factory import registered_walk_forward_execution as walk_forward
    captured_inputs = verify_registered_inputs(root, plan['inputs'])
    replay_function = walk_forward.replay_registered_walk_forward_folds
    replay_kwargs = {}
    if plan.get('execution', {}).get('walk_forward_lifecycle') == 'continuous_shared_engine_v1':
        replay_function = walk_forward.replay_registered_forward_isolated
        replay_kwargs = {'project_root': root}
    recomputed = replay_function(registration, trial_spec, receipt, result_ref, captured_inputs, **replay_kwargs)
    if not isinstance(recomputed, dict):
        raise ValueError('registered SHORT walk-forward recomputation returned malformed output')
    if recomputed.get('status') != 'EXECUTED':
        gov._walk_forward_capability_required('the registered SHORT fold schedule is unsupported by its refit adapter')
    walk_forward.validate_registered_walk_forward_replay(recomputed, plan)
    if plan.get('execution', {}).get('walk_forward_lifecycle') == 'continuous_shared_engine_v1':
        if recomputed.get('continuous_execution', {}).get('lifecycle_status') != 'COMPLETE':
            raise ValueError('NON_COMPARABLE: continuous forward lifecycle/runoff is incomplete')
    source_replay = gov._read_verified_json(root, source_ref)
    recomputed_source_hash = gov.digest(recomputed)
    if source_replay != recomputed or manifest.get('source_replay_sha256') != recomputed_source_hash or gov.digest(source_replay) != recomputed_source_hash or (manifest.get('reason') != recomputed.get('reason')):
        raise ValueError('persisted selected walk-forward source replay differs from recomputation')
    from analysis.strategy_factory.temporal_validation import WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS
    recomputed_folds = recomputed.get('folds')
    persisted_folds = manifest.get('folds')
    if not isinstance(recomputed_folds, list) or len(recomputed_folds) != len(persisted_folds) or len(recomputed_folds) != len(report_folds):
        raise ValueError('selected walk-forward manifest fold count differs from recomputation')
    binding_keys = ('candidate_id', 'candidate_version', 'strategy_identity_hash', 'registration_hash', 'selected_trial_id', 'selected_receipt_hash', 'selected_result_sha256', 'fold_schedule_sha256', 'raw_input_hashes', 'fold_id', 'symbol', 'train_start', 'train_end_exclusive', 'test_start', 'test_end_exclusive')
    summaries: list[dict[str, Any]] = []
    seen_paths = {gov._registered_path_key(replay_ref.get('path'))}

    def register_persisted_reference(reference: Any, label: str) -> dict[str, Any]:
        if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'} or (not isinstance(reference.get('sha256'), str)) or (not gov.re.fullmatch('[0-9a-f]{64}', reference['sha256'])):
            raise ValueError(f'{label} reference is malformed')
        path_key = gov._registered_path_key(reference.get('path'))
        if not path_key or path_key in seen_paths:
            raise ValueError('selected walk-forward replay contains duplicate artifact paths')
        seen_paths.add(path_key)
        return reference
    register_persisted_reference(source_ref, 'selected walk-forward source replay')
    for fold_index, (computed_fold, manifest_fold) in enumerate(zip(recomputed_folds, persisted_folds, strict=True)):
        if not isinstance(computed_fold, dict) or not isinstance(manifest_fold, dict):
            raise ValueError('selected walk-forward replay contains a malformed fold')
        expected_binding = {key: computed_fold.get(key) for key in binding_keys}
        if set(manifest_fold) != {'fold_id', 'symbol', 'status', 'binding', 'refit_evidence_sha256', 'artifacts', 'artifact_payload_sha256'} or manifest_fold.get('fold_id') != computed_fold.get('fold_id') or manifest_fold.get('symbol') != computed_fold.get('symbol') or (manifest_fold.get('status') != computed_fold.get('status')) or (manifest_fold.get('binding') != expected_binding) or (manifest_fold.get('refit_evidence_sha256') != computed_fold.get('refit_evidence_sha256')):
            raise ValueError(f'selected walk-forward manifest fold[{fold_index}] differs from recomputation')
        computed_artifacts = computed_fold.get('artifacts')
        artifact_refs = manifest_fold.get('artifacts')
        artifact_hashes = manifest_fold.get('artifact_payload_sha256')
        if not isinstance(computed_artifacts, dict) or set(computed_artifacts) != set(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS) or (not isinstance(artifact_refs, dict)) or (set(artifact_refs) != set(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS)) or (not isinstance(artifact_hashes, dict)) or (set(artifact_hashes) != set(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS)):
            raise ValueError(f'selected walk-forward manifest fold[{fold_index}] artifact roster mismatch')
        for artifact_name in WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS:
            expected_payload = computed_artifacts[artifact_name]
            if not isinstance(expected_payload, dict) or expected_payload.get('artifact_sha256') != gov.digest({key: value for key, value in expected_payload.items() if key != 'artifact_sha256'}):
                raise ValueError(f'recomputed walk-forward {artifact_name} hash is invalid')
            if artifact_hashes.get(artifact_name) != expected_payload.get('artifact_sha256'):
                raise ValueError(f'selected walk-forward manifest {artifact_name} hash differs from recomputation')
            artifact_ref = register_persisted_reference(artifact_refs[artifact_name], f'selected walk-forward {artifact_name}')
            persisted_payload = gov._read_verified_json(root, artifact_ref)
            if persisted_payload != expected_payload:
                raise ValueError(f'persisted selected walk-forward fold[{fold_index}] {artifact_name} differs from recomputation')
        ledger = computed_artifacts['trade_ledger']
        ledger_rows = ledger.get('rows')
        if not isinstance(ledger_rows, list):
            raise ValueError('recomputed walk-forward trade ledger requires persisted rows')
        trade_count, net_bps = gov._rows_summary(ledger_rows, f'recomputed walk-forward fold[{fold_index}] trades')
        report_fold = report_folds[fold_index]
        if report_fold.get('fold_id') != computed_fold.get('fold_id') or report_fold.get('symbol', '').upper() != str(computed_fold.get('symbol', '')).upper() or report_fold.get('trades') != trade_count or ('net_bps' not in report_fold):
            raise ValueError(f'walk_forward report fold[{fold_index}] trade summary differs from recomputed output')
        try:
            gov._assert_close(report_fold['net_bps'], net_bps, f'walk_forward report fold[{fold_index}] net bps')
        except ValueError as exc:
            raise ValueError(f'walk_forward report fold[{fold_index}] trade summary differs from recomputed output') from exc
        summaries.append({'fold_id': computed_fold['fold_id'], 'symbol': computed_fold['symbol'], 'trades': trade_count, 'net_bps': net_bps})
    return summaries

def validate_walk_forward_gate(name, evidence, root, context, expected_status):
    gov._require_evidence_identity(evidence, 'walk_forward PASS')
    folds = evidence.get('folds')
    if not isinstance(folds, list) or not folds:
        raise ValueError('walk_forward PASS requires non-empty typed refit folds')
    for count_key in ('windows', 'refit_folds'):
        count = evidence.get(count_key)
        if type(count) is not int or count <= 0 or count != len(folds):
            raise ValueError(f'walk_forward PASS {count_key} must equal the persisted fold count')
    fold_artifacts = evidence.get('fold_artifacts')
    refit_artifacts = evidence.get('refit_artifacts')
    if isinstance(fold_artifacts, list) and len(fold_artifacts) != len(folds):
        raise ValueError('walk_forward fold_artifacts list must contain exactly one artifact per fold')
    if isinstance(refit_artifacts, list) and len(refit_artifacts) != len(folds):
        raise ValueError('walk_forward refit_artifacts list must contain exactly one artifact per fold')
    purge = evidence.get('purge_bars')
    embargo = evidence.get('embargo_bars')
    if type(purge) is not int or purge < 0 or type(embargo) is not int or (embargo < 0):
        raise ValueError('walk_forward PASS requires typed purge and embargo bars')
    if type(evidence.get('label_horizon_bars')) is not int or evidence['label_horizon_bars'] < 1:
        raise ValueError('walk_forward PASS requires a positive label horizon')
    timeframe = evidence.get('timeframe')
    registered_plan: dict[str, Any] | None = None
    registered_scope: dict[str, Any] | None = None
    registered_split: dict[str, Any] | None = None
    registered_execution: dict[str, Any] | None = None
    if isinstance(context, dict):
        registered_plan = context.get('plan')
        if not isinstance(registered_plan, dict):
            raise ValueError('walk_forward PASS requires the registered plan context')
        registered_scope = registered_plan.get('scope')
        registered_split = registered_plan.get('split')
        registered_execution = registered_plan.get('execution')
        if not all((isinstance(value, dict) for value in (registered_scope, registered_split, registered_execution))):
            raise ValueError('walk_forward PASS requires registered scope/split/execution metadata')
        registered_timeframe = registered_scope.get('timeframe')
        if timeframe != registered_timeframe:
            raise ValueError('walk_forward timeframe disagrees with the registered plan')
        registered_bar_seconds = {'1h': 3600, '5m': 300}.get(registered_timeframe)
        if registered_bar_seconds is None:
            raise ValueError('walk_forward registered timeframe is unsupported')
        registered_purge = registered_split.get('purge_bars')
        registered_embargo = registered_split.get('embargo_bars')
        registered_horizon = registered_execution.get('max_label_horizon_bars')
        if type(registered_purge) is not int or type(registered_embargo) is not int or type(registered_horizon) is not int or (purge != registered_purge) or (embargo != registered_embargo) or (evidence['label_horizon_bars'] != registered_horizon):
            raise ValueError('walk_forward purge/embargo/horizon disagree with the registered plan')
    bar_seconds = evidence.get('bar_interval_seconds')
    if bar_seconds is None:
        bar_seconds = {'1h': 3600, '5m': 300}.get(timeframe, 3600)
    if type(bar_seconds) is not int or bar_seconds <= 0:
        raise ValueError('walk_forward PASS requires a positive bar interval')
    if registered_scope is not None and bar_seconds != {'1h': 3600, '5m': 300}.get(registered_scope.get('timeframe')):
        raise ValueError('walk_forward bar interval disagrees with the registered plan')
    registered_symbols = {symbol.upper() for symbol in (registered_scope or {}).get('symbols', []) if isinstance(symbol, str) and symbol.strip()}
    registered_start = gov._evidence_time(registered_scope['start'], 'walk_forward registered scope.start') if registered_scope is not None else None
    registered_end = gov._evidence_time(registered_scope['end'], 'walk_forward registered scope.end') if registered_scope is not None else None
    evaluation_start = gov._evidence_time(registered_split['evaluation_start'], 'walk_forward registered evaluation_start') if registered_split is not None else None
    holdout_start = gov._evidence_time(registered_split['holdout_start'], 'walk_forward registered holdout_start') if registered_split is not None and registered_split.get('holdout_start') is not None else None
    windows: dict[str, list[tuple[datetime, datetime]]] = {}
    refit_ids: set[str] = set()
    fold_ids: set[str] = set()
    fold_net_returns: list[float] = []
    for fold_index, fold in enumerate(folds):
        if not isinstance(fold, dict):
            raise ValueError('walk_forward PASS contains a malformed fold')
        declared_fold_index = fold.get('fold_index', fold.get('index'))
        if type(declared_fold_index) is not int or declared_fold_index != fold_index:
            raise ValueError('walk_forward PASS requires explicit enumerated fold indices')
        if type(fold.get('train_rows')) is not int or fold['train_rows'] <= 0:
            raise ValueError('walk_forward PASS requires positive train row counts')
        if type(fold.get('trades')) is not int or fold['trades'] < 0:
            raise ValueError('walk_forward PASS requires typed fold trade counts')
        train_start = gov._evidence_time(fold.get('train_start'), 'walk_forward train_start')
        train_end = gov._evidence_time(fold.get('train_end'), 'walk_forward train_end')
        test_start = gov._evidence_time(fold.get('test_start'), 'walk_forward test_start')
        test_end = gov._evidence_time(fold.get('test_end'), 'walk_forward test_end')
        if not train_start < train_end <= test_start < test_end:
            raise ValueError('walk_forward PASS contains non-chronological train/test bounds')
        fold_symbol = fold.get('symbol')
        if not isinstance(fold_symbol, str) or not fold_symbol.strip():
            raise ValueError('walk_forward PASS requires an explicit fold symbol')
        fold_symbol = fold_symbol.upper()
        if registered_scope is not None and fold_symbol not in registered_symbols and (fold_symbol != '__ALL__'):
            raise ValueError('walk_forward fold symbol is outside the registered scope')
        if registered_start is not None and (train_start < registered_start or test_start < (evaluation_start or registered_start) or test_end > (holdout_start or registered_end) or (test_end > registered_end)):
            raise ValueError('walk_forward fold is outside the registered evaluation/holdout scope')
        fold_purge = fold.get('purge_bars', purge)
        fold_embargo = fold.get('embargo_bars', embargo)
        if type(fold_purge) is not int or fold_purge < evidence['label_horizon_bars']:
            raise ValueError('walk_forward PASS purge is shorter than the label horizon')
        if type(fold_embargo) is not int or fold_embargo < 0:
            raise ValueError('walk_forward PASS contains invalid fold embargo')
        if registered_split is not None and (fold_purge != purge or fold_embargo != embargo):
            raise ValueError('walk_forward fold purge/embargo disagree with the registered plan')
        gap_seconds = (test_start - train_end).total_seconds()
        required_gap_seconds = (fold_purge + fold_embargo) * bar_seconds
        if gap_seconds <= 0:
            raise ValueError('walk_forward PASS requires a non-zero purge/embargo temporal gap')
        if gap_seconds + 1e-09 < required_gap_seconds:
            raise ValueError('walk_forward PASS temporal gap is shorter than purge and embargo')
        refit = fold.get('refit') or fold.get('refit_evidence')
        if not isinstance(refit, dict) or refit.get('status') != 'PASS':
            raise ValueError('walk_forward PASS requires explicit refit evidence')
        refit_id = refit.get('model_hash') or refit.get('refit_id') or refit.get('model_id')
        if not isinstance(refit_id, str) or not refit_id.strip() or refit_id in refit_ids:
            raise ValueError('walk_forward PASS requires unique refit identities')
        fold_id = fold.get('fold_id', fold.get('id'))
        if fold_id is not None:
            if not isinstance(fold_id, str) or not fold_id.strip() or fold_id in fold_ids:
                raise ValueError('walk_forward PASS requires unique fold identities')
            fold_ids.add(fold_id)
        result_ref = gov._first_artifact(fold, ('result_artifact', 'fold_artifact', 'artifact', 'rows_artifact', 'test_artifact'))
        if result_ref is None:
            if isinstance(fold_artifacts, list):
                result_ref = gov._indexed_artifact(fold_artifacts, fold_index, 'walk_forward fold_artifacts', ('fold_index', 'index'), len(folds))
            elif isinstance(fold_artifacts, dict):
                fold_key = fold.get('fold_id', fold.get('id', str(fold_index)))
                result_ref = fold_artifacts.get(str(fold_key))
        if not gov._declared_artifact(result_ref):
            raise ValueError('walk_forward PASS requires identity-bound fold result artifacts')
        result = gov._identity_artifact(root, result_ref, evidence, 'walk_forward fold result artifact')
        if result.get('status') not in (None, 'PASS'):
            raise ValueError('walk_forward fold result artifact must report PASS')
        for key in ('candidate_id', 'candidate_version', 'registration_hash'):
            if result.get(key) != evidence[key]:
                raise ValueError(f'walk_forward fold result artifact identity mismatch: {key}')
        if 'fold_id' in result and 'fold_id' in fold and (result['fold_id'] != fold['fold_id']):
            raise ValueError('walk_forward fold result artifact identity mismatch: fold_id')
        for key in ('train_rows',):
            if key in result:
                if type(result[key]) is not int or result[key] <= 0 or result[key] != fold[key]:
                    raise ValueError('walk_forward fold result artifact disagrees with train rows')
        result_rows = gov._persisted_rows(result, 'walk_forward fold result artifact', ('test_rows', 'test_trades', 'rows', 'trades', 'events'))
        previous_test_time: datetime | None = None
        for row_index, row in enumerate(result_rows):
            test_time = gov._row_time(row, f'walk_forward fold {fold_index} test row[{row_index}]')
            if not test_start <= test_time < test_end:
                raise ValueError('walk_forward test row is outside its test window')
            if previous_test_time is not None and test_time <= previous_test_time:
                raise ValueError('walk_forward test rows must be strictly chronological')
            previous_test_time = test_time
        result_trade_count, result_net_bps = gov._rows_summary(result_rows, 'walk_forward fold result rows')
        if fold['trades'] != result_trade_count:
            raise ValueError('walk_forward fold result artifact disagrees with fold trade count')
        for key in ('trades', 'trade_count'):
            if key in result and (type(result[key]) is not int or result[key] != result_trade_count):
                raise ValueError('walk_forward fold result artifact disagrees with persisted trade rows')
        for key in ('net_bps', 'net_return_bps', 'pnl_bps'):
            if key in result:
                gov._assert_close(result[key], result_net_bps, 'walk_forward fold result net bps')
        if 'net_bps' in fold:
            gov._assert_close(fold['net_bps'], result_net_bps, 'walk_forward fold net bps')
        fold_net_returns.append(result_net_bps)
        refit_ref = gov._first_artifact(refit, ('artifact', 'refit_artifact', 'evidence'))
        if refit_ref is None:
            if isinstance(refit_artifacts, list):
                refit_ref = gov._indexed_artifact(refit_artifacts, fold_index, 'walk_forward refit_artifacts', ('refit_index', 'fold_index', 'index'), len(folds))
            elif isinstance(refit_artifacts, dict):
                refit_ref = refit_artifacts.get(refit_id) or refit_artifacts.get(str(fold_index))
        if not gov._declared_artifact(refit_ref):
            raise ValueError('walk_forward PASS requires identity-bound refit artifacts')
        refit_payload = gov._identity_artifact(root, refit_ref, evidence, 'walk_forward refit artifact')
        if refit_payload.get('status') not in (None, 'PASS'):
            raise ValueError('walk_forward refit artifact must report PASS')
        persisted_refit_id = refit_payload.get('model_hash') or refit_payload.get('refit_id') or refit_payload.get('model_id')
        if persisted_refit_id != refit_id:
            raise ValueError('walk_forward refit artifact identity mismatch')
        gov._validate_refit_artifact(refit_payload, fold, label=f'walk_forward refit artifact {fold_index}', bar_seconds=bar_seconds)
        refit_ids.add(refit_id)
        symbol = str(fold.get('symbol', '__all__'))
        windows.setdefault(symbol, []).append((test_start, test_end))
    for values in windows.values():
        values.sort()
        if any((previous_end > current_start for (_, previous_end), (current_start, _) in zip(values, values[1:]))):
            raise ValueError('walk_forward PASS contains overlapping test windows')
    aggregate_oos_net_bps = gov.math.fsum(fold_net_returns)
    declared_oos_net = evidence.get('aggregate_oos_net_bps')
    if declared_oos_net is not None:
        gov._assert_close(declared_oos_net, aggregate_oos_net_bps, 'walk_forward aggregate OOS net')
    minimum_oos_net = 0.0
    plan = context.get('plan') if isinstance(context, dict) else None
    execution = plan.get('execution') if isinstance(plan, dict) else None
    if isinstance(context, dict) and (not isinstance(execution, dict) or 'walk_forward_min_net_bps' not in execution):
        raise ValueError('walk_forward PASS requires a preregistered net-return threshold')
    if isinstance(execution, dict):
        minimum_oos_net = execution['walk_forward_min_net_bps']
        if not gov._finite_number(minimum_oos_net) or float(minimum_oos_net) < 0.0:
            raise ValueError('walk_forward requires a finite preregistered non-negative net-return threshold')
        minimum_oos_net = float(minimum_oos_net)
    if aggregate_oos_net_bps <= minimum_oos_net:
        raise ValueError('walk_forward OOS net return does not exceed its acceptance threshold')
    if registered_plan is not None:
        from analysis.strategy_factory.temporal_validation import walk_forward_schedule_hash
        schedule = registered_plan.get('walk_forward_schedule')
        if not isinstance(schedule, dict):
            raise ValueError('CAPABILITY_REQUIRED: end-to-end replay from registered raw inputs requires an immutable walk_forward_schedule in the registered plan')
        schedule_hash = schedule.get('schedule_sha256')
        if not isinstance(schedule_hash, str) or walk_forward_schedule_hash(schedule) != schedule_hash or evidence.get('fold_schedule_sha256') != schedule_hash:
            raise ValueError('walk_forward evidence does not match the registered fold schedule hash')
        scheduled_folds = schedule['folds']
        if len(scheduled_folds) != len(folds):
            raise ValueError('walk_forward evidence fold count differs from the registered schedule')
        for fold_index, (fold, scheduled) in enumerate(zip(folds, scheduled_folds, strict=True)):
            expected = {'fold_id': scheduled['fold_id'], 'symbol': scheduled['symbol'], 'scheduled_train_start': scheduled['train_start'], 'scheduled_train_end_exclusive': scheduled['train_end_exclusive'], 'test_start': scheduled['test_start'], 'test_end': scheduled['test_end_exclusive']}
            for key, value in expected.items():
                actual = fold.get(key)
                if key in {'scheduled_train_start', 'scheduled_train_end_exclusive', 'test_start', 'test_end'}:
                    actual = gov._evidence_time(actual, f'walk_forward fold[{fold_index}].{key}').isoformat()
                    value = gov._evidence_time(value, f'registered walk_forward fold[{fold_index}].{key}').isoformat()
                if actual != value:
                    raise ValueError(f'walk_forward fold[{fold_index}] {key} differs from the registered schedule')
    if not isinstance(context, dict):
        gov._walk_forward_capability_required('registered selected-trial context is unavailable')
    if isinstance(context.get('v2_selected_context'), dict):
        gov._walk_forward_capability_required('legacy flat-fold evidence is diagnostic only; a newly registered continuous lifecycle is required')
    gov._selected_walk_forward_replay(evidence, root, context, folds)
