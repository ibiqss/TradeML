"""Method-specific evidence validator. Governance remains the admission boundary."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from analysis.strategy_factory import research_governance as gov


def _selected_native_cost_rows(root, plan, selected_context, source_trade_ref, selector):
    """Bind stress inputs to the selected output, not to preregistered data."""
    if not isinstance(selected_context, dict):
        raise ValueError('CAPABILITY_REQUIRED: native cost_stress requires the selected v2 execution result')
    result = selected_context.get('selected_result')
    receipt = selected_context.get('selected_receipt')
    result_ref = selected_context.get('selected_result_ref')
    if not all(isinstance(value, dict) for value in (result, receipt, result_ref)):
        raise ValueError('native cost_stress selected result provenance is malformed')
    if gov._read_verified_json(root, result_ref) != result or result_ref.get('sha256') != selected_context.get('selected_result_sha256'):
        raise ValueError('native cost_stress selected result provenance mismatch')
    gov.validate_registered_trial_result(root, result, receipt, plan)
    if not gov._artifact_ref_equal(root, source_trade_ref, result['execution_artifacts']['ledger']):
        raise ValueError('native cost_stress source is not the selected execution output ledger')
    if selector != {'format': 'registered_native_ledger_v1'}:
        raise ValueError('native cost_stress requires the native output-ledger selector')
    return gov._registered_train_engine_rows(root, result, receipt, plan)


def _validate_cost_stress_artifacts(evidence: dict[str, Any], root: Path, scenarios: dict[str, Any], required: list[str], context: dict[str, Any] | None=None) -> None:
    """Recompute the frozen S1-S4 roster from its persisted scenario ledger."""
    if tuple(required) != gov.COST_STRESS_SCENARIO_ROSTER:
        raise ValueError('cost_stress PASS requires the fixed S1-S4 scenario roster')
    definitions = evidence.get('scenario_definitions')
    if definitions != gov.COST_STRESS_SCENARIO_DEFINITIONS:
        raise ValueError('cost_stress PASS requires the registered S1-S4 scenario definitions')
    source_artifacts = evidence.get('source_artifacts')
    if not isinstance(source_artifacts, dict) or not source_artifacts:
        raise ValueError('cost_stress PASS requires hashed source artifacts')
    scenario_ref = source_artifacts.get('scenario_ledger')
    if not gov._declared_artifact(scenario_ref):
        raise ValueError('cost_stress PASS requires a hashed scenario ledger artifact')
    source_trade_ref = source_artifacts.get('source_trade_artifact')
    selector = evidence.get('source_selector')
    if not gov._declared_artifact(source_trade_ref) or not isinstance(selector, dict):
        raise ValueError('cost_stress PASS requires a registered source-trade selector')
    registered_ledger_ref = context.get('registered_ledger_ref') if isinstance(context, dict) else None
    if not gov._declared_artifact(registered_ledger_ref) or not gov._artifact_ref_equal(root, source_trade_ref, registered_ledger_ref):
        raise ValueError('cost_stress source trades are not the exact registered report ledger')
    candidate_id = evidence.get('candidate_id')
    plan = context.get('plan') if isinstance(context, dict) else None
    native = isinstance(plan, dict) and plan.get('schema_version') == 'research_plan_v2' and (
        gov._is_registered_long_execution_plan(plan) or gov._is_registered_short_execution_plan(plan))
    selected_context = context.get('v2_selected_context') if isinstance(context, dict) else None
    native_rows = None
    if native:
        native_rows = _selected_native_cost_rows(root, plan, selected_context, source_trade_ref, selector)
    expected_selector = gov.COST_STRESS_EXPECTED_SOURCE_SELECTORS.get(candidate_id)
    if not native and expected_selector is not None and selector != expected_selector:
        raise ValueError('cost_stress source selector is not the registered candidate selector')
    for name, artifact in source_artifacts.items():
        if not gov._declared_artifact(artifact):
            raise ValueError(f'cost_stress PASS source artifact is missing: {name}')
        gov.reference(root, artifact)
    _, rows = gov._read_tabular_artifact(root, scenario_ref, 'cost_stress scenario ledger')
    if not rows:
        raise ValueError('cost_stress PASS requires a non-empty scenario ledger')
    expected_keys: set[str] | None = None
    for scenario_id in required:
        scenario_rows = [row for row in rows if isinstance(row, dict) and row.get('candidate_id') == evidence.get('candidate_id') and (row.get('scenario_id') == scenario_id)]
        if not scenario_rows:
            raise ValueError(f'cost_stress PASS scenario ledger is missing {scenario_id}')
        keys: set[str] = set()
        evaluated: list[dict[str, Any]] = []
        for index, row in enumerate(scenario_rows):
            if not isinstance(row.get('status'), str):
                raise ValueError(f'cost_stress {scenario_id} row[{index}] requires a typed status')
            key = gov._scenario_trade_key(row, f'cost_stress {scenario_id} row[{index}]')
            if key in keys:
                raise ValueError(f'cost_stress {scenario_id} contains duplicate source trade identities')
            keys.add(key)
            if row['status'] == 'OK':
                gov._validate_cost_scenario_arithmetic(row, f'cost_stress {scenario_id} row[{index}]', gov.COST_STRESS_SCENARIO_DEFINITIONS[scenario_id])
                evaluated.append(row)
            elif row['status'] not in {'NON_COMPARABLE', 'SKIPPED'}:
                raise ValueError(f'cost_stress {scenario_id} contains an unknown row status')
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise ValueError('cost_stress scenarios do not cover the same source trades')
        result = scenarios[scenario_id]
        net_bps = gov.math.fsum((gov._row_measurement(row, f'cost_stress {scenario_id} evaluated row') for row in evaluated))
        computed = {'total_rows': len(scenario_rows), 'source_trade_count': len(keys), 'evaluated_trade_count': len(evaluated), 'non_comparable_count': len(scenario_rows) - len(evaluated), 'net_bps': net_bps}
        for key in ('total_rows', 'source_trade_count', 'evaluated_trade_count', 'non_comparable_count'):
            if type(result.get(key)) is not int or result[key] != computed[key]:
                raise ValueError(f'cost_stress {scenario_id} {key} disagrees with persisted scenario rows')
        if type(result.get('trade_count')) is not int or result['trade_count'] != computed['evaluated_trade_count']:
            raise ValueError(f'cost_stress {scenario_id} trade count disagrees with persisted scenario rows')
        if 'ledger_trade_count' in result and (type(result['ledger_trade_count']) is not int or result['ledger_trade_count'] != computed['evaluated_trade_count']):
            raise ValueError(f'cost_stress {scenario_id} ledger trade count disagrees with persisted scenario rows')
        if result.get('ledger_reconciled') is not True:
            raise ValueError(f'cost_stress {scenario_id} ledger reconciliation is not proven')
        if result.get('coverage_valid') is not True or computed['non_comparable_count'] != 0:
            raise ValueError(f'cost_stress {scenario_id} persisted scenario coverage is incomplete')
        if result.get('status') != 'PASS' or net_bps <= 0.0:
            raise ValueError(f'cost_stress {scenario_id} PASS requires positive persisted net bps')
        gov._assert_close(result.get('net_bps'), net_bps, f'cost_stress {scenario_id} net bps')
        if 'ledger_net_bps' in result:
            gov._assert_close(result['ledger_net_bps'], net_bps, f'cost_stress {scenario_id} ledger net bps')
    source_path = gov.reference(root, source_trade_ref)
    expected_source_path = gov.COST_STRESS_EXPECTED_SOURCE_PATHS.get(candidate_id)
    if not native and expected_source_path is not None and source_path.relative_to(root.resolve()).as_posix() != expected_source_path:
        raise ValueError('cost_stress source artifact path is not the registered candidate source')
    if not native and isinstance(context, dict):
        plan = context.get('plan')
        registered_refs: list[dict[str, Any]] = []
        if isinstance(plan, dict):
            baseline = plan.get('baseline')
            if gov._declared_artifact(baseline):
                registered_refs.append(baseline)
            inputs = plan.get('inputs')
            if isinstance(inputs, list):
                registered_refs.extend((item for item in inputs if gov._declared_artifact(item)))
        if not registered_refs or not any((gov.reference(root, item) == source_path and item.get('sha256') == source_trade_ref.get('sha256') for item in registered_refs)):
            raise ValueError('cost_stress source artifact is not pinned by the registered plan')
    source_format = selector.get('format')
    if native:
        selected = native_rows
    elif source_format == 'csv':
        source_rows = gov._read_tabular_artifact(root, source_trade_ref, 'cost_stress registered source ledger')[1]
        selected = [row for row in source_rows if row.get('scenario') == selector.get('scenario', 'raw_reference')]
    elif source_format == 'canonical_validation':
        if source_path.suffix.lower() != '.json':
            raise ValueError('cost_stress canonical source selector requires JSON')
        _, source_payload = gov._read_structured_artifact(root, source_trade_ref, 'cost_stress registered source ledger')
        experiment_id = selector.get('experiment_id')
        matches = [item for item in source_payload.get('canonical_validation', []) if isinstance(item, dict) and isinstance(item.get('spec'), dict) and (item['spec'].get('experiment_id') == experiment_id)]
        if len(matches) != 1 or not isinstance(matches[0].get('trades'), list):
            raise ValueError('cost_stress registered source selector is not unique')
        selected = matches[0]['trades']
    else:
        raise ValueError('cost_stress registered source selector has an unsupported format')
    if not selected:
        raise ValueError('cost_stress registered source selector produced no source trades')
    source_keys: set[str] = set()
    source_values: dict[str, float] = {}
    for index, row in enumerate(selected):
        if not isinstance(row, dict):
            raise ValueError('cost_stress registered source ledger contains a malformed trade')
        key = gov._scenario_trade_key(row, f'cost_stress registered source trade[{index}]')
        if key in source_keys:
            raise ValueError('cost_stress registered source ledger contains duplicate trade identities')
        source_keys.add(key)
        if not any((value_key in row for value_key in gov.ROW_VALUE_KEYS)):
            raise ValueError('CAPABILITY_REQUIRED: cost_stress source trade lacks a recomputable net measurement')
        source_values[key] = gov._row_measurement(row, f'cost_stress registered source trade[{index}]')
    if expected_keys != source_keys:
        raise ValueError('cost_stress scenario ledger does not match the registered source ledger')
    for scenario_id in required:
        scenario_rows = [row for row in rows if isinstance(row, dict) and row.get('candidate_id') == evidence.get('candidate_id') and (row.get('scenario_id') == scenario_id) and (row.get('status') == 'OK')]
        for index, row in enumerate(scenario_rows):
            key = gov._scenario_trade_key(row, f'cost_stress {scenario_id} source row[{index}]')
            if key not in source_values or 'source_net_return_bps' not in row:
                raise ValueError(f'cost_stress {scenario_id} row[{index}] is missing source net binding')
            gov._assert_close(row['source_net_return_bps'], source_values[key], f'cost_stress {scenario_id} row[{index}] source net')
    gov._validate_cost_scenario_source_bindings(evidence, root, context, source_artifacts, selected, [row for row in rows if isinstance(row, dict) and row.get('candidate_id') == evidence.get('candidate_id')], required)

def validate_cost_stress_gate(name, evidence, root, context, expected_status):
    scenarios = evidence.get('scenarios')
    required = evidence.get('required_scenarios')
    if not isinstance(scenarios, dict) or not isinstance(required, list) or (not required):
        raise ValueError('cost_stress PASS requires required scenario results')
    if any((scenario not in scenarios for scenario in required)):
        raise ValueError('cost_stress PASS is missing a required scenario')
    for scenario in required:
        result = scenarios[scenario]
        if not isinstance(result, dict) or result.get('status') != 'PASS':
            raise ValueError('cost_stress PASS contains a failed or malformed scenario')
        if type(result.get('trade_count')) is not int or result['trade_count'] < 0:
            raise ValueError('cost_stress PASS requires typed scenario trade counts')
        if type(result.get('net_bps')) not in {int, float} or not gov.math.isfinite(result['net_bps']):
            raise ValueError('cost_stress PASS requires finite scenario returns')
        source_count = result.get('source_trade_count')
        total_count = result.get('total_rows')
        evaluated_count = result.get('evaluated_trade_count')
        non_comparable_count = result.get('non_comparable_count')
        if type(source_count) is not int or source_count <= 0 or type(total_count) is not int or (total_count != source_count) or (type(evaluated_count) is not int) or (evaluated_count != source_count) or (type(non_comparable_count) is not int) or (non_comparable_count != 0) or (result.get('coverage_valid') is not True):
            raise ValueError('cost_stress PASS requires complete source-trade coverage')
    source_artifacts = evidence.get('source_artifacts')
    if not isinstance(source_artifacts, dict) or not source_artifacts:
        raise ValueError('cost_stress PASS requires hashed source artifacts')
    gov._validate_cost_stress_artifacts(evidence, root, scenarios, required, context=context)
