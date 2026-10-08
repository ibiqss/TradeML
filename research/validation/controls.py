"""Method-specific evidence validator. Governance remains the admission boundary."""
from __future__ import annotations
from typing import Any
from analysis.strategy_factory import research_governance as gov


def validate_timing_controls_gate(name, evidence, root, context, expected_status):
    gov._require_evidence_identity(evidence, 'timing_controls PASS')
    scenarios = evidence.get('scenarios')
    required = evidence.get('required_scenarios')
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError('timing_controls PASS requires typed scenario results')
    if not isinstance(required, list) or len(required) < 2 or any((not isinstance(item, str) or not item for item in required)):
        raise ValueError('timing_controls PASS requires a non-empty scenario roster')
    if any((item not in scenarios or not isinstance(scenarios[item], dict) for item in required)):
        raise ValueError('timing_controls PASS contains a missing or malformed scenario')
    if len(set(required)) != len(required):
        raise ValueError('timing_controls PASS requires unique scenario identities')
    comparison_ref = gov._first_artifact(evidence, ('control_comparison_artifact', 'comparison_artifact', 'control_artifact'))
    if comparison_ref is None and gov._declared_artifact(evidence.get('control_comparison')):
        comparison_ref = evidence['control_comparison']
    if comparison_ref is None:
        raise ValueError('timing_controls PASS requires an identity-bound control comparison artifact')
    comparison = gov._identity_artifact(root, comparison_ref, evidence, 'timing_controls control comparison artifact')
    if comparison.get('status') != 'PASS':
        raise ValueError('timing_controls control comparison artifact must report PASS')
    compared = comparison.get('required_scenarios') or comparison.get('scenarios') or comparison.get('scenario_ids')
    if isinstance(compared, dict):
        compared = list(compared)
    if compared is not None and (not isinstance(compared, list) or set(compared) != set(required)):
        raise ValueError('timing_controls control comparison artifact has incomplete scenario coverage')
    masks: set[str] = set()
    roles: dict[str, str] = {}
    scenario_trade_ids: dict[str, list[str]] = {}
    scenario_rows_by_id: dict[str, list[dict[str, Any]]] = {}
    scenario_derivations: dict[str, dict[str, Any]] = {}
    for item in required:
        result = scenarios[item]
        role = result.get('control_kind', result.get('role', result.get('scenario_role')))
        if role not in gov.TIMING_SCENARIO_ROLES or role in roles:
            raise ValueError('timing_controls PASS requires one uniquely typed base, shifted, and random scenario')
        roles[role] = item
        if type(result.get('latency_bars')) is not int or result['latency_bars'] < 0:
            raise ValueError('timing_controls PASS requires typed latency bars')
        if type(result.get('non_comparable_count', 0)) is not int or result.get('non_comparable_count', 0) != 0:
            raise ValueError('timing_controls PASS requires complete comparable scenarios')
        scenario_ref = gov._first_artifact(result, ('artifact', 'scenario_artifact', 'rows_artifact', 'result_artifact'))
        if scenario_ref is None:
            scenario_artifacts = evidence.get('scenario_artifacts')
            if isinstance(scenario_artifacts, dict):
                scenario_ref = scenario_artifacts.get(item)
        if not gov._declared_artifact(scenario_ref):
            raise ValueError('timing_controls PASS requires identity-bound scenario artifacts')
        scenario = gov._identity_artifact(root, scenario_ref, evidence, f'timing_controls {item} scenario artifact')
        if scenario.get('status') not in (None, 'PASS'):
            raise ValueError(f'timing_controls {item} scenario artifact must report PASS')
        if scenario.get('scenario_id') != item:
            raise ValueError(f'timing_controls {item} scenario artifact identity mismatch: scenario_id')
        if type(scenario.get('latency_bars')) is not int or scenario['latency_bars'] != result['latency_bars']:
            raise ValueError(f'timing_controls {item} scenario artifact disagrees with latency')
        rows = gov._persisted_rows(scenario, f'timing_controls {item} scenario artifact', ('rows', 'trades', 'trade_rows', 'closed_trades', 'events'))
        row_ids = [gov._row_trade_id(row, f'timing_controls {item} row[{index}]') for index, row in enumerate(rows)]
        if len(set(row_ids)) != len(row_ids):
            raise ValueError(f'timing_controls {item} scenario rows contain duplicate trade identities')
        for index, row in enumerate(rows):
            gov._row_time(row, f'timing_controls {item} row[{index}]')
        trade_ids_sha256 = gov.hashlib.sha256('\n'.join(row_ids).encode()).hexdigest()
        if result.get('trade_ids_sha256') != trade_ids_sha256 or scenario.get('trade_ids_sha256') != trade_ids_sha256:
            raise ValueError(f'timing_controls {item} scenario trade identity hash disagrees with rows')
        derivation_ref = gov._first_artifact(scenario, ('derivation_artifact', 'transformation_artifact'))
        if not gov._declared_artifact(derivation_ref):
            raise ValueError(f'timing_controls {item} requires a persisted timing derivation artifact')
        derivation = gov._identity_artifact(root, derivation_ref, evidence, f'timing_controls {item} derivation artifact')
        if derivation.get('status') != 'PASS' or derivation.get('scenario_id') != item or derivation.get('control_kind') != role:
            raise ValueError(f'timing_controls {item} derivation artifact is not identity-bound')
        source_ids = derivation.get('source_trade_ids')
        target_ids = derivation.get('target_trade_ids')
        if not isinstance(source_ids, list) or not source_ids or any((not isinstance(value, str) or not value for value in source_ids)) or (len(set(source_ids)) != len(source_ids)) or (not isinstance(target_ids, list)) or (target_ids != row_ids):
            raise ValueError(f'timing_controls {item} derivation artifact has incomplete trade identity coverage')
        if derivation.get('target_trade_ids_sha256') != trade_ids_sha256:
            raise ValueError(f'timing_controls {item} derivation artifact target identity hash disagrees')
        scenario_trade_ids[item] = row_ids
        scenario_rows_by_id[item] = rows
        scenario_derivations[item] = derivation
        for row_index, row in enumerate(rows):
            execution_time = gov._row_time_from_keys(row, ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls {item} row[{row_index}] execution')
            outcome_time = gov._row_time_from_keys(row, ('actual_exit_time', 'exit_time', 'outcome_time'), f'timing_controls {item} row[{row_index}] outcome')
            if outcome_time < execution_time:
                raise ValueError(f'timing_controls {item} trade closes before entry')
        trade_count, net_bps = gov._rows_summary(rows, f'timing_controls {item} scenario rows')
        if type(result.get('trade_count')) is not int or result['trade_count'] != trade_count:
            raise ValueError(f'timing_controls {item} scenario summary disagrees with persisted rows')
        if not gov._finite_number(result.get('net_bps')):
            raise ValueError('timing_controls PASS requires finite scenario returns')
        gov._assert_close(result['net_bps'], net_bps, f'timing_controls {item} scenario net bps')
        for key in ('trade_count', 'net_bps', 'net_return_bps', 'pnl_bps'):
            if key in scenario:
                if key == 'trade_count':
                    if type(scenario[key]) is not int or scenario[key] != trade_count:
                        raise ValueError(f'timing_controls {item} persisted trade count disagrees with rows')
                else:
                    gov._assert_close(scenario[key], net_bps, f'timing_controls {item} persisted {key}')
        if type(scenario.get('non_comparable_count', 0)) is not int or scenario.get('non_comparable_count', 0) != result.get('non_comparable_count', 0):
            raise ValueError(f'timing_controls {item} persisted comparable count disagrees with evidence')
        if scenario.get('non_comparable_count', 0) != 0:
            raise ValueError(f'timing_controls {item} persisted scenario is not fully comparable')
        mask_hash = scenario.get('signal_mask_sha256')
        if not isinstance(mask_hash, str) or not gov.re.fullmatch('[0-9a-f]{64}', mask_hash):
            raise ValueError('timing_controls PASS requires a persisted signal-mask identity')
        if result.get('signal_mask_sha256') != mask_hash:
            raise ValueError('timing_controls scenario summary disagrees with persisted signal-mask identity')
        masks.add(mask_hash)
    if set(roles) != gov.TIMING_SCENARIO_ROLES:
        raise ValueError('timing_controls PASS requires base, shifted, and random scenarios')
    comparisons = comparison.get('comparisons')
    if isinstance(comparisons, dict):
        comparisons = [dict(value, scenario_id=key) if isinstance(value, dict) else value for key, value in comparisons.items()]
    if not isinstance(comparisons, list) or len(comparisons) != len(required) or any((not isinstance(item, dict) for item in comparisons)):
        raise ValueError('timing_controls PASS requires persisted per-scenario comparisons')
    by_scenario = {item.get('scenario_id'): item for item in comparisons}
    if set(by_scenario) != set(required):
        raise ValueError('timing_controls control comparisons have incomplete scenario coverage')
    base_id = roles['base']
    if comparison.get('base_scenario_id') != base_id:
        raise ValueError('timing_controls control comparison has no persisted base scenario identity')
    if comparison.get('comparison_basis') != 'persisted_scenario_rows':
        raise ValueError('timing_controls control comparison is not based on persisted scenario rows')
    base_net_bps = scenarios[base_id]['net_bps']
    for scenario_id, item in by_scenario.items():
        if type(item.get('trade_count')) is not int or item['trade_count'] != scenarios[scenario_id]['trade_count']:
            raise ValueError('timing_controls control comparison disagrees with persisted trade counts')
        gov._assert_close(item.get('net_bps'), scenarios[scenario_id]['net_bps'], 'timing_controls comparison net bps')
        gov._assert_close(item.get('base_net_bps'), base_net_bps, 'timing_controls comparison base net bps')
        if item.get('trade_ids_sha256') != gov.hashlib.sha256('\n'.join(scenario_trade_ids[scenario_id]).encode()).hexdigest():
            raise ValueError('timing_controls comparison trade identity hash disagrees')
        if 'delta_vs_base_bps' not in item:
            raise ValueError('timing_controls control comparison requires delta versus base')
        gov._assert_close(item['delta_vs_base_bps'], scenarios[scenario_id]['net_bps'] - base_net_bps, 'timing_controls comparison delta')
        if scenario_id != base_id and scenarios[scenario_id]['net_bps'] > base_net_bps + 1e-06:
            raise ValueError('timing_controls PASS is contradicted by a better shifted/random scenario')
    base_ids = scenario_trade_ids[base_id]
    bar_seconds = evidence.get('bar_seconds')
    if type(bar_seconds) is not int or bar_seconds <= 0:
        raise ValueError('timing_controls PASS requires a positive bar_seconds contract')
    timing_seed = evidence.get('random_seed', evidence.get('seed'))
    if type(timing_seed) is not int:
        raise ValueError('timing_controls PASS requires a typed randomization seed contract')
    base_rows_by_id = {gov._row_trade_id(row, f'timing_controls {base_id} base row'): row for row in scenario_rows_by_id[base_id]}
    base_execution_times = {trade_id: gov._row_time_from_keys(row, ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls {base_id} {trade_id} execution') for trade_id, row in base_rows_by_id.items()}
    if isinstance(context, dict):
        plan = context.get('plan')
        registered_ledger_ref = context.get('registered_ledger_ref')
        if not isinstance(plan, dict):
            raise ValueError('timing_controls PASS requires the registered plan')
        if not gov._declared_artifact(registered_ledger_ref):
            raise ValueError('timing_controls PASS requires the registered report ledger')
        plan_seed = plan.get('seed')
        if type(plan_seed) is not int or timing_seed != plan_seed:
            raise ValueError('timing_controls randomization seed is not the registered plan seed')
        plan_bar_seconds = gov._plan_bar_seconds(plan, 'timing_controls')
        if bar_seconds != plan_bar_seconds:
            raise ValueError('timing_controls bar cadence disagrees with the registered plan')
        execution = plan.get('execution')
        if not isinstance(execution, dict) or type(execution.get('entry_latency_bars')) is not int or execution['entry_latency_bars'] < 0:
            raise ValueError('registered plan is missing entry_latency_bars for timing controls')
        if scenarios[base_id]['latency_bars'] != execution['entry_latency_bars']:
            raise ValueError('timing_controls base latency disagrees with the registered execution profile')
        planned_window_id = execution.get('timing_source_window_id', 'full_scope')
        expected_start, expected_end, _ = gov._registered_named_window(context, 'timing_controls', planned_window_id)
        for scenario_id, scenario_rows in scenario_rows_by_id.items():
            for row_index, row in enumerate(scenario_rows):
                exit_time = gov._row_time_from_keys(row, ('actual_exit_time', 'exit_time', 'outcome_time'), f'timing_controls {scenario_id} row[{row_index}] actual exit')
                available_at = gov._row_time_from_keys(row, ('outcome_available_at',), f'timing_controls {scenario_id} row[{row_index}] outcome availability')
                if available_at < exit_time:
                    raise ValueError('timing_controls outcome availability precedes actual exit')
                if not expected_start <= available_at <= expected_end:
                    raise ValueError('timing_controls scenario outcome availability is outside the registered scope')
        timing_scope = evidence.get('timing_scope')
        if not isinstance(timing_scope, dict):
            raise ValueError('timing_controls PASS requires the registered timing scope')
        if timing_scope.get('window_id', timing_scope.get('id')) != planned_window_id:
            raise ValueError('timing_controls scope is not the registered plan window')
        declared_start = gov._evidence_time(timing_scope.get('start'), 'timing_controls scope.start')
        declared_end = gov._evidence_time(timing_scope.get('end'), 'timing_controls scope.end')
        if declared_start != expected_start or declared_end != expected_end:
            raise ValueError('timing_controls scope is outside the registered plan window')
        registered_rows = gov._ledger_rows(root, registered_ledger_ref, 'timing_controls registered ledger')
        registered_by_id: dict[str, dict[str, Any]] = {}
        for index, row in enumerate(registered_rows):
            if not isinstance(row, dict):
                raise ValueError('timing_controls registered ledger contains a malformed row')
            trade_id = gov._row_trade_id(row, f'timing_controls registered ledger[{index}]')
            if trade_id in registered_by_id:
                raise ValueError('timing_controls registered ledger contains duplicate trade identities')
            signal_time = gov._row_time(row, f'timing_controls registered ledger[{index}]')
            execution_time = gov._row_time_from_keys(row, ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls registered {trade_id} execution')
            exit_time = gov._row_time_from_keys(row, ('actual_exit_time', 'exit_time', 'outcome_time'), f'timing_controls registered {trade_id} actual exit')
            outcome_time = gov._row_time_from_keys(row, ('outcome_available_at',), f'timing_controls registered {trade_id} outcome availability')
            if signal_time > execution_time:
                raise ValueError('timing_controls registered execution precedes signal availability')
            if exit_time < execution_time:
                raise ValueError('timing_controls registered trade closes before entry')
            if outcome_time < exit_time:
                raise ValueError('timing_controls registered outcome availability precedes actual exit')
            if expected_start <= signal_time < expected_end:
                if not expected_start <= execution_time < expected_end or not expected_start <= outcome_time <= expected_end:
                    raise ValueError('timing_controls registered execution/outcome is outside the registered scope')
                registered_by_id[trade_id] = row
        if set(base_rows_by_id) != set(registered_by_id):
            raise ValueError('timing_controls base scenario does not cover the registered execution ledger exactly')
        for trade_id, base_row in base_rows_by_id.items():
            registered_row = registered_by_id[trade_id]
            if gov._row_time(base_row, f'timing_controls base {trade_id} signal') != gov._row_time(registered_row, f'timing_controls registered {trade_id} signal'):
                raise ValueError('timing_controls base signal time disagrees with the registered ledger')
            registered_time = gov._row_time_from_keys(registered_row, ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls registered {trade_id} execution')
            if base_execution_times[trade_id] != registered_time:
                raise ValueError('timing_controls base execution time disagrees with the registered ledger')
            if not gov.math.isclose(gov._row_measurement(base_row, f'timing_controls base {trade_id}'), gov._row_measurement(registered_row, f'timing_controls registered {trade_id}'), rel_tol=1e-09, abs_tol=1e-06):
                raise ValueError('timing_controls base return disagrees with the registered ledger')
        for scenario_id, scenario_rows in scenario_rows_by_id.items():
            for row_index, row in enumerate(scenario_rows):
                execution_time = gov._row_time_from_keys(row, ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls {scenario_id} row[{row_index}] execution')
                outcome_time = gov._row_time_from_keys(row, ('actual_exit_time', 'outcome_available_at', 'exit_time', 'outcome_time'), f'timing_controls {scenario_id} row[{row_index}] outcome')
                if not expected_start <= execution_time < expected_end or not expected_start <= outcome_time <= expected_end:
                    raise ValueError(f'timing_controls {scenario_id} execution/outcome is outside the registered scope')
    for role, scenario_id in roles.items():
        derivation = scenario_derivations[scenario_id]
        if scenario_trade_ids[scenario_id] != base_ids:
            raise ValueError(f'timing_controls {role} scenario does not preserve base trade identities')
        if role == 'base':
            if derivation.get('source_scenario_id') != base_id or derivation.get('source_trade_ids') != base_ids:
                raise ValueError('timing_controls base derivation is not an identity transform')
            if derivation.get('transform_kind') != 'identity':
                raise ValueError('timing_controls base derivation lacks an explicit identity transform')
            if derivation.get('source_execution_times') != derivation.get('target_execution_times'):
                raise ValueError('timing_controls base derivation changes execution timestamps')
        else:
            if derivation.get('source_scenario_id') != base_id or derivation.get('source_trade_ids') != base_ids:
                raise ValueError(f'timing_controls {role} derivation is not bound to the base scenario')
            if role == 'shifted':
                if scenarios[scenario_id]['latency_bars'] <= 0 or derivation.get('latency_bars') != scenarios[scenario_id]['latency_bars']:
                    raise ValueError('timing_controls shifted derivation lacks the declared latency transform')
                if derivation.get('transform_kind') != 'exact_entry_time_shift' or derivation.get('bar_seconds') != bar_seconds:
                    raise ValueError('timing_controls shifted derivation lacks an explicit time transformation')
                source_times = derivation.get('source_execution_times')
                target_times = derivation.get('target_execution_times')
                if not isinstance(source_times, list) or not isinstance(target_times, list) or len(source_times) != len(base_ids) or (len(target_times) != len(base_ids)):
                    raise ValueError('timing_controls shifted derivation lacks complete execution timestamps')
                shifted_rows = scenario_rows_by_id[scenario_id]
                for index, trade_id in enumerate(base_ids):
                    source_time = gov._row_time_from_keys(base_rows_by_id[trade_id], ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls base {trade_id} execution')
                    target_time = gov._row_time_from_keys(shifted_rows[index], ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls shifted {trade_id} execution')
                    expected_time = source_time + gov.timedelta(seconds=scenarios[scenario_id]['latency_bars'] * bar_seconds)
                    if target_time != expected_time or source_times[index] != source_time.isoformat() or target_times[index] != target_time.isoformat():
                        raise ValueError('timing_controls shifted scenario is not the declared entry-time transformation')
            if role == 'random':
                if type(derivation.get('random_seed')) is not int or derivation.get('random_seed') != timing_seed or (not isinstance(derivation.get('randomization_method'), str)) or (not derivation['randomization_method'].strip()):
                    raise ValueError('timing_controls random derivation lacks a typed seeded randomization receipt')
                if derivation.get('randomization_method') != 'python_random_permutation_v1':
                    raise ValueError('timing_controls random derivation uses an unregistered randomization algorithm')
                permutation = derivation.get('random_permutation')
                randomized_ids = derivation.get('randomized_source_trade_ids')
                if not isinstance(permutation, list) or len(permutation) != len(base_ids) or any((type(value) is not int for value in permutation)) or (sorted(permutation) != list(range(len(base_ids)))):
                    raise ValueError('timing_controls random derivation requires a complete source permutation')
                expected_permutation = list(range(len(base_ids)))
                gov.random.Random(derivation['random_seed']).shuffle(expected_permutation)
                if permutation != expected_permutation:
                    raise ValueError('timing_controls random permutation cannot be reproduced from its seed')
                if len(base_ids) > 1 and permutation == list(range(len(base_ids))):
                    raise ValueError('timing_controls random scenario is an identity/no-op permutation')
                if not isinstance(randomized_ids, list) or randomized_ids != [base_ids[index] for index in permutation]:
                    raise ValueError('timing_controls random derivation source identities disagree with its permutation')
                randomized_times = derivation.get('randomized_source_execution_times')
                if not isinstance(randomized_times, list) or len(randomized_times) != len(base_ids):
                    raise ValueError('timing_controls random derivation lacks execution-time mapping')
                random_rows = scenario_rows_by_id[scenario_id]
                if [row.get('randomized_source_trade_id') for row in random_rows] != randomized_ids:
                    raise ValueError('timing_controls random scenario rows lack the persisted randomization mapping')
                for index, source_trade_id in enumerate(randomized_ids):
                    source_time = base_execution_times[source_trade_id]
                    target_time = gov._row_time_from_keys(random_rows[index], ('actual_entry_time', 'entry_time', 'execution_time'), f'timing_controls random {base_ids[index]} execution')
                    if target_time != source_time or randomized_times[index] != source_time.isoformat():
                        raise ValueError('timing_controls random scenario execution times disagree with its permutation')
    if len(masks) != 1:
        raise ValueError('timing_controls PASS scenarios do not share one signal-mask identity')
    latencies = [scenarios[item]['latency_bars'] for item in required]
    if 0 not in latencies or not any((value > 0 for value in latencies)):
        raise ValueError('timing_controls PASS requires base and non-zero latency scenarios')
    raise ValueError('timing_controls PASS requires an end-to-end raw-price replay for each transformed scenario')

def validate_random_p90_beaten_gate(name, evidence, root, context, expected_status):
    gov._require_evidence_identity(evidence, 'random_p90_beaten PASS')
    if not all((gov._finite_number(evidence.get(key)) for key in ('actual_net_bps', 'p90_net_bps'))):
        raise ValueError('random_p90_beaten PASS requires finite actual and p90 returns')
    if evidence['actual_net_bps'] <= evidence['p90_net_bps']:
        raise ValueError('random_p90_beaten PASS does not beat the p90 null')
    if type(evidence.get('runs')) is not int or evidence['runs'] <= 0 or type(evidence.get('seed')) is not int:
        raise ValueError('random_p90_beaten PASS requires typed runs and seed')
    if evidence.get('lifecycle') != 'first_signal_wins_non_overlapping':
        raise ValueError('random_p90_beaten PASS requires the production lifecycle')
    for key in ('real_event_count', 'random_event_count'):
        if type(evidence.get(key)) is not int or evidence[key] <= 0:
            raise ValueError('random_p90_beaten PASS requires typed event counts')
    if evidence['random_event_count'] != evidence['real_event_count']:
        raise ValueError('random_p90_beaten PASS requires equal real/random event counts')
    gov._validate_random_artifact(evidence, root, evidence['runs'], evidence['seed'], context=context)
