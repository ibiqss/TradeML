"""Method-specific evidence validator. Governance remains the admission boundary."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from typing import Any
from analysis.strategy_factory import research_governance as gov


def _validate_monte_carlo_derivation(evidence: dict[str, Any], root: Path, path_points: list[list[dict[str, Any]]], path_payloads: list[dict[str, Any]], runs: int, context: dict[str, Any] | None=None) -> None:
    """Verify each simulated path is derived from persisted source returns."""
    if not isinstance(context, dict):
        raise ValueError('monte_carlo PASS requires registered plan and ledger context')
    derivation: Any = evidence.get('derivation')
    if derivation is None and len(path_payloads) == 1:
        derivation = path_payloads[0].get('derivation')
    if not isinstance(derivation, dict):
        raise ValueError('monte_carlo PASS requires a persisted path derivation receipt')
    if derivation.get('sampling_algorithm') != 'python_random_calendar_block_v1':
        raise ValueError('monte_carlo derivation requires the registered seeded sampling algorithm')
    derivation_seed = derivation.get('seed', derivation.get('random_seed'))
    if type(derivation_seed) is not int or derivation_seed != evidence.get('seed'):
        raise ValueError('monte_carlo derivation seed disagrees with the evidence seed')
    if derivation.get('block_length_bars') != evidence.get('block_length_bars'):
        raise ValueError('monte_carlo derivation block length disagrees with the evidence')
    planned_window_id: str | None = None
    planned_path_length: int | None = None
    if isinstance(context, dict):
        plan = context.get('plan')
        if not isinstance(plan, dict):
            raise ValueError('monte_carlo PASS requires the registered plan')
        plan_seed = plan.get('seed')
        if type(plan_seed) is not int or evidence.get('seed') != plan_seed:
            raise ValueError('monte_carlo seed is not the registered plan seed')
        execution = plan.get('execution')
        if not isinstance(execution, dict):
            raise ValueError('monte_carlo PASS requires registered execution parameters')
        plan_runs = execution.get('monte_carlo_runs')
        plan_block_length = execution.get('monte_carlo_block_length_bars')
        planned_path_length = execution.get('monte_carlo_path_length_bars')
        if type(plan_runs) is not int or plan_runs <= 0:
            raise ValueError('registered plan is missing monte_carlo_runs')
        if type(plan_block_length) is not int or plan_block_length < 1:
            raise ValueError('registered plan is missing monte_carlo_block_length_bars')
        if type(planned_path_length) is not int or planned_path_length < 1:
            raise ValueError('registered plan is missing monte_carlo_path_length_bars')
        if runs != plan_runs:
            raise ValueError('monte_carlo runs disagree with the registered plan')
        if evidence.get('block_length_bars') != plan_block_length:
            raise ValueError('monte_carlo block length disagrees with the registered plan')
        source_bar_seconds = gov._plan_bar_seconds(plan, 'monte_carlo')
        planned_window_id = execution.get('monte_carlo_source_window_id', 'full_scope')
        if not isinstance(planned_window_id, str):
            raise ValueError('registered plan has an invalid monte_carlo source window')
        expected_start, expected_end, _ = gov._registered_named_window(context, 'monte_carlo', planned_window_id)
        source_scope = derivation.get('source_scope')
        if not isinstance(source_scope, dict):
            raise ValueError('monte_carlo derivation requires the registered source scope')
        declared_window_id = source_scope.get('window_id', source_scope.get('id'))
        if declared_window_id != planned_window_id:
            raise ValueError('monte_carlo source window is not the registered plan window')
        declared_start = gov._evidence_time(source_scope.get('start'), 'monte_carlo source scope.start')
        declared_end = gov._evidence_time(source_scope.get('end'), 'monte_carlo source scope.end')
        if declared_start != expected_start or declared_end != expected_end:
            raise ValueError('monte_carlo source scope is outside the registered plan window')
    else:
        source_bar_seconds = None
    source_ref = gov._first_artifact(derivation, ('source_returns_artifact', 'source_artifact', 'input_artifact'))
    if not gov._declared_artifact(source_ref):
        raise ValueError('monte_carlo derivation requires a hashed source returns artifact')
    source_ledger_ref = gov._first_artifact(derivation, ('source_ledger_artifact', 'registered_source_artifact', 'ledger_artifact'))
    if not gov._declared_artifact(source_ledger_ref):
        raise ValueError('monte_carlo derivation requires a registered source-ledger artifact')
    source_mtm_ref = gov._first_artifact(derivation, ('source_mtm_artifact', 'mark_to_market_source_artifact', 'mtm_artifact'))
    if not gov._declared_artifact(source_mtm_ref):
        raise ValueError('monte_carlo derivation requires an identity-bound MTM source artifact')
    registered_ledger_ref = context.get('registered_ledger_ref') if isinstance(context, dict) else None
    if isinstance(context, dict) and (not gov._declared_artifact(registered_ledger_ref)):
        raise ValueError('monte_carlo PASS requires the registered report ledger')
    if gov._declared_artifact(registered_ledger_ref):
        if gov.reference(root, source_ledger_ref) != gov.reference(root, registered_ledger_ref):
            raise ValueError('monte_carlo source-ledger artifact is not the registered report ledger')
    source_path, source_payload, source_rows = gov._artifact_rows(root, source_ref, 'monte_carlo source returns')
    if not isinstance(source_payload, dict) or source_payload.get('artifact_kind') != 'mark_to_market_returns':
        raise ValueError('monte_carlo source returns must be an explicit mark_to_market_returns artifact')
    source_payload_mtm_ref = gov._first_artifact(source_payload, ('source_mtm_artifact', 'mark_to_market_source_artifact', 'mtm_artifact'))
    if not gov._declared_artifact(source_payload_mtm_ref) or not gov._artifact_ref_equal(root, source_payload_mtm_ref, source_mtm_ref):
        raise ValueError('monte_carlo source returns are not bound to their MTM source artifact')
    ledger_path, ledger_rows = gov._read_tabular_artifact(root, source_ledger_ref, 'monte_carlo source ledger')
    if source_path == ledger_path:
        raise ValueError('monte_carlo source returns must be a derived artifact distinct from the source ledger')
    mtm_path, mtm_payload = gov._read_structured_artifact(root, source_mtm_ref, 'monte_carlo MTM source')
    if mtm_path in {source_path, ledger_path}:
        raise ValueError('monte_carlo MTM source must be distinct from the source returns and ledger')
    if mtm_payload.get('artifact_kind') != 'mark_to_market_timeline':
        raise ValueError('monte_carlo MTM source must be a mark_to_market_timeline artifact')
    mtm_ledger_ref = gov._first_artifact(mtm_payload, ('source_ledger_artifact', 'registered_ledger_artifact', 'ledger_artifact'))
    if not gov._declared_artifact(mtm_ledger_ref) or not gov._artifact_ref_equal(root, mtm_ledger_ref, source_ledger_ref):
        raise ValueError('monte_carlo MTM source is not bound to the source ledger')
    mtm_points = gov._timeline_from_value(mtm_payload, 'monte_carlo MTM source timeline')
    if isinstance(context, dict):
        if mtm_payload.get('valuation_basis') != 'bar_level_mark_to_market':
            raise ValueError('monte_carlo MTM source requires bar-level mark-to-market valuation')
        gov._validate_mark_to_market_binding(mtm_payload, root, context, mtm_points)
        portfolio = mtm_payload.get('portfolio')
        if not isinstance(portfolio, dict):
            raise ValueError('monte_carlo PASS requires a reconciled sized-portfolio valuation')
        gov._validate_portfolio_binding(mtm_payload, root, context, mtm_points, portfolio)
    path_ref = gov._first_artifact(evidence, ('paths_artifact', 'path_results_artifact', 'simulation_artifact', 'results_artifact'))
    if path_ref is not None and gov.reference(root, path_ref) == source_path:
        raise ValueError('monte_carlo source returns must be distinct from path results')
    if not source_rows:
        raise ValueError('monte_carlo derivation requires non-empty source returns')
    declared_source_bar_seconds = derivation.get('source_bar_seconds')
    if type(declared_source_bar_seconds) is not int or declared_source_bar_seconds <= 0:
        raise ValueError('monte_carlo derivation requires a positive source bar cadence')
    if source_bar_seconds is not None and declared_source_bar_seconds != source_bar_seconds:
        raise ValueError('monte_carlo source cadence disagrees with the registered plan')
    source_bar_seconds = declared_source_bar_seconds
    if any((any((key in row for key in gov.EVENT_ID_KEYS)) for row in source_rows)):
        raise ValueError('monte_carlo source returns cannot be closed-trade rows')
    if len(mtm_points) != len(source_rows) + 1:
        raise ValueError('monte_carlo full-scope MTM timeline must contain one point per return plus its origin')
    mtm_times = [gov.instant(point.get('time', point.get('timestamp'))) for point in mtm_points]
    mtm_deltas = [float(mtm_points[index].get('equity', mtm_points[index].get('equity_bps'))) - float(mtm_points[index - 1].get('equity', mtm_points[index - 1].get('equity_bps'))) for index in range(1, len(mtm_points))]
    if any(((current - previous).total_seconds() != source_bar_seconds for previous, current in zip(mtm_times, mtm_times[1:]))):
        raise ValueError('monte_carlo MTM source does not have the registered bar cadence')
    source_initial_equity = float(mtm_points[0].get('equity', mtm_points[0].get('equity_bps')))
    portfolio = mtm_payload.get('portfolio')
    portfolio_initial_equity = portfolio.get('initial_equity') if isinstance(portfolio, dict) else None
    if not gov._finite_number(portfolio_initial_equity) or float(portfolio_initial_equity) <= 0.0 or (not gov.math.isclose(source_initial_equity, float(portfolio_initial_equity), rel_tol=1e-09, abs_tol=1e-06)):
        raise ValueError('monte_carlo MTM origin is not the reconciled portfolio equity')
    if derivation.get('source_return_unit') != 'initial_equity_bps':
        raise ValueError('monte_carlo source returns must use initial-equity basis points')
    if not gov._finite_number(derivation.get('source_initial_equity')) or not gov.math.isclose(float(derivation['source_initial_equity']), float(portfolio_initial_equity), rel_tol=1e-09, abs_tol=1e-06):
        raise ValueError('monte_carlo derivation initial equity disagrees with the registered portfolio')
    if planned_path_length is not None:
        if any((len(points) - 1 != planned_path_length for points in path_points)):
            raise ValueError('monte_carlo path horizon disagrees with the registered plan')
        if source_bar_seconds is None:
            raise ValueError('monte_carlo registered cadence is unavailable')
        grid_times = [gov.instant(point.get('time', point.get('timestamp'))) for point in path_points[0]]
        if len(grid_times) != planned_path_length + 1 or any(((current - previous).total_seconds() != source_bar_seconds for previous, current in zip(grid_times, grid_times[1:]))):
            raise ValueError('monte_carlo path horizon does not match the registered bar cadence')
    full_source_values: list[float] = []
    full_source_times: list[datetime] = []
    previous_time: datetime | None = None
    for index, row in enumerate(source_rows):
        current = gov._row_time(row, f'monte_carlo source returns[{index}]')
        if previous_time is not None and current <= previous_time:
            raise ValueError('monte_carlo source return timestamps must be strictly increasing')
        if current != mtm_times[index]:
            raise ValueError('monte_carlo source return timestamp disagrees with the MTM source timeline')
        value = gov._mtm_return_measurement(row, f'monte_carlo source returns[{index}]')
        expected_value = mtm_deltas[index] / float(portfolio_initial_equity) * 10000.0
        if not gov.math.isclose(value, expected_value, rel_tol=1e-09, abs_tol=1e-06):
            raise ValueError('monte_carlo source return disagrees with the MTM source timeline')
        full_source_values.append(value)
        full_source_times.append(current)
        previous_time = current
    if isinstance(context, dict):
        source_scope = derivation.get('source_scope')
        if not isinstance(source_scope, dict):
            raise ValueError('monte_carlo derivation requires the registered source scope')
        source_window_start = gov._evidence_time(source_scope.get('start'), 'monte_carlo source scope.start')
        source_window_end = gov._evidence_time(source_scope.get('end'), 'monte_carlo source scope.end')
        plan_scope = context['plan'].get('scope')
        if not isinstance(plan_scope, dict):
            raise ValueError('monte_carlo requires the registered full portfolio scope')
        full_scope_start = gov._evidence_time(plan_scope.get('start'), 'monte_carlo registered scope.start')
        full_scope_end = gov._evidence_time(plan_scope.get('end'), 'monte_carlo registered scope.end')
        mtm_declared_scope = mtm_payload.get('scope')
        if not isinstance(mtm_declared_scope, dict) or gov._evidence_time(mtm_declared_scope.get('start'), 'monte_carlo MTM scope.start') != full_scope_start or gov._evidence_time(mtm_declared_scope.get('end'), 'monte_carlo MTM scope.end') != full_scope_end:
            raise ValueError('monte_carlo MTM source must cover the full registered portfolio scope')
        if mtm_times[0] != full_scope_start or mtm_times[-1] != full_scope_end:
            raise ValueError('monte_carlo MTM source does not cover the full registered portfolio scope')
        if source_window_start != expected_start or source_window_end != expected_end:
            raise ValueError('monte_carlo source returns do not declare the registered sampling window')
        if expected_start not in mtm_times or expected_end not in mtm_times:
            raise ValueError('monte_carlo registered source window is not aligned to the full MTM bar grid')
    else:
        raise ValueError('monte_carlo PASS requires registered full-scope context')
    start_index = mtm_times.index(expected_start)
    end_index = mtm_times.index(expected_end)
    source_times = full_source_times[start_index:end_index]
    source_values = full_source_values[start_index:end_index]
    if not source_times or source_times[0] != expected_start or source_times[-1] != expected_end - gov.timedelta(seconds=source_bar_seconds):
        raise ValueError('monte_carlo selected window lacks a complete source-return bar grid')
    if type(derivation.get('source_row_count')) is not int or derivation['source_row_count'] != len(source_values):
        raise ValueError('monte_carlo derivation source row count disagrees with the registered source window')
    if len(source_times) > 1 and any(((current - previous).total_seconds() != source_bar_seconds for previous, current in zip(source_times, source_times[1:]))):
        raise ValueError('monte_carlo source returns do not have the registered bar cadence')
    sampled = derivation.get('sampled_source_indices')
    if not isinstance(sampled, list) or len(sampled) != runs:
        raise ValueError('monte_carlo derivation requires one sampled index list per path')
    rng = gov.random.Random(evidence['seed'])
    expected_sampled: list[list[int]] = []
    for points in path_points:
        sample_length = len(points) - 1
        if sample_length < 1:
            raise ValueError('monte_carlo paths must contain at least one sampled return')
        indices: list[int] = []
        remaining = sample_length
        while remaining:
            width = min(int(evidence['block_length_bars']), remaining)
            max_start = len(source_values) - width
            if max_start < 0:
                raise ValueError('monte_carlo source returns are shorter than a sampled block')
            start = rng.randrange(max_start + 1)
            indices.extend(range(start, start + width))
            remaining -= width
        expected_sampled.append(indices)
    if sampled != expected_sampled:
        raise ValueError('monte_carlo sampled indices cannot be reproduced from the registered seed')
    for path_index, indices in enumerate(sampled):
        if not isinstance(indices, list) or not indices or any((type(item) is not int for item in indices)):
            raise ValueError('monte_carlo derivation contains malformed sampled source indices')
        if any((item < 0 or item >= len(source_values) for item in indices)):
            raise ValueError('monte_carlo derivation references an outside source return')
        for offset in range(len(indices)):
            if offset and offset % evidence['block_length_bars'] != 0 and (indices[offset] != indices[offset - 1] + 1):
                raise ValueError('monte_carlo derivation breaks a calendar block')
        points = path_points[path_index]
        path_initial_equity = float(points[0].get('equity', points[0].get('equity_bps')))
        if not gov.math.isclose(path_initial_equity, 0.0, rel_tol=1e-09, abs_tol=1e-06):
            raise ValueError('monte_carlo path origin must be zero cumulative basis points')
        deltas = [float(points[offset].get('equity', points[offset].get('equity_bps'))) - float(points[offset - 1].get('equity', points[offset - 1].get('equity_bps'))) for offset in range(1, len(points))]
        if len(deltas) != len(indices) or any((not gov.math.isclose(left, right, rel_tol=1e-09, abs_tol=1e-06) for left, right in zip(deltas, (source_values[index] for index in indices)))):
            raise ValueError('monte_carlo path returns disagree with sampled source returns')

def validate_monte_carlo_gate(name, evidence, root, context, expected_status):
    gov._require_evidence_identity(evidence, 'monte_carlo PASS')
    runs = evidence.get('runs')
    seed = evidence.get('seed')
    if type(runs) is not int or runs <= 0 or type(seed) is not int:
        raise ValueError('monte_carlo PASS requires positive runs and an integer seed')
    if evidence.get('resampling_unit') != 'calendar_block' or type(evidence.get('block_length_bars')) is not int or evidence['block_length_bars'] < 1:
        raise ValueError('monte_carlo PASS requires persisted path results with calendar-block resampling metadata')
    path_points: list[list[dict[str, Any]]] = []
    path_payloads: list[dict[str, Any]] = []
    path_artifacts = evidence.get('path_artifacts')
    paths_ref = gov._first_artifact(evidence, ('paths_artifact', 'path_results_artifact', 'simulation_artifact', 'results_artifact', 'monte_carlo_artifact', 'source_artifact', 'artifact', 'source'))
    if 'paths' in evidence and isinstance(evidence['paths'], list) and (not all((gov._declared_artifact(ref) for ref in evidence['paths']))):
        raise ValueError('monte_carlo PASS requires inline paths to be artifact references')
    if isinstance(path_artifacts, list):
        if len(path_artifacts) != runs or any((not gov._declared_artifact(ref) for ref in path_artifacts)):
            raise ValueError('monte_carlo PASS requires one identity-bound path artifact per run')
        for index, path_ref in enumerate(path_artifacts):
            payload = gov._identity_artifact(root, path_ref, evidence, f'monte_carlo path artifact {index}')
            for key in ('runs', 'seed', 'resampling_unit', 'block_length_bars'):
                if key in payload and payload[key] != evidence[key]:
                    raise ValueError(f'monte_carlo path artifact disagrees with {key}')
            path_payloads.append(payload)
            raw_path = payload.get('points') or payload.get('path') or payload.get('mark_to_market')
            path_points.append(gov._timeline_from_value(raw_path, f'monte_carlo path {index}'))
    elif paths_ref is not None:
        payload = gov._identity_artifact(root, paths_ref, evidence, 'monte_carlo paths artifact')
        for key in ('runs', 'seed', 'resampling_unit', 'block_length_bars'):
            if key in payload and payload[key] != evidence[key]:
                raise ValueError(f'monte_carlo paths artifact disagrees with {key}')
        raw_paths = payload.get('paths') or payload.get('path_results') or payload.get('runs_results')
        if not isinstance(raw_paths, list) or len(raw_paths) != runs:
            raise ValueError('monte_carlo PASS requires persisted path results: one path per run')
        path_payloads.append(payload)
        for index, path in enumerate(raw_paths):
            path_points.append(gov._timeline_from_value(path, f'monte_carlo path {index}'))
    elif isinstance(evidence.get('paths'), list) and all((gov._declared_artifact(ref) for ref in evidence['paths'])):
        if len(evidence['paths']) != runs:
            raise ValueError('monte_carlo PASS requires persisted path results: one path per run')
        for index, path_ref in enumerate(evidence['paths']):
            payload = gov._identity_artifact(root, path_ref, evidence, f'monte_carlo path artifact {index}')
            path_payloads.append(payload)
            raw_path = payload.get('points') or payload.get('path') or payload.get('mark_to_market')
            path_points.append(gov._timeline_from_value(raw_path, f'monte_carlo path {index}'))
    else:
        raise ValueError('monte_carlo PASS requires identity-bound persisted path artifacts')
    grid_ref = gov._first_artifact(evidence, ('mark_to_market_grid_artifact', 'grid_artifact', 'mark_to_market_artifact', 'mark_to_market_grid'))
    grid_value: Any = None
    if grid_ref is not None:
        grid_payload = gov._identity_artifact(root, grid_ref, evidence, 'monte_carlo mark-to-market grid artifact')
        if grid_payload.get('status') not in (None, 'PASS'):
            raise ValueError('monte_carlo mark-to-market grid artifact must report PASS')
        grid_value = grid_payload
    elif path_payloads and isinstance(path_payloads[0].get('mark_to_market_grid'), (dict, list)):
        grid_value = path_payloads[0]['mark_to_market_grid']
    if grid_value is None:
        raise ValueError('monte_carlo PASS requires an identity-bound mark-to-market grid artifact')
    try:
        grid_points = gov._timeline_from_value(grid_value, 'monte_carlo mark-to-market grid')
    except ValueError as exc:
        raise ValueError(f'monte_carlo PASS requires persisted path results with a mark-to-market grid: {exc}') from exc
    grid_times = [gov.instant(point.get('time', point.get('timestamp'))) for point in grid_points]
    for index, path in enumerate(path_points):
        try:
            path_times = [gov.instant(point.get('time', point.get('timestamp'))) for point in path]
            if path_times != grid_times:
                raise ValueError('path timestamps disagree with the mark-to-market grid')
        except ValueError as exc:
            raise ValueError(f'monte_carlo PASS requires persisted path results: {exc}') from exc
    gov._validate_monte_carlo_derivation(evidence, root, path_points, path_payloads, runs, context=context)
    finals: list[float] = []
    drawdowns: list[float] = []
    for index, points in enumerate(path_points):
        final_bps, max_drawdown = gov._equity_summary(points, f'monte_carlo path {index}')
        finals.append(final_bps)
        drawdowns.append(max_drawdown)
        payload = path_payloads[index] if len(path_payloads) == runs else {}
        for key, computed in (('final_bps', final_bps), ('net_bps', final_bps), ('max_drawdown_bps', max_drawdown)):
            if key in payload:
                gov._assert_close(payload[key], computed, f'monte_carlo path {index} {key}')
    if not gov._finite_number(evidence.get('p05_final_bps')) or not gov._finite_number(evidence.get('max_drawdown_p95')):
        raise ValueError('monte_carlo PASS requires recomputable p05 final and p95 drawdown summaries')
    gov._assert_close(evidence['p05_final_bps'], gov._quantile(finals, 0.05, 'monte_carlo final returns'), 'monte_carlo p05 final')
    gov._assert_close(evidence['max_drawdown_p95'], gov._quantile(drawdowns, 0.95, 'monte_carlo drawdowns'), 'monte_carlo p95 drawdown')
    if 'ruin_probability' in evidence:
        threshold = evidence.get('ruin_threshold_bps')
        if not gov._finite_number(threshold) or not 0.0 <= float(evidence['ruin_probability']) <= 1.0:
            raise ValueError('monte_carlo PASS requires a finite ruin threshold and probability')
        ruined = 0
        for points in path_points:
            baseline = float(points[0].get('equity', points[0].get('equity_bps')))
            if min((float(point.get('equity', point.get('equity_bps'))) - baseline for point in points)) <= float(threshold):
                ruined += 1
        gov._assert_close(evidence['ruin_probability'], ruined / runs, 'monte_carlo ruin probability')
    plan = context.get('plan') if isinstance(context, dict) else None
    execution = plan.get('execution') if isinstance(plan, dict) else None
    max_drawdown_p95_limit = execution.get('monte_carlo_max_drawdown_p95_bps') if isinstance(execution, dict) else None
    if not gov._finite_number(max_drawdown_p95_limit) or float(max_drawdown_p95_limit) < 0.0:
        raise ValueError('monte_carlo requires a preregistered non-negative p95 drawdown limit')
    economically_accepted = float(evidence['p05_final_bps']) > 0.0 and float(evidence['max_drawdown_p95']) <= float(max_drawdown_p95_limit) + 1e-09
    if expected_status == 'PASS' and (not economically_accepted):
        raise ValueError('monte_carlo economic gate failed: p05 must be positive and p95 drawdown within the registered limit')
    if expected_status == 'FAIL' and economically_accepted:
        raise ValueError('monte_carlo FAIL contradicts the registered p05/drawdown acceptance limits')
