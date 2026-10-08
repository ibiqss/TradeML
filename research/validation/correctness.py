"""Method-specific evidence validator. Governance remains the admission boundary."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from typing import Any
from analysis.strategy_factory import research_governance as gov


def _validate_legacy_causality_consistency(evidence: dict[str, Any], root: Path, context: dict[str, Any] | None) -> None:
    """Validate complete persisted prefix masks and outcome availability.

    A causality PASS is only meaningful when the validator can inspect every
    registered decision bar and the exact prefix comparison, not just a
    counter saying that a few checkpoints were sampled.  The mask and receipt
    artifacts are immutable, identity-bound JSON objects so metadata in the
    outer evidence envelope cannot stand in for their contents.
    """
    if not isinstance(context, dict) or not isinstance(context.get('plan'), dict):
        raise ValueError('causality PASS requires the registered plan context')
    plan = context['plan']
    scope = plan.get('scope')
    if not isinstance(scope, dict):
        raise ValueError('causality PASS requires the registered plan scope')
    symbols = scope.get('symbols')
    if not isinstance(symbols, list) or not symbols or any((not isinstance(symbol, str) or not symbol.strip() for symbol in symbols)):
        raise ValueError('causality PASS requires registered symbols')
    expected_start = gov._evidence_time(scope.get('start'), 'causality registered scope.start')
    expected_end = gov._evidence_time(scope.get('end'), 'causality registered scope.end')
    bar_seconds = gov._plan_bar_seconds(plan, 'causality')
    source_seed = evidence.get('source_seed')
    if not gov._declared_artifact(source_seed):
        raise ValueError('causality PASS requires a hashed source seed reference')
    source_seed_path = gov.reference(root, source_seed)
    registered_inputs = context.get('plan', {}).get('inputs')
    if not isinstance(registered_inputs, list) or not any((gov._declared_artifact(item) and gov._artifact_ref_equal(root, item, source_seed) and (item.get('role') in {'data', 'context'}) for item in registered_inputs)):
        raise ValueError('causality source seed is not a registered data/context input')
    registered_ledger_ref = context.get('registered_ledger_ref')
    if not gov._declared_artifact(registered_ledger_ref):
        raise ValueError('CAPABILITY_REQUIRED: causality requires the exact registered outcome ledger')
    registered_ledger_rows = gov._ledger_rows(root, registered_ledger_ref, 'causality registered outcome ledger')
    ledger_by_id: dict[str, dict[str, Any]] = {}
    ledger_by_signal: dict[tuple[str, datetime], str] = {}
    for index, row in enumerate(registered_ledger_rows):
        if not isinstance(row, dict):
            raise ValueError('causality registered ledger contains a malformed row')
        trade_id = gov._row_trade_id(row, f'causality registered ledger[{index}]')
        symbol_value = row.get('symbol')
        if not isinstance(symbol_value, str) or not symbol_value.strip():
            raise ValueError('causality registered ledger row requires a symbol')
        symbol = symbol_value.strip().upper()
        signal_keys = ('signal_time', 'signal_available_at', 'decision_time')
        if not any((key in row and row[key] not in (None, '') for key in signal_keys)):
            raise ValueError('CAPABILITY_REQUIRED: registered ledger has no exact signal-time identity')
        signal_time = gov._row_time_from_keys(row, signal_keys, f'causality registered ledger[{index}] signal')
        if trade_id in ledger_by_id or (symbol, signal_time) in ledger_by_signal:
            raise ValueError('causality registered ledger contains duplicate signal/trade identities')
        ledger_by_id[trade_id] = row
        ledger_by_signal[symbol, signal_time] = trade_id
    prefix_checks = evidence.get('prefix_checks')
    if not isinstance(prefix_checks, list) or not prefix_checks:
        raise ValueError('causality PASS requires persisted prefix checks')
    expected_symbol_set = {symbol.upper() for symbol in symbols}
    checks_by_symbol: dict[str, list[int]] = {}
    expected_signal_keys: set[tuple[str, datetime]] = set()
    total_checked = 0
    full_by_symbol: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    for index, item in enumerate(prefix_checks):
        if not isinstance(item, dict):
            raise ValueError(f'causality prefix check {index} is malformed')
        symbol = item.get('symbol')
        if not isinstance(symbol, str) or not symbol.strip() or symbol.upper() not in expected_symbol_set:
            raise ValueError('causality prefix check has an unregistered symbol')
        symbol = symbol.upper()
        prefix_bars = item.get('prefix_bars')
        if type(prefix_bars) is not int or prefix_bars <= 0:
            raise ValueError('causality prefix check requires positive prefix_bars')
        full_ref = item.get('full_signal_mask')
        prefix_ref = item.get('prefix_signal_mask')
        if not gov._declared_artifact(full_ref) or not gov._declared_artifact(prefix_ref):
            raise ValueError('causality prefix check requires hashed full and prefix mask artifacts')
        full = gov._identity_artifact(root, full_ref, evidence, f'causality full mask {symbol}')
        prefix = gov._identity_artifact(root, prefix_ref, evidence, f'causality prefix mask {symbol}')
        full_source = full.get('source_seed')
        prefix_source = prefix.get('source_seed')
        if not gov._declared_artifact(full_source) or not gov._artifact_ref_equal(root, full_source, source_seed):
            raise ValueError('causality full mask is not bound to the registered source seed')
        if not gov._declared_artifact(prefix_source) or not gov._artifact_ref_equal(root, prefix_source, source_seed):
            raise ValueError('causality prefix mask is not bound to the registered source seed')
        if source_seed_path in {gov.reference(root, full_ref), gov.reference(root, prefix_ref)}:
            raise ValueError('causality source seed cannot also be a mask artifact')
        if full.get('symbol') != symbol or prefix.get('symbol') != symbol:
            raise ValueError('causality mask artifact is not bound to its registered symbol')
        gov._validate_mask_snapshot(full, f'causality full mask {symbol}', expected_start=expected_start, expected_end=expected_end, bar_seconds=bar_seconds)
        gov._validate_mask_snapshot(prefix, f'causality prefix mask {symbol}')
        full_decisions = full['decisions']
        prefix_decisions = prefix['decisions']
        if prefix_bars >= len(full_decisions) or len(prefix_decisions) != prefix_bars:
            raise ValueError('causality prefix mask must be shorter than the full mask')
        full_start = gov._evidence_time(full.get('scope_start'), f'causality full mask {symbol}.scope_start')
        prefix_start = gov._evidence_time(prefix.get('scope_start'), f'causality prefix mask {symbol}.scope_start')
        if full_start != expected_start or prefix_start != expected_start:
            raise ValueError('causality prefix and full masks must share the registered start')
        prefix_end = gov._evidence_time(prefix.get('scope_end'), f'causality prefix mask {symbol}.scope_end')
        expected_prefix_end = gov._evidence_time(prefix_decisions[-1].get('time', prefix_decisions[-1].get('timestamp')), f'causality prefix mask {symbol} final decision') + gov.timedelta(seconds=bar_seconds)
        if prefix_end != expected_prefix_end:
            raise ValueError('causality prefix mask scope_end disagrees with its decision grid')
        for offset, (full_decision, prefix_decision) in enumerate(zip(full_decisions[:prefix_bars], prefix_decisions)):
            full_key = (gov._evidence_time(full_decision.get('time', full_decision.get('timestamp')), f'causality full mask {symbol}[{offset}].time'), bool(full_decision['signal']))
            prefix_key = (gov._evidence_time(prefix_decision.get('time', prefix_decision.get('timestamp')), f'causality prefix mask {symbol}[{offset}].time'), bool(prefix_decision['signal']))
            if full_key != prefix_key:
                raise ValueError('causality prefix decision mask disagrees with the full run')
        previous_prefixes = checks_by_symbol.setdefault(symbol, [])
        if prefix_bars in previous_prefixes:
            raise ValueError('causality prefix checks require unique checkpoints per symbol')
        previous_prefixes.append(prefix_bars)
        if symbol not in full_by_symbol:
            full_by_symbol[symbol] = (full_decisions, full)
            for decision in full_decisions:
                stamp = gov._evidence_time(decision.get('time', decision.get('timestamp')), f'causality full mask {symbol} decision')
                if decision['signal']:
                    expected_signal_keys.add((symbol, stamp))
        elif full_by_symbol[symbol][0] != full_decisions:
            raise ValueError('causality prefix checks for a symbol use different full masks')
        total_checked += prefix_bars
    if set(checks_by_symbol) != expected_symbol_set:
        raise ValueError('causality prefix checks must cover every registered symbol')
    if any((len(checkpoints) < 2 for checkpoints in checks_by_symbol.values())):
        raise ValueError('causality PASS requires at least two distinct prefix checkpoints per symbol')
    checked = evidence.get('real_prefix_decisions_checked')
    if type(checked) is not int or checked != total_checked or checked <= 0:
        raise ValueError('causality prefix decision count disagrees with persisted prefix masks')
    if not expected_signal_keys:
        raise ValueError('causality PASS requires at least one persisted signal decision')
    receipt_ref = evidence.get('outcome_availability_artifact')
    if not gov._declared_artifact(receipt_ref):
        raise ValueError('causality PASS requires a hashed outcome availability artifact')
    receipt = gov._identity_artifact(root, receipt_ref, evidence, 'causality outcome availability')
    if receipt.get('status') != 'PASS' or receipt.get('historical_receipt_proven') is not True:
        raise ValueError('causality outcome availability artifact must prove historical receipt')
    receipt_source = receipt.get('source_seed')
    if not gov._declared_artifact(receipt_source) or not gov._artifact_ref_equal(root, receipt_source, source_seed):
        raise ValueError('causality outcome availability is not bound to the registered source seed')
    receipt_ledger = gov._first_artifact(receipt, ('source_ledger_artifact', 'registered_ledger_artifact', 'ledger_artifact'))
    if not gov._declared_artifact(receipt_ledger) or not gov._artifact_ref_equal(root, receipt_ledger, registered_ledger_ref):
        raise ValueError('causality outcome availability is not bound to the exact registered ledger')
    rows = receipt.get('rows')
    if not isinstance(rows, list) or not rows or any((not isinstance(row, dict) for row in rows)):
        raise ValueError('causality outcome availability requires typed persisted rows')
    if receipt.get('outcome_count') != len(rows) or len(rows) != len(expected_signal_keys):
        raise ValueError('causality outcome availability does not cover every persisted signal')
    seen_outcomes: set[tuple[str, datetime]] = set()
    for index, row in enumerate(rows):
        symbol = row.get('symbol')
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError(f'causality outcome row {index} requires a symbol')
        symbol = symbol.upper()
        signal_time = gov._row_time_from_keys(row, ('signal_available_at', 'signal_time', 'decision_time'), f'causality outcome row[{index}] signal')
        outcome_time = gov._row_time_from_keys(row, ('outcome_available_at', 'outcome_time', 'exit_time'), f'causality outcome row[{index}] outcome')
        if outcome_time <= signal_time:
            raise ValueError('causality outcome availability must be strictly later than its signal')
        key = (symbol, signal_time)
        if key in seen_outcomes or key not in expected_signal_keys:
            raise ValueError('causality outcome rows do not match persisted signal decisions')
        trade_id = gov._row_trade_id(row, f'causality outcome row[{index}]')
        ledger_row = ledger_by_id.get(trade_id)
        if ledger_row is None or ledger_by_signal.get(key) != trade_id:
            raise ValueError('causality outcome row is not the matching registered signal/trade identity')
        ledger_outcome = gov._row_time_from_keys(ledger_row, ('outcome_available_at', 'exit_time', 'close_time'), f'causality registered ledger[{trade_id}] outcome')
        if ledger_outcome != outcome_time:
            raise ValueError('causality outcome availability disagrees with the registered ledger')
        seen_outcomes.add(key)
    if seen_outcomes != expected_signal_keys:
        raise ValueError('causality outcome availability is incomplete')


def _validate_causality_evidence(evidence: dict[str, Any], root: Path, context: dict[str, Any] | None) -> None:
    if isinstance(context, dict) and isinstance(context.get('v2_selected_context'), dict):
        from research.validation.causality import validate_raw_causality
        validate_raw_causality(evidence, root, context)
        return
    # Keep legacy content diagnostics readable, but they cannot originate a
    # new scientific PASS. Matching submitted masks is not executed proof.
    _validate_legacy_causality_consistency(evidence, root, context)
    raise ValueError('CAPABILITY_REQUIRED: causality requires selected v2 native raw-prefix execution')

def _validate_ledger_arithmetic_evidence(evidence: dict[str, Any], root: Path, context: dict[str, Any] | None=None) -> None:
    """Recompute the persisted ledger arithmetic before accepting PASS.

    A row count and two declared error counters are not arithmetic evidence.
    This validator deliberately stays on the persisted, hash-bound ledger and
    checks the complete price -> gross -> costs -> net identity row by row.
    """
    ledger_ref = gov._first_artifact(evidence, ('ledger_artifact', 'ledger_file', 'trade_artifact', 'ledger'))
    if not gov._declared_artifact(ledger_ref):
        raise ValueError('ledger_arithmetic PASS requires a hashed persisted ledger')
    ledger_path = gov.reference(root, ledger_ref)
    rows = gov._ledger_rows(root, ledger_ref, 'ledger_arithmetic persisted ledger')
    if not rows:
        raise ValueError('ledger_arithmetic PASS requires non-empty persisted trade rows')
    if type(evidence.get('rows')) is not int or evidence['rows'] != len(rows):
        raise ValueError('ledger_arithmetic evidence row count disagrees with persisted ledger')
    if 'ledger_path' in evidence:
        declared_path = evidence.get('ledger_path')
        if not isinstance(declared_path, str) or gov.resolve(root, declared_path) != ledger_path:
            raise ValueError('ledger_arithmetic evidence ledger_path disagrees with persisted ledger')
    if isinstance(context, dict):
        registered_ref = context.get('registered_ledger_ref')
        if not gov._declared_artifact(registered_ref) or not gov._artifact_ref_equal(root, ledger_ref, registered_ref):
            raise ValueError('ledger_arithmetic PASS ledger is not the registered report ledger')
        plan = context.get('plan')
        if not isinstance(plan, dict):
            raise ValueError('ledger_arithmetic PASS requires the registered plan')
    else:
        plan = None
    seen_ids: set[str] = set()
    price_errors: list[float] = []
    cost_errors: list[float] = []
    for index, row in enumerate(rows):
        label = f'ledger_arithmetic row[{index}]'
        if not isinstance(row, dict):
            raise ValueError(f'{label} is not a typed trade row')
        trade_id = row.get('trade_id')
        if not isinstance(trade_id, str) or not trade_id.strip() or trade_id in seen_ids:
            raise ValueError(f'{label} requires a unique trade_id')
        seen_ids.add(trade_id)
        if plan is not None:
            for key in ('candidate_id', 'candidate_version'):
                if row.get(key) != plan.get(key) or row.get(key) != evidence.get(key):
                    raise ValueError(f'{label} identity mismatch: {key}')
            scope = plan.get('scope')
            if not isinstance(scope, dict):
                raise ValueError('ledger_arithmetic PASS requires the registered plan scope')
            if row.get('symbol') not in scope.get('symbols', []) or row.get('regime') not in scope.get('regimes', []):
                raise ValueError(f'{label} is outside the registered scope')
            if row.get('timeframe') != scope.get('timeframe'):
                raise ValueError(f'{label} timeframe disagrees with the registered scope')
        side = row.get('side')
        if side not in {'LONG', 'SHORT'}:
            raise ValueError(f'{label} requires LONG or SHORT side')
        entry = row.get('entry_price')
        exit_ = row.get('exit_price')
        gross = row.get('gross_return_bps')
        net = row.get('net_return_bps')
        fee = row.get('fee_bps')
        slippage = row.get('slippage_bps')
        funding = row.get('funding_pnl_bps')
        values = (entry, exit_, gross, net, fee, slippage, funding)
        if any((not gov._finite_number(value) for value in values)):
            raise ValueError(f'{label} contains missing/non-finite price or cost fields')
        entry_value, exit_value, gross_value, net_value, fee_value, slippage_value, funding_value = map(float, values)
        if entry_value <= 0.0 or exit_value <= 0.0 or fee_value < 0.0 or (slippage_value < 0.0):
            raise ValueError(f'{label} contains invalid price or negative execution cost')
        expected_gross = (1.0 if side == 'LONG' else -1.0) * (exit_value / entry_value - 1.0) * 10000.0
        expected_net = expected_gross - fee_value - slippage_value + funding_value
        price_errors.append(abs(gross_value - expected_gross))
        cost_errors.append(abs(gross_value + funding_value - net_value - (fee_value + slippage_value)))
        if not gov.math.isclose(gross_value, expected_gross, rel_tol=1e-10, abs_tol=1e-06):
            raise ValueError(f'{label} gross return disagrees with entry/exit prices')
        if not gov.math.isclose(net_value, expected_net, rel_tol=1e-10, abs_tol=1e-06):
            raise ValueError(f'{label} net return disagrees with persisted costs')
        signal_time = gov._row_time(row, f'{label}.signal')
        entry_time = gov._row_time_from_keys(row, ('entry_time',), f'{label}.entry')
        outcome_time = gov._row_time_from_keys(row, ('outcome_available_at', 'exit_time'), f'{label}.outcome')
        if not signal_time <= entry_time <= outcome_time:
            raise ValueError(f'{label} contains invalid signal/entry/outcome chronology')
    for key, actual in (('max_abs_price_error_bps', max(price_errors)), ('max_abs_cost_error_bps', max(cost_errors))):
        declared = evidence.get(key)
        if not gov._finite_number(declared) or not gov.math.isclose(float(declared), actual, rel_tol=1e-10, abs_tol=1e-06):
            raise ValueError(f'ledger_arithmetic {key} disagrees with persisted reconciliation')

def validate_causality_gate(name, evidence, root, context, expected_status):
    checked = evidence.get('real_prefix_decisions_checked')
    if type(checked) is not int or checked <= 0:
        raise ValueError('causality PASS requires positive typed prefix decision count')
    if not isinstance(context, dict) or not isinstance(context.get('v2_selected_context'), dict):
        if evidence.get('historical_receipt_proven') is not True:
            raise ValueError('causality PASS cannot claim outcome availability without historical receipt proof')
    gov._validate_causality_evidence(evidence, root, context)

def validate_data_coverage_gate(name, evidence, root, context, expected_status):
    inputs = evidence.get('inputs')
    if not isinstance(inputs, list) or not inputs or any((not isinstance(item, dict) for item in inputs)):
        raise ValueError('data_coverage PASS requires typed input coverage records')
    if evidence.get('failed_inputs') not in ([], None):
        raise ValueError('data_coverage PASS contains failed inputs')
    if isinstance(context, dict):
        plan = context['plan']
        plan_scope = plan.get('scope')
        declared_scope = evidence.get('scope')
        if not isinstance(plan_scope, dict) or not isinstance(declared_scope, dict):
            raise ValueError('data_coverage PASS requires an evidence scope bound to the registered plan')
        for key in ('start', 'end', 'symbols', 'timeframe'):
            if declared_scope.get(key) != plan_scope.get(key):
                raise ValueError('data_coverage evidence scope disagrees with the registered plan')
        plan_inputs = plan.get('inputs')
        registered_inputs = [candidate for candidate in plan_inputs if isinstance(candidate, dict) and candidate.get('role') in {'data', 'context'}] if isinstance(plan_inputs, list) else []
        if not registered_inputs:
            raise ValueError('data_coverage PASS requires registered data/context inputs')
        registered_keys = [(candidate.get('path'), candidate.get('sha256'), candidate.get('role')) for candidate in registered_inputs]
        if any((len(key) != 3 or not all((isinstance(value, str) and value for value in key)) for key in registered_keys)):
            raise ValueError('data_coverage registered data/context input identity is incomplete')
        if len(set(registered_keys)) != len(registered_keys):
            raise ValueError('data_coverage registered data/context inputs contain duplicates')
        observed_keys = [(item.get('path'), item.get('sha256'), item.get('role')) for item in inputs]
        if any((len(key) != 3 or not all((isinstance(value, str) and value for value in key)) for key in observed_keys)):
            raise ValueError('data_coverage input evidence identity is incomplete')
        if len(set(observed_keys)) != len(observed_keys):
            raise ValueError('data_coverage PASS contains duplicate data/context input evidence')
        if set(observed_keys) != set(registered_keys):
            raise ValueError('data_coverage PASS must cover every registered data/context input exactly once')
    covered_data_symbols: set[str] = set()
    for item in inputs:
        if item.get('status') != 'PASS':
            raise ValueError('data_coverage PASS contains an input without PASS status')
        covered_data_symbols.update(gov._validate_data_input_content(root, item, context))
    if isinstance(context, dict):
        expected_data_symbols = {str(symbol).strip().upper() for symbol in context['plan']['scope'].get('symbols', [])}
        if covered_data_symbols != expected_data_symbols:
            raise ValueError('CAPABILITY_REQUIRED: data_coverage must prove usable OHLC for every registered symbol')

def validate_ledger_arithmetic_gate(name, evidence, root, context, expected_status):
    rows = evidence.get('rows')
    if type(rows) is not int or rows < 0:
        raise ValueError('ledger_arithmetic PASS requires a typed non-negative reconciled row count')
    ledger_ref = gov._first_artifact(evidence, ('ledger_artifact', 'ledger_file', 'trade_artifact'))
    if not gov._declared_artifact(ledger_ref):
        raise ValueError('ledger_arithmetic PASS requires a hashed ledger artifact')
    if gov._ledger_artifact_row_count(root, ledger_ref) != rows:
        raise ValueError('ledger_arithmetic evidence row count disagrees with persisted ledger')
    for key in ('max_abs_price_error_bps', 'max_abs_cost_error_bps'):
        value = evidence.get(key)
        if type(value) not in {int, float} or not gov.math.isfinite(value) or value < 0:
            raise ValueError(f'ledger_arithmetic PASS requires finite {key}')
    gov._validate_ledger_arithmetic_evidence(evidence, root, context)
