"""Method-specific evidence validator. Governance remains the admission boundary."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from typing import Any
from analysis.strategy_factory import research_governance as gov


def _validate_portfolio_binding(overlap_artifact: dict[str, Any], root: Path, context: dict[str, Any], points: list[dict[str, Any]], portfolio: dict[str, Any]) -> None:
    """Bind a portfolio MTM artifact to the registered ledger and full plan grid."""
    registered_ledger_ref = context.get('registered_ledger_ref')
    if not gov._declared_artifact(registered_ledger_ref):
        raise ValueError('portfolio_risk PASS requires the registered report ledger')
    source_ref = gov._first_artifact(overlap_artifact, ('source_ledger_artifact', 'registered_ledger_artifact', 'ledger_artifact', 'source_artifact'))
    if not gov._declared_artifact(source_ref) or not gov._artifact_ref_equal(root, source_ref, registered_ledger_ref):
        raise ValueError('portfolio_risk mark-to-market artifact is not bound to the registered ledger')
    plan = context.get('plan')
    if not isinstance(plan, dict) or not isinstance(plan.get('scope'), dict):
        raise ValueError('portfolio_risk PASS requires the registered plan scope')
    scope = plan['scope']
    start = gov._evidence_time(scope.get('start'), 'portfolio_risk registered scope.start')
    end = gov._evidence_time(scope.get('end'), 'portfolio_risk registered scope.end')
    execution = plan.get('execution')
    registered_initial_equity = execution.get('portfolio_initial_equity_usd') if isinstance(execution, dict) else None
    if not gov._finite_number(registered_initial_equity) or float(registered_initial_equity) <= 0.0:
        raise ValueError('portfolio_risk requires positive preregistered portfolio_initial_equity_usd')
    registered_rows = gov._ledger_rows(root, registered_ledger_ref, 'portfolio_risk registered ledger')
    if not registered_rows:
        raise ValueError('portfolio_risk registered ledger is empty')
    for index, row in enumerate(registered_rows):
        stamp = gov._row_time(row, f'portfolio_risk registered ledger[{index}]')
        if not start <= stamp <= end:
            raise ValueError('portfolio_risk registered ledger is outside the registered plan scope')
    declared_scope = overlap_artifact.get('scope') or overlap_artifact.get('window')
    if not isinstance(declared_scope, dict):
        raise ValueError('portfolio_risk mark-to-market artifact requires the registered scope')
    if gov._evidence_time(declared_scope.get('start'), 'portfolio_risk artifact scope.start') != start or gov._evidence_time(declared_scope.get('end'), 'portfolio_risk artifact scope.end') != end:
        raise ValueError('portfolio_risk mark-to-market artifact scope disagrees with the registered plan')
    if not points or gov.instant(points[0].get('time', points[0].get('timestamp'))) != start or gov.instant(points[-1].get('time', points[-1].get('timestamp'))) != end:
        raise ValueError('portfolio_risk mark-to-market timeline does not cover the registered plan scope')
    bar_seconds = gov._plan_bar_seconds(plan, 'portfolio_risk')
    expected_rows = int((end - start).total_seconds() / bar_seconds) + 1
    if expected_rows < 2 or len(points) != expected_rows:
        raise ValueError('portfolio_risk mark-to-market timeline does not cover the registered bar grid')
    expected_times = [start + gov.timedelta(seconds=bar_seconds * index) for index in range(expected_rows)]
    actual_times = [gov.instant(point.get('time', point.get('timestamp'))) for point in points]
    if actual_times != expected_times:
        raise ValueError('portfolio_risk mark-to-market timestamps do not match the registered bar grid')
    mark_time_set = set(actual_times)
    if overlap_artifact.get('artifact_kind') != 'mark_to_market_timeline' or overlap_artifact.get('valuation_basis') != 'bar_level_mark_to_market':
        raise ValueError('portfolio_risk requires a bar-level mark-to-market artifact')
    if not gov._declared_artifact(overlap_artifact.get('mark_to_market_source_artifact')):
        raise ValueError('portfolio_risk requires an identity-bound market mark source')
    source_prices = gov._validate_mark_to_market_binding(overlap_artifact, root, context, points)
    initial_equity = portfolio.get('initial_equity', overlap_artifact.get('initial_equity'))
    if not gov._finite_number(initial_equity) or float(initial_equity) <= 0.0:
        raise ValueError('portfolio_risk requires a positive persisted initial equity')
    initial_equity = float(initial_equity)
    if not gov.math.isclose(initial_equity, float(registered_initial_equity), rel_tol=1e-09, abs_tol=1e-06):
        raise ValueError('portfolio_risk initial equity disagrees with the registered plan')
    if not gov.math.isclose(float(points[0].get('equity', points[0].get('equity_bps'))), initial_equity, rel_tol=1e-09, abs_tol=1e-06):
        raise ValueError('portfolio_risk initial equity disagrees with the mark-to-market timeline')
    sized: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(registered_rows):
        trade_id = gov._row_trade_id(row, f'portfolio_risk registered ledger[{index}]')
        if trade_id in sized:
            raise ValueError('portfolio_risk registered ledger contains duplicate trade identifiers')
        required_fields = ('symbol', 'side', 'entry_time', 'exit_time', 'entry_price', 'exit_price', 'quantity', 'entry_fee_usd', 'exit_fee_usd', 'funding_pnl_usd')
        if any((key not in row for key in required_fields)):
            raise ValueError('portfolio_risk requires position-level sized fills and funding evidence')
        if row['side'] not in {'LONG', 'SHORT'} or not isinstance(row['symbol'], str) or (not row['symbol'].strip()):
            raise ValueError('portfolio_risk registered position identity is malformed')
        numeric_positive = ('entry_price', 'exit_price', 'quantity')
        numeric_nonnegative = ('entry_fee_usd', 'exit_fee_usd')
        if any((not gov._finite_number(row.get(key)) or float(row[key]) <= 0.0 for key in numeric_positive)):
            raise ValueError('portfolio_risk registered position contains invalid fill sizing')
        if any((not gov._finite_number(row.get(key)) or float(row[key]) < 0.0 for key in numeric_nonnegative)):
            raise ValueError('portfolio_risk registered position contains invalid execution costs')
        if not gov._finite_number(row.get('funding_pnl_usd')):
            raise ValueError('portfolio_risk registered position requires finite funding PnL')
        entry_time = gov._row_time_from_keys(row, ('actual_entry_time', 'entry_time'), f'portfolio_risk {trade_id} entry')
        exit_time = gov._row_time_from_keys(row, ('actual_exit_time', 'exit_time', 'outcome_available_at'), f'portfolio_risk {trade_id} exit')
        if not start <= entry_time < exit_time <= end:
            raise ValueError('portfolio_risk position interval is outside the registered scope')
        direction = 1.0 if row['side'] == 'LONG' else -1.0
        realized = direction * float(row['quantity']) * (float(row['exit_price']) - float(row['entry_price'])) - float(row['entry_fee_usd']) - float(row['exit_fee_usd']) + float(row['funding_pnl_usd'])
        sized[trade_id] = {**row, '_entry_time': entry_time, '_exit_time': exit_time, '_direction': direction, '_realized': realized}
    expected_realized = gov.math.fsum((item['_realized'] for item in sized.values()))
    declared_realized = overlap_artifact.get('realized_pnl_usd', portfolio.get('realized_pnl_usd'))
    if not gov._finite_number(declared_realized) or not gov.math.isclose(float(declared_realized), expected_realized, rel_tol=1e-09, abs_tol=1e-06):
        raise ValueError('portfolio_risk realized PnL disagrees with sized fills')
    funding_ref = overlap_artifact.get('funding_events_artifact')
    inputs = plan.get('inputs') if isinstance(plan, dict) else None
    if not gov._declared_artifact(funding_ref) or not isinstance(inputs, list) or (not any((gov._declared_artifact(item) and gov._artifact_ref_equal(root, item, funding_ref) and (item.get('role') in {'data', 'context'}) for item in inputs))):
        raise ValueError('portfolio_risk requires a pinned timestamped funding artifact, including an explicit empty event list')
    _, funding_rows = gov._read_tabular_artifact(root, funding_ref, 'portfolio_risk funding events')
    funding_events: list[dict[str, Any]] = []
    funding_by_trade: dict[str, float] = {}
    seen_funding: set[tuple[str, datetime]] = set()
    for index, event in enumerate(funding_rows):
        trade_id = gov._row_trade_id(event, f'portfolio_risk funding event[{index}]')
        row = sized.get(trade_id)
        if row is None:
            raise ValueError('portfolio_risk funding event references an unknown position')
        stamp = gov._row_time_from_keys(event, ('time', 'timestamp', 'funding_time'), f'portfolio_risk funding event[{index}]')
        amount = event.get('cash_delta_usd')
        if not gov._finite_number(amount):
            raise ValueError('portfolio_risk funding event requires finite cash_delta_usd')
        if not row['_entry_time'] < stamp <= row['_exit_time']:
            raise ValueError('portfolio_risk funding event is outside the position interval')
        if stamp not in mark_time_set:
            raise ValueError('portfolio_risk funding event is outside the registered mark grid')
        key = (trade_id, stamp)
        if key in seen_funding:
            raise ValueError('portfolio_risk funding events contain duplicate trade/timestamp rows')
        seen_funding.add(key)
        funding_by_trade[trade_id] = funding_by_trade.get(trade_id, 0.0) + float(amount)
        funding_events.append({'trade_id': trade_id, 'time': stamp, 'cash_delta_usd': float(amount)})
    for trade_id, row in sized.items():
        if not gov.math.isclose(funding_by_trade.get(trade_id, 0.0), float(row['funding_pnl_usd']), rel_tol=1e-09, abs_tol=1e-06):
            raise ValueError('portfolio_risk timestamped funding does not reconcile to the registered ledger')
    for index, point in enumerate(points):
        stamp = gov.instant(point.get('time', point.get('timestamp')))
        raw_marks = point.get('position_marks')
        if not isinstance(raw_marks, list) or any((not isinstance(mark, dict) for mark in raw_marks)):
            raise ValueError('portfolio_risk requires position marks on every timeline row')
        marks_by_id: dict[str, dict[str, Any]] = {}
        for mark in raw_marks:
            trade_id = mark.get('trade_id')
            if not isinstance(trade_id, str) or trade_id in marks_by_id or trade_id not in sized:
                raise ValueError('portfolio_risk position mark identity is malformed')
            if not gov._finite_number(mark.get('mark_price')) or float(mark['mark_price']) <= 0.0:
                raise ValueError('portfolio_risk position mark price is invalid')
            if not gov._finite_number(mark.get('quantity')) or not gov.math.isclose(float(mark['quantity']), float(sized[trade_id]['quantity']), rel_tol=1e-09, abs_tol=1e-09):
                raise ValueError('portfolio_risk position mark quantity disagrees with the ledger')
            symbol = mark.get('symbol', sized[trade_id]['symbol'])
            if symbol != sized[trade_id]['symbol']:
                raise ValueError('portfolio_risk position mark symbol disagrees with the ledger')
            market_price = source_prices.get((stamp, symbol))
            if market_price is None:
                scope_symbols = scope.get('symbols') if isinstance(scope, dict) else None
                if isinstance(scope_symbols, list) and len(scope_symbols) == 1:
                    market_price = source_prices.get((stamp, None))
            if market_price is None or not gov.math.isclose(float(mark['mark_price']), market_price, rel_tol=1e-09, abs_tol=1e-08):
                raise ValueError('portfolio_risk position mark price disagrees with the pinned symbol source')
            marks_by_id[trade_id] = mark
        active = {trade_id: row for trade_id, row in sized.items() if row['_entry_time'] <= stamp < row['_exit_time']}
        if set(marks_by_id) != set(active):
            raise ValueError('portfolio_risk position marks do not match open positions')
        if point.get('open_positions', point.get('positions')) != len(active):
            raise ValueError('portfolio_risk open position count disagrees with sized fills')
        wallet = initial_equity
        for row in sized.values():
            if row['_entry_time'] <= stamp:
                wallet -= float(row['entry_fee_usd'])
            if row['_exit_time'] <= stamp:
                wallet += row['_direction'] * float(row['quantity']) * (float(row['exit_price']) - float(row['entry_price'])) - float(row['exit_fee_usd'])
        wallet += gov.math.fsum((event['cash_delta_usd'] for event in funding_events if event['time'] <= stamp))
        unrealized = gov.math.fsum((row['_direction'] * float(row['quantity']) * (float(marks_by_id[trade_id]['mark_price']) - float(row['entry_price'])) for trade_id, row in active.items()))
        expected_equity = wallet + unrealized
        actual_equity = float(point.get('equity', point.get('equity_bps')))
        if not gov.math.isclose(actual_equity, expected_equity, rel_tol=1e-09, abs_tol=1e-06):
            raise ValueError('portfolio_risk equity disagrees with position marks and sized fills')
        if 'wallet' in point and (not gov._finite_number(point['wallet']) or not gov.math.isclose(float(point['wallet']), wallet, rel_tol=1e-09, abs_tol=1e-06)):
            raise ValueError('portfolio_risk wallet path disagrees with timestamped cash flows')
    final_equity = float(points[-1].get('equity', points[-1].get('equity_bps')))
    if not gov.math.isclose(final_equity, initial_equity + expected_realized, rel_tol=1e-09, abs_tol=1e-06):
        raise ValueError('portfolio_risk final equity disagrees with realized sized-fill PnL')

def _validate_portfolio_risk_replay(evidence: dict[str, Any], overlap_artifact: dict[str, Any], root: Path, context: dict[str, Any], points: list[dict[str, Any]]) -> None:
    """Re-run the registered sized-fill portfolio risk model from pinned inputs."""
    plan = context.get('plan')
    execution = plan.get('execution') if isinstance(plan, dict) else None
    risk_limits = execution.get('portfolio_risk_limits') if isinstance(execution, dict) else None
    if not isinstance(risk_limits, dict):
        raise ValueError('portfolio_risk PASS requires complete preregistered portfolio_risk_limits')
    ledger_ref = context.get('registered_ledger_ref')
    if not gov._declared_artifact(ledger_ref):
        raise ValueError('portfolio_risk replay requires the registered sized-fill ledger')
    ledger_rows = gov._ledger_rows(root, ledger_ref, 'portfolio_risk replay ledger')
    if not ledger_rows:
        raise ValueError('portfolio_risk replay ledger is empty')
    scope = plan.get('scope')
    symbols = scope.get('symbols') if isinstance(scope, dict) else None
    if not isinstance(symbols, list) or not symbols:
        raise ValueError('portfolio_risk replay requires registered symbols')
    replay_trades: list[dict[str, Any]] = []
    by_trade_id: dict[str, dict[str, Any]] = {}
    required_fill_fields = ('candidate_id', 'symbol', 'side', 'entry_price', 'exit_price', 'quantity', 'leverage', 'stop_price', 'entry_fee_usd', 'exit_fee_usd', 'close_cost_reserve_usd')
    for index, source in enumerate(ledger_rows):
        label = f'portfolio_risk replay ledger[{index}]'
        if any((key not in source for key in required_fill_fields)):
            raise ValueError('portfolio_risk replay requires candidate-bound fills, leverage, stop and close-cost reserve')
        if source.get('candidate_id') != plan.get('candidate_id'):
            raise ValueError('portfolio_risk replay ledger contains a different candidate')
        trade_id = gov._row_trade_id(source, label)
        if trade_id in by_trade_id:
            raise ValueError('portfolio_risk replay ledger contains duplicate trade identifiers')
        entry_value = source.get('actual_entry_time', source.get('entry_time'))
        exit_value = source.get('actual_exit_time', source.get('exit_time', source.get('outcome_available_at')))
        if entry_value is None or exit_value is None:
            raise ValueError('portfolio_risk replay fills require actual entry and exit times')
        trade = {**source, 'trade_id': trade_id, 'entry_time': entry_value, 'exit_time': exit_value}
        replay_trades.append(trade)
        by_trade_id[trade_id] = trade
    mark_ref = overlap_artifact.get('mark_to_market_source_artifact')
    if not gov._declared_artifact(mark_ref):
        raise ValueError('portfolio_risk replay requires a pinned market mark source')
    source_prices = gov._validate_mark_to_market_binding(overlap_artifact, root, context, points)
    import pandas as pd
    bar_seconds = gov._plan_bar_seconds(plan, 'portfolio_risk replay')
    start = gov._evidence_time(scope.get('start'), 'portfolio_risk replay scope.start')
    end = gov._evidence_time(scope.get('end'), 'portfolio_risk replay scope.end')
    expected_times = [start + gov.timedelta(seconds=bar_seconds * index) for index in range(int((end - start).total_seconds() / bar_seconds) + 1)]
    mark_columns: dict[str, list[float]] = {}
    for symbol in symbols:
        values: list[float] = []
        for stamp in expected_times:
            price = source_prices.get((stamp, symbol))
            if price is None and len(symbols) == 1:
                price = source_prices.get((stamp, None))
            if not gov._finite_number(price) or float(price) <= 0.0:
                raise ValueError('portfolio_risk replay market source lacks a complete symbol mark grid')
            values.append(float(price))
        mark_columns[symbol] = values
    mark_index = pd.DatetimeIndex([pd.Timestamp(stamp.isoformat()).tz_convert('UTC') for stamp in expected_times])
    marks = pd.DataFrame(mark_columns, index=mark_index)
    schedule_ref = risk_limits.get('expected_funding_schedule_artifact')
    _, schedule_rows = gov._read_tabular_artifact(root, schedule_ref, 'portfolio_risk expected funding schedule')
    schedule: dict[tuple[str, datetime], float] = {}
    for index, row in enumerate(schedule_rows):
        symbol = row.get('symbol')
        stamp = gov._row_time_from_keys(row, ('time', 'timestamp', 'funding_time'), f'portfolio_risk expected funding schedule[{index}]')
        rate = row.get('funding_rate')
        if not isinstance(symbol, str) or not gov._finite_number(rate):
            raise ValueError('portfolio_risk expected funding schedule has malformed rows')
        key = (symbol, stamp)
        if key in schedule:
            raise ValueError('portfolio_risk expected funding schedule contains duplicate events')
        schedule[key] = float(rate)
    expected_funding: list[dict[str, Any]] = []
    expected_cash_delta: dict[tuple[str, datetime], float] = {}
    for trade_id, trade in by_trade_id.items():
        entry = gov._row_time_from_keys(trade, ('entry_time',), f'portfolio_risk {trade_id} entry')
        exit_ = gov._row_time_from_keys(trade, ('exit_time',), f'portfolio_risk {trade_id} exit')
        for (symbol, stamp), funding_rate in schedule.items():
            if symbol != trade['symbol'] or not entry < stamp <= exit_:
                continue
            expected_funding.append({'trade_id': trade_id, 'time': stamp.isoformat()})
            mark_price = source_prices.get((stamp, symbol))
            if mark_price is None and len(symbols) == 1:
                mark_price = source_prices.get((stamp, None))
            direction = 1.0 if trade['side'] == 'LONG' else -1.0
            expected_cash_delta[trade_id, stamp] = -direction * float(trade['quantity']) * float(mark_price) * funding_rate
    actual_funding_ref = overlap_artifact.get('funding_events_artifact')
    if not gov._declared_artifact(actual_funding_ref):
        raise ValueError('portfolio_risk replay requires timestamped actual funding events')
    _, actual_funding = gov._read_tabular_artifact(root, actual_funding_ref, 'portfolio_risk actual funding events')
    actual_by_key: dict[tuple[str, datetime], dict[str, Any]] = {}
    for index, event in enumerate(actual_funding):
        trade_id = gov._row_trade_id(event, f'portfolio_risk actual funding[{index}]')
        stamp = gov._row_time_from_keys(event, ('time', 'timestamp', 'funding_time'), f'portfolio_risk actual funding[{index}]')
        key = (trade_id, stamp)
        if key in actual_by_key:
            raise ValueError('portfolio_risk actual funding contains duplicate trade/timestamp events')
        actual_by_key[key] = event
    if set(actual_by_key) != set(expected_cash_delta):
        raise ValueError('portfolio_risk actual funding coverage disagrees with the registered funding schedule')
    for key, expected_amount in expected_cash_delta.items():
        actual_amount = actual_by_key[key].get('cash_delta_usd')
        if not gov._finite_number(actual_amount) or not gov.math.isclose(float(actual_amount), expected_amount, rel_tol=1e-09, abs_tol=1e-06):
            raise ValueError('portfolio_risk actual funding amount disagrees with the registered rate and mark')
    timeframe = scope.get('timeframe')
    frequency = {'1m': '1min', '5m': '5min', '15m': '15min', '30m': '30min', '1h': '1h', '4h': '4h', '1d': '1d'}.get(timeframe)
    if frequency is None:
        raise ValueError('portfolio_risk replay has unsupported registered mark cadence')
    from analysis.strategy_factory.portfolio_mtm import replay_sized_fills
    replay = replay_sized_fills(replay_trades, marks, actual_funding, initial_equity=float(execution['portfolio_initial_equity_usd']), maintenance_rates=risk_limits['maintenance_rates'], expected_funding_events=expected_funding, max_dd_pct=float(risk_limits['max_drawdown_pct']), max_margin_pct=float(risk_limits['max_margin_pct']), max_maintenance_utilization_pct=float(risk_limits['max_maintenance_utilization_pct']), max_gross_exposure_pct=float(risk_limits['max_gross_exposure_pct']), global_risk_pct=float(risk_limits['global_risk_pct']), symbol_risk_pct=float(risk_limits['symbol_risk_pct']), direction_risk_pct=float(risk_limits['direction_risk_pct']), max_funding_debit_pct=float(risk_limits['max_funding_debit_pct']), frequency=frequency)
    if replay.get('status') != 'PASS' or replay.get('violations') or replay.get('rejected'):
        raise ValueError('portfolio_risk PASS contradicts the registered risk replay violations or rejected fills')
    persisted_event_path = overlap_artifact.get('event_path')
    replay_event_path = replay.get('event_path')
    if not isinstance(persisted_event_path, list) or len(persisted_event_path) != len(replay_event_path):
        raise ValueError('portfolio_risk requires the complete persisted lifecycle event path')

    def compare_path_rows(persisted: Any, computed: Any, label: str) -> None:
        if not isinstance(persisted, dict) or not isinstance(computed, dict):
            raise ValueError(f'{label} row is malformed')
        persisted_time = gov._row_time_from_keys(persisted, ('time', 'timestamp'), f'{label} persisted time')
        computed_time = gov._row_time_from_keys(computed, ('time', 'timestamp'), f'{label} replay time')
        if persisted_time != computed_time or persisted.get('stage') != computed.get('stage'):
            raise ValueError(f'{label} timestamp/stage disagrees with the risk replay')
        for key in ('wallet', 'equity', 'margin', 'maintenance', 'open_risk', 'drawdown_pct', 'exposure_pct', 'gross_exposure_pct', 'maintenance_utilization_pct', 'cumulative_funding_debit_pct', 'open_positions'):
            if key not in persisted or key not in computed:
                raise ValueError(f'{label} missing replayed metric: {key}')
            if key == 'open_positions':
                if type(persisted[key]) is not int or persisted[key] != computed[key]:
                    raise ValueError(f'{label} open position count disagrees with the risk replay')
            else:
                gov._assert_close(persisted[key], computed[key], f'{label} {key}')
        persisted_marks = persisted.get('position_marks')
        computed_marks = computed.get('position_marks')
        if not isinstance(persisted_marks, list) or not isinstance(computed_marks, list) or len(persisted_marks) != len(computed_marks):
            raise ValueError(f'{label} position marks disagree with the risk replay')
        persisted_by_id = {mark.get('trade_id'): mark for mark in persisted_marks if isinstance(mark, dict)}
        computed_by_id = {mark.get('trade_id'): mark for mark in computed_marks if isinstance(mark, dict)}
        if len(persisted_by_id) != len(persisted_marks) or set(persisted_by_id) != set(computed_by_id):
            raise ValueError(f'{label} position mark identities disagree with the risk replay')
        for trade_id, mark in computed_by_id.items():
            submitted = persisted_by_id[trade_id]
            for key in ('symbol', 'side'):
                if submitted.get(key) != mark.get(key):
                    raise ValueError(f'{label} position mark {key} disagrees with the risk replay')
            for key in ('quantity', 'mark_price'):
                if key not in submitted:
                    raise ValueError(f'{label} position mark lacks {key}')
                gov._assert_close(submitted[key], mark[key], f'{label} position mark {key}')
    timeline = overlap_artifact.get('timeline') or overlap_artifact.get('path') or overlap_artifact.get('mark_to_market')
    if not isinstance(timeline, list) or len(timeline) != len(replay.get('path', [])):
        raise ValueError('portfolio_risk canonical MTM path is incomplete')
    for index, (submitted, computed) in enumerate(zip(timeline, replay['path'])):
        compare_path_rows(submitted, computed, f'portfolio_risk canonical path[{index}]')
    for index, (submitted, computed) in enumerate(zip(persisted_event_path, replay_event_path)):
        compare_path_rows(submitted, computed, f'portfolio_risk lifecycle path[{index}]')
    for key in ('status', 'initial_equity', 'final_equity', 'realized_pnl_usd', 'max_drawdown_pct', 'max_bar_end_drawdown_pct'):
        if key not in overlap_artifact:
            raise ValueError(f'portfolio_risk artifact lacks replay summary: {key}')
        if key == 'status':
            if overlap_artifact[key] != replay[key]:
                raise ValueError('portfolio_risk replay status disagrees with persisted artifact')
        else:
            gov._assert_close(overlap_artifact[key], replay[key], f'portfolio_risk replay {key}')
    for key in ('rejected', 'violations'):
        if overlap_artifact.get(key) != replay.get(key):
            raise ValueError(f'portfolio_risk replay {key} disagree with persisted artifact')
    risk_summary = evidence.get('portfolio')
    if not isinstance(risk_summary, dict):
        raise ValueError('portfolio_risk PASS requires recomputed risk summary')
    summary_keys = {'max_drawdown_pct': 'max_drawdown_pct', 'max_bar_end_drawdown_pct': 'max_bar_end_drawdown_pct', 'max_margin_pct': 'max_margin_pct', 'max_gross_exposure_pct': 'max_gross_exposure_pct', 'max_maintenance_utilization_pct': 'max_maintenance_utilization_pct', 'max_open_risk_pct': 'max_open_risk_pct', 'max_funding_debit_pct': 'max_funding_debit_pct'}
    for evidence_key, replay_key in summary_keys.items():
        if not gov._finite_number(replay.get(replay_key)) or not gov._finite_number(risk_summary.get(evidence_key)):
            raise ValueError(f'portfolio_risk PASS requires finite replay measurement: {evidence_key}')
        gov._assert_close(risk_summary[evidence_key], replay[replay_key], f'portfolio_risk {evidence_key}')

def validate_portfolio_risk_gate(name, evidence, root, context, expected_status):
    gov._require_evidence_identity(evidence, 'portfolio_risk PASS')
    portfolio = evidence.get('portfolio')
    overlap = evidence.get('overlap') or evidence.get('mark_to_market')
    if not isinstance(portfolio, dict) or not portfolio:
        raise ValueError('portfolio_risk PASS requires a typed portfolio result')
    if not isinstance(overlap, dict) or not overlap:
        raise ValueError('portfolio_risk PASS requires typed overlap results')
    overlap_ref = gov._first_artifact(evidence, ('overlap_artifact', 'portfolio_artifact', 'mark_to_market_artifact', 'timeline_artifact'))
    if not gov._declared_artifact(overlap_ref):
        raise ValueError('portfolio_risk PASS requires an identity-bound mark-to-market artifact')
    overlap_artifact = gov._identity_artifact(root, overlap_ref, evidence, 'portfolio_risk mark-to-market artifact')
    persisted_timeline = overlap_artifact.get('timeline') or overlap_artifact.get('path') or overlap_artifact.get('mark_to_market')
    if not isinstance(persisted_timeline, list) or not persisted_timeline:
        raise ValueError('portfolio_risk PASS requires a persisted mark-to-market timeline')
    numeric_measurements = [portfolio.get(key) for key in ('max_drawdown_bps', 'max_drawdown_pct', 'max_bar_end_drawdown_pct', 'max_equity_at_risk_pct', 'peak_exposure_pct') if key in portfolio]
    if not numeric_measurements or any((type(value) not in {int, float} or not gov.math.isfinite(value) for value in numeric_measurements)):
        raise ValueError('portfolio_risk PASS requires finite portfolio risk measurements')
    timeline = persisted_timeline
    points = gov._path_points(timeline, 'portfolio_risk mark-to-market timeline')
    if context is not None:
        gov._validate_portfolio_binding(overlap_artifact, root, context, points, portfolio)
    inline_timeline = overlap.get('timeline') or overlap.get('path') or portfolio.get('timeline')
    if inline_timeline is not None:
        inline_points = gov._path_points(inline_timeline, 'portfolio_risk inline mark-to-market timeline')
        if len(inline_points) != len(points) or any((gov.instant(left.get('time', left.get('timestamp'))) != gov.instant(right.get('time', right.get('timestamp'))) or float(left.get('equity', left.get('equity_bps'))) != float(right.get('equity', right.get('equity_bps'))) for left, right in zip(points, inline_points))):
            raise ValueError('portfolio_risk contains conflicting persisted and inline timelines')
    if any((not isinstance(point.get('open_positions', point.get('positions')), int) or point.get('open_positions', point.get('positions')) < 0 or (not gov._finite_number(point.get('exposure_pct'))) or (point.get('exposure_pct') < 0) for point in points)):
        raise ValueError('portfolio_risk PASS requires complete position marks on every timeline row')
    if 'timeline' in overlap and 'timeline' in portfolio:
        portfolio_points = gov._path_points(portfolio['timeline'], 'portfolio_risk portfolio timeline')
        if len(portfolio_points) != len(points) or any((gov.instant(left.get('time', left.get('timestamp'))) != gov.instant(right.get('time', right.get('timestamp'))) or float(left.get('equity', left.get('equity_bps'))) != float(right.get('equity', right.get('equity_bps'))) for left, right in zip(points, portfolio_points))):
            raise ValueError('portfolio_risk contains conflicting mark-to-market timelines')
    coverage = overlap_artifact.get('coverage') or overlap.get('coverage') or portfolio.get('coverage')
    if not isinstance(coverage, dict):
        raise ValueError('portfolio_risk PASS requires typed position coverage')
    for key in ('grid_rows', 'positions_marked', 'expected_positions'):
        if type(coverage.get(key)) is not int or coverage[key] < 0:
            raise ValueError('portfolio_risk PASS requires typed position coverage')
    if coverage['grid_rows'] <= 0 or coverage['grid_rows'] != len(points) or coverage['expected_positions'] <= 0 or (coverage['positions_marked'] != coverage['expected_positions']) or (coverage.get('coverage_valid', True) is not True):
        raise ValueError('portfolio_risk PASS contains incomplete position coverage')
    for key in ('missing_positions', 'missing_rows', 'unmarked_rows'):
        if key in coverage and (type(coverage[key]) is not int or coverage[key] != 0):
            raise ValueError('portfolio_risk PASS contains incomplete position coverage')
    _, computed_drawdown_bps = gov._equity_summary(points, 'portfolio_risk mark-to-market timeline')
    if not any((key in portfolio for key in ('max_drawdown_bps', 'max_drawdown_pct', 'max_bar_end_drawdown_pct'))):
        raise ValueError('portfolio_risk PASS requires a timeline-derived drawdown measurement')
    if 'max_drawdown_bps' in portfolio:
        if context is not None:
            computed_drawdown_bps = gov._drawdown_in_initial_equity_bps(
                points, context['plan']['execution']['portfolio_initial_equity_usd'])
        if portfolio['max_drawdown_bps'] < 0:
            raise ValueError('portfolio_risk PASS requires non-negative drawdown')
        gov._assert_close(portfolio['max_drawdown_bps'], computed_drawdown_bps, 'portfolio_risk max drawdown')
    if 'max_drawdown_pct' in portfolio:
        if portfolio['max_drawdown_pct'] < 0:
            raise ValueError('portfolio_risk PASS requires non-negative drawdown')
    if 'max_bar_end_drawdown_pct' in portfolio:
        equities = [float(point.get('equity', point.get('equity_bps'))) for point in points]
        peak = equities[0]
        computed_pct = 0.0
        for equity in equities:
            peak = max(peak, equity)
            if peak <= 0:
                raise ValueError('portfolio_risk cannot derive percentage drawdown from non-positive equity')
            computed_pct = max(computed_pct, (peak - equity) / peak * 100.0)
        if portfolio['max_bar_end_drawdown_pct'] < 0:
            raise ValueError('portfolio_risk PASS requires non-negative bar-end drawdown')
        gov._assert_close(portfolio['max_bar_end_drawdown_pct'], computed_pct, 'portfolio_risk bar-end percentage drawdown')
    for index, point in enumerate(points):
        if 'drawdown_bps' in point:
            peak = max((float(item.get('equity', item.get('equity_bps'))) for item in points[:index + 1]))
            gov._assert_close(point['drawdown_bps'], peak - float(point.get('equity', point.get('equity_bps'))), 'portfolio_risk point drawdown')
        if index and 'equity_delta_bps' in point:
            previous = float(points[index - 1].get('equity', points[index - 1].get('equity_bps')))
            current = float(point.get('equity', point.get('equity_bps')))
            gov._assert_close(point['equity_delta_bps'], current - previous, 'portfolio_risk timeline equity delta')
    if context is None:
        raise ValueError('portfolio_risk PASS requires the registered plan and inputs for an end-to-end sized-fill risk replay')
    gov._validate_portfolio_risk_replay(evidence, overlap_artifact, root, context, points)
