"""Method-specific evidence validator. Governance remains the admission boundary."""
from __future__ import annotations
from analysis.strategy_factory import research_governance as gov


def validate_minimum_closed_trades_gate(name, evidence, root, context, expected_status):
    if type(evidence.get('trade_count')) is not int or evidence['trade_count'] < 0:
        raise ValueError('minimum_closed_trades PASS requires a typed trade count')
    if type(evidence.get('required')) is not int or evidence['required'] < gov.CANONICAL_PERFORMANCE_THRESHOLDS[name]:
        raise ValueError('minimum_closed_trades PASS requires the canonical threshold of at least 80')
    if evidence['trade_count'] < evidence['required']:
        raise ValueError('minimum_closed_trades PASS is below its declared threshold')

def validate_full_pf_gate(name, evidence, root, context, expected_status):
    if not gov._finite_number(evidence.get('profit_factor')) or not gov._finite_number(evidence.get('threshold')):
        raise ValueError('full_pf PASS requires finite PF and threshold')
    if evidence['threshold'] < gov.CANONICAL_PERFORMANCE_THRESHOLDS[name]:
        raise ValueError('full_pf PASS requires the canonical threshold of at least 1.20')
    if evidence['profit_factor'] < evidence['threshold']:
        raise ValueError('full_pf PASS is below its declared threshold')

def validate_recent_positive_gate(name, evidence, root, context, expected_status):
    if not gov._finite_number(evidence.get('net_bps')) or evidence['net_bps'] <= 0:
        raise ValueError(f'{name} PASS requires positive finite net bps')
    if type(evidence.get('trade_count')) is not int or evidence['trade_count'] <= 0:
        raise ValueError(f'{name} PASS requires a positive typed trade count')
    window = evidence.get('window')
    if not isinstance(window, dict):
        raise ValueError(f'{name} PASS requires an explicit calendar window')
    start = gov._evidence_time(window.get('start'), f'{name} window.start')
    end = gov._evidence_time(window.get('end'), f'{name} window.end')
    if not start < end:
        raise ValueError(f'{name} PASS requires a positive calendar window')
    if window.get('overlaps_holdout') is True and name != 'holdout_positive':
        raise ValueError(f'{name} PASS window overlaps the holdout')

def validate_max_drawdown_gate(name, evidence, root, context, expected_status):
    if not gov._finite_number(evidence.get('max_drawdown_bps')) or evidence['max_drawdown_bps'] < 0:
        raise ValueError('max_drawdown PASS requires finite non-negative drawdown')
    if not gov._finite_number(evidence.get('threshold_bps')) or evidence['threshold_bps'] < 0:
        raise ValueError('max_drawdown PASS requires a finite drawdown threshold')
    if evidence['max_drawdown_bps'] > evidence['threshold_bps']:
        raise ValueError('max_drawdown PASS exceeds its declared threshold')
