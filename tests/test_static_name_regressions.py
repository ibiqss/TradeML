"""Regressions for code paths that referenced names they never defined (found by a static sweep)."""
import pandas as pd
import pytest


def test_trade_context_export_reads_the_contract_regime():
    from analysis.strategy_factory.export_trade_context_csv import _regime_at
    frame = pd.DataFrame(dict(close=[1.0, 2.0]))
    frame.attrs["_contract_regime_table"] = pd.DataFrame(dict(regime_id=["trend_up", "range"]))
    assert _regime_at(frame, 1) == "range"
    assert _regime_at(frame, 5) is None


def test_gate_audit_ledger_arithmetic_rejects_a_missing_ledger_instead_of_crashing():
    from analysis.strategy_factory.strategy_gate_audit import _validate_ledger_arithmetic_evidence
    with pytest.raises(ValueError, match="hashed persisted ledger"):
        _validate_ledger_arithmetic_evidence({"rows": 3})
