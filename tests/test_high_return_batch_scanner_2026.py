import pandas as pd

from analysis.strategy_factory.high_return_batch_scanner_2026 import (
    COMPONENTS,
    PortfolioSpec,
    TARGET_RETURN_PCT,
    SymbolStack,
    _summarize_returns_fast,
    candidate_failed_gates,
    classify_candidate,
    spec_from_id,
)


def test_spec_from_id_roundtrips_known_component() -> None:
    stack = SymbolStack("SOL", (COMPONENTS["SOL"][1],))
    spec = PortfolioSpec((stack,))

    parsed = spec_from_id(spec.id)

    assert parsed.id == spec.id
    assert parsed.symbols == ("SOL",)


def test_target_200_without_controls_is_pending_not_pass() -> None:
    row = {
        "compounded_return_pct": TARGET_RETURN_PCT + 1.0,
        "trades": 80,
        "max_drawdown_pct": 10.0,
        "calendar": {
            "q1": {"compounded_return_pct": 10.0},
            "q2": {"compounded_return_pct": 10.0},
        },
    }

    assert classify_candidate(row) == "TARGET_200_PENDING_FULL_CONTROLS"
    assert candidate_failed_gates(row) == ["full_controls_not_run"]


def test_target_200_with_clean_controls_passes() -> None:
    row = {
        "compounded_return_pct": TARGET_RETURN_PCT + 1.0,
        "trades": 80,
        "max_drawdown_pct": 10.0,
        "monte_carlo_order_risk": {"max_drawdown_pct": {"p95": 20.0}},
        "calendar": {
            "q1": {"compounded_return_pct": 10.0},
            "q2": {"compounded_return_pct": 10.0},
        },
    }
    controls = {"shifted": {"status": "PASS"}, "random": {"status": "PASS"}}

    assert classify_candidate(row, controls) == "TARGET_200_BATCH_PASS_RESEARCH_ONLY"


def test_target_200_with_shifted_failure_stays_research_more() -> None:
    row = {
        "compounded_return_pct": TARGET_RETURN_PCT + 1.0,
        "trades": 80,
        "max_drawdown_pct": 10.0,
        "monte_carlo_order_risk": {"max_drawdown_pct": {"p95": 20.0}},
        "calendar": {
            "q1": {"compounded_return_pct": 10.0},
            "q2": {"compounded_return_pct": 10.0},
        },
    }
    controls = {"shifted": {"status": "FAIL"}, "random": {"status": "PASS"}}

    assert classify_candidate(row, controls) == "TARGET_200_RESEARCH_MORE_GATES_FAIL"
    assert candidate_failed_gates(row, controls) == ["shifted_controls"]


def test_fast_return_summary_reports_drawdown() -> None:
    summary = _summarize_returns_fast(pd.Series([0.50, -0.25, 0.10]))

    assert summary["trades"] == 3
    assert summary["compounded_return_pct"] > 0.0
    assert summary["max_drawdown_pct"] == 25.0
