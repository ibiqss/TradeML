# -*- coding: utf-8 -*-
"""Blueprint validation and fixed gate evaluation for strategy research.

The factory blocks backtests for incomplete ideas. A strategy has to describe
why the market should pay, how it enters, how it exits, and how it fails before
it can move into any executable workbench.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_BLUEPRINT_FIELDS = (
    "market_mechanism",
    "setup",
    "trigger",
    "confirmation",
    "invalidation",
    "exit_model",
    "risk_model",
    "validation_gates",
)

STANDARD_VALIDATION_GATES: dict[str, Any] = {
    "gate_set": "standard_1h_v1",
    "min_closed_trades": 80,
    "min_profit_factor": 1.20,
    "require_recent_120d_positive": True,
    "require_holdout_positive": True,
    "require_stress_positive": True,
    "require_shifted_random_control_lift": True,
    "require_backtest_ledger_audit_pass": True,
    "require_stress_backtest_ledger_audit_pass": True,
    "require_walk_forward_pass": True,
    "require_monte_carlo_pass": True,
    "require_scenario_stress_pass": True,
    "max_drawdown_pct": 30.0,
}

# The thresholds are intentionally identical at research time.  The distinct
# identifier prevents a 5m report from being mislabeled as a 1h result while
# we keep a single conservative quality bar for both production timeframes.
STANDARD_5M_VALIDATION_GATES: dict[str, Any] = {
    **STANDARD_VALIDATION_GATES,
    "gate_set": "standard_5m_v1",
}

LOCKED_PAYOFF_VALIDATION_GATES: dict[str, Any] = {
    "gate_set": "locked_payoff_arbitrage_v1",
    "min_completed_contracts": 8,
    "min_traded_contracts": 6,
    "require_all_stress_trades_positive": True,
    "require_every_available_year_nonnegative": True,
    "require_adverse_convergence_within_buffer": True,
    "require_next_bar_execution": True,
    "max_stress_drawdown_pct": 1.0,
}

RECENT_REGIME_ALPHA_VALIDATION_GATES: dict[str, Any] = {
    "gate_set": "recent_regime_alpha_2026_v1",
    "min_non_overlapping_events": 15,
    "require_stress_positive": True,
    "require_q1_stress_positive": True,
    "require_q2_stress_positive": True,
    "require_execution_controls_pass": True,
    "max_drawdown_pct": 15.0,
}

BLOCKED_INCOMPLETE = "BACKTEST_BLOCKED_INCOMPLETE_BLUEPRINT"
BLOCKED_NO_METRICS = "BACKTEST_BLOCKED_NO_VALIDATION_METRICS"


@dataclass(frozen=True)
class BlueprintValidation:
    complete: bool
    status: str
    missing_fields: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "complete": self.complete,
            "status": self.status,
            "missing_fields": list(self.missing_fields),
            "reason": self.reason,
        }


def _has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _finite_metric(metrics: dict[str, Any], key: str, default: float) -> float:
    """Parse a numeric gate metric and fail closed on NaN/Infinity/garbage."""
    raw = metrics.get(key, default)
    if type(raw) not in {int, float}:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _strict_true(metrics: dict[str, Any], key: str) -> bool:
    """Only a JSON boolean true satisfies an evidence gate."""
    return metrics.get(key) is True


def _nonnegative_int_metric(metrics: dict[str, Any], key: str) -> int:
    """Parse count evidence without allowing NaN, negatives, or fractions."""
    raw = metrics.get(key, 0)
    if type(raw) not in {int, float}:
        return 0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(value) or value < 0 or not value.is_integer():
        return 0
    return int(value)


def validate_blueprint(data: dict[str, Any]) -> BlueprintValidation:
    """Validate the minimum strategy blueprint contract."""

    missing = tuple(field for field in REQUIRED_BLUEPRINT_FIELDS if not _has_content(data.get(field)))
    if missing:
        return BlueprintValidation(
            complete=False,
            status="BLOCKED",
            missing_fields=missing,
            reason=BLOCKED_INCOMPLETE,
        )
    return BlueprintValidation(
        complete=True,
        status="COMPLETE",
        missing_fields=(),
        reason="BLUEPRINT_COMPLETE",
    )


def load_blueprint(path: str | Path) -> dict[str, Any]:
    blueprint_path = Path(path)
    data = json.loads(blueprint_path.read_text(encoding="utf-8"))
    data.setdefault("id", blueprint_path.stem)
    data["_source_path"] = str(blueprint_path)
    return data


def load_blueprints(path: str | Path) -> list[dict[str, Any]]:
    """Load only official blueprint JSON files from a blueprint directory."""

    blueprint_dir = Path(path)
    if not blueprint_dir.exists():
        return []
    return [load_blueprint(item) for item in sorted(blueprint_dir.glob("*.json"))]


def evaluate_locked_payoff_gates(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {
            "decision": "BLOCKED",
            "reason": BLOCKED_NO_METRICS,
            "failed_gates": ["validation_metrics"],
            "gate_set": LOCKED_PAYOFF_VALIDATION_GATES["gate_set"],
        }
    failed: list[str] = []
    if _nonnegative_int_metric(metrics, "completed_contracts") < 8:
        failed.append("min_completed_contracts")
    if _nonnegative_int_metric(metrics, "traded_contracts") < 6:
        failed.append("min_traded_contracts")
    if not _strict_true(metrics, "all_stress_trades_positive"):
        failed.append("all_stress_trades_positive")
    if not _strict_true(metrics, "every_available_year_nonnegative"):
        failed.append("every_available_year_nonnegative")
    if not _strict_true(metrics, "adverse_convergence_within_buffer"):
        failed.append("adverse_convergence_within_buffer")
    if not _strict_true(metrics, "next_bar_execution"):
        failed.append("next_bar_execution")
    drawdown = _finite_metric(metrics, "stress_max_drawdown_pct", math.inf)
    if drawdown > LOCKED_PAYOFF_VALIDATION_GATES["max_stress_drawdown_pct"]:
        failed.append("stress_max_drawdown_pct")
    return {
        "decision": "RESEARCH_MORE" if not failed else "KILL",
        "reason": (
            "PASSED_LOCKED_PAYOFF_RESEARCH_GATES_NO_PROMOTION"
            if not failed
            else "FAILED_LOCKED_PAYOFF_RESEARCH_GATES"
        ),
        "failed_gates": failed,
        "gate_set": LOCKED_PAYOFF_VALIDATION_GATES["gate_set"],
    }


def evaluate_recent_regime_alpha_gates(
    metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    if not metrics:
        return {
            "decision": "BLOCKED",
            "reason": BLOCKED_NO_METRICS,
            "failed_gates": ["validation_metrics"],
            "gate_set": RECENT_REGIME_ALPHA_VALIDATION_GATES["gate_set"],
        }
    failed: list[str] = []
    if _nonnegative_int_metric(metrics, "non_overlapping_events") < 15:
        failed.append("min_non_overlapping_events")
    if _finite_metric(metrics, "stress_return_pct", -math.inf) <= 0.0:
        failed.append("stress_positive")
    if _finite_metric(metrics, "q1_stress_return_pct", -math.inf) <= 0.0:
        failed.append("q1_stress_positive")
    if _finite_metric(metrics, "q2_stress_return_pct", -math.inf) <= 0.0:
        failed.append("q2_stress_positive")
    if not _strict_true(metrics, "execution_controls_pass"):
        failed.append("execution_controls_pass")
    drawdown = _finite_metric(metrics, "max_drawdown_pct", math.inf)
    if drawdown > RECENT_REGIME_ALPHA_VALIDATION_GATES["max_drawdown_pct"]:
        failed.append("max_drawdown_pct")
    return {
        "decision": "RESEARCH_MORE" if not failed else "KILL",
        "reason": (
            "PASSED_2026_REGIME_ALPHA_GATES_NO_PROMOTION"
            if not failed
            else "FAILED_2026_REGIME_ALPHA_GATES"
        ),
        "failed_gates": failed,
        "gate_set": RECENT_REGIME_ALPHA_VALIDATION_GATES["gate_set"],
    }


def evaluate_validation_gates(
    metrics: dict[str, Any] | None,
    gate_set: str | None = None,
) -> dict[str, Any]:
    """Apply the fixed 1h research gates to already-produced metrics.

    This function does not run a strategy. It only classifies supplied metrics so
    the workbench decision remains deterministic and audit-friendly.
    """

    if gate_set == LOCKED_PAYOFF_VALIDATION_GATES["gate_set"]:
        return evaluate_locked_payoff_gates(metrics)
    if gate_set == RECENT_REGIME_ALPHA_VALIDATION_GATES["gate_set"]:
        return evaluate_recent_regime_alpha_gates(metrics)
    selected_standard_gates = (
        STANDARD_5M_VALIDATION_GATES
        if gate_set == STANDARD_5M_VALIDATION_GATES["gate_set"]
        else STANDARD_VALIDATION_GATES
    )
    if not metrics:
        return {
            "decision": "BLOCKED",
            "reason": BLOCKED_NO_METRICS,
            "failed_gates": ["validation_metrics"],
            "gate_set": selected_standard_gates["gate_set"],
        }

    failed: list[str] = []
    trades_key = "closed_trades" if "closed_trades" in metrics else "filled_trades"
    trades = _nonnegative_int_metric(metrics, trades_key)
    profit_factor = _finite_metric(metrics, "profit_factor", -math.inf)
    recent_120d_pnl = _finite_metric(metrics, "recent_120d_pnl_pct", -math.inf)
    holdout_pnl = _finite_metric(metrics, "holdout_pnl_pct", -math.inf)
    stress_pnl = _finite_metric(metrics, "stress_pnl_pct", -math.inf)
    max_drawdown = _finite_metric(metrics, "max_drawdown_pct", math.inf)
    control_lift = _strict_true(metrics, "shifted_random_control_lift")
    ledger_audit_pass = _strict_true(metrics, "backtest_ledger_audit_pass")
    stress_ledger_audit_pass = _strict_true(metrics, "stress_backtest_ledger_audit_pass")
    walk_forward_pass = _strict_true(metrics, "walk_forward_pass")
    monte_carlo_pass = _strict_true(metrics, "monte_carlo_pass")
    scenario_stress_pass = _strict_true(metrics, "scenario_stress_pass")

    if trades < selected_standard_gates["min_closed_trades"]:
        failed.append("min_closed_trades")
    if profit_factor < selected_standard_gates["min_profit_factor"]:
        failed.append("min_profit_factor")
    if recent_120d_pnl <= 0:
        failed.append("recent_120d_positive")
    if holdout_pnl <= 0:
        failed.append("holdout_positive")
    if stress_pnl <= 0:
        failed.append("stress_positive")
    if not control_lift:
        failed.append("shifted_random_control_lift")
    if not ledger_audit_pass:
        failed.append("backtest_ledger_audit_pass")
    if not stress_ledger_audit_pass:
        failed.append("stress_backtest_ledger_audit_pass")
    if not walk_forward_pass:
        failed.append("walk_forward_pass")
    if not monte_carlo_pass:
        failed.append("monte_carlo_pass")
    if not scenario_stress_pass:
        failed.append("scenario_stress_pass")
    if max_drawdown > selected_standard_gates["max_drawdown_pct"]:
        failed.append("max_drawdown_pct")

    if not failed:
        return {
            "decision": "RESEARCH_MORE",
            "reason": "PASSED_RESEARCH_GATES_NO_PROMOTION",
            "failed_gates": [],
            "gate_set": selected_standard_gates["gate_set"],
        }

    if failed == ["min_closed_trades"] and profit_factor >= 1.0 and recent_120d_pnl > 0:
        return {
            "decision": "RESEARCH_MORE",
            "reason": "INSUFFICIENT_SAMPLE_ONLY",
            "failed_gates": failed,
            "gate_set": selected_standard_gates["gate_set"],
        }

    return {
        "decision": "KILL",
        "reason": (
            "FAILED_STANDARD_5M_RESEARCH_GATES"
            if selected_standard_gates["gate_set"] == STANDARD_5M_VALIDATION_GATES["gate_set"]
            else "FAILED_STANDARD_1H_RESEARCH_GATES"
        ),
        "failed_gates": failed,
        "gate_set": selected_standard_gates["gate_set"],
    }
