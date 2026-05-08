# -*- coding: utf-8 -*-
"""Blueprint validation and fixed gate evaluation for strategy research.

The factory blocks backtests for incomplete ideas. A strategy has to describe
why the market should pay, how it enters, how it exits, and how it fails before
it can move into any executable workbench.
"""

from __future__ import annotations

import json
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
    "gate_set": "standard_15m_v1",
    "min_closed_trades": 80,
    "min_profit_factor": 1.20,
    "require_recent_120d_positive": True,
    "require_holdout_positive": True,
    "require_stress_positive": True,
    "require_shifted_random_control_lift": True,
    "max_drawdown_pct": 30.0,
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


def evaluate_validation_gates(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Apply the fixed 15m research gates to already-produced metrics.

    This function does not run a strategy. It only classifies supplied metrics so
    the workbench decision remains deterministic and audit-friendly.
    """

    if not metrics:
        return {
            "decision": "BLOCKED",
            "reason": BLOCKED_NO_METRICS,
            "failed_gates": ["validation_metrics"],
            "gate_set": STANDARD_VALIDATION_GATES["gate_set"],
        }

    failed: list[str] = []
    trades = int(metrics.get("closed_trades", metrics.get("filled_trades", 0)) or 0)
    profit_factor = float(metrics.get("profit_factor", 0.0) or 0.0)
    recent_120d_pnl = float(metrics.get("recent_120d_pnl_pct", 0.0) or 0.0)
    holdout_pnl = float(metrics.get("holdout_pnl_pct", 0.0) or 0.0)
    stress_pnl = float(metrics.get("stress_pnl_pct", 0.0) or 0.0)
    max_drawdown = float(metrics.get("max_drawdown_pct", 999.0) or 999.0)
    control_lift = bool(metrics.get("shifted_random_control_lift", False))

    if trades < STANDARD_VALIDATION_GATES["min_closed_trades"]:
        failed.append("min_closed_trades")
    if profit_factor < STANDARD_VALIDATION_GATES["min_profit_factor"]:
        failed.append("min_profit_factor")
    if recent_120d_pnl <= 0:
        failed.append("recent_120d_positive")
    if holdout_pnl <= 0:
        failed.append("holdout_positive")
    if stress_pnl <= 0:
        failed.append("stress_positive")
    if not control_lift:
        failed.append("shifted_random_control_lift")
    if max_drawdown > STANDARD_VALIDATION_GATES["max_drawdown_pct"]:
        failed.append("max_drawdown_pct")

    if not failed:
        return {
            "decision": "RESEARCH_MORE",
            "reason": "PASSED_RESEARCH_GATES_NO_PROMOTION",
            "failed_gates": [],
            "gate_set": STANDARD_VALIDATION_GATES["gate_set"],
        }

    if failed == ["min_closed_trades"] and profit_factor >= 1.0 and recent_120d_pnl > 0:
        return {
            "decision": "RESEARCH_MORE",
            "reason": "INSUFFICIENT_SAMPLE_ONLY",
            "failed_gates": failed,
            "gate_set": STANDARD_VALIDATION_GATES["gate_set"],
        }

    return {
        "decision": "KILL",
        "reason": "FAILED_STANDARD_15M_RESEARCH_GATES",
        "failed_gates": failed,
        "gate_set": STANDARD_VALIDATION_GATES["gate_set"],
    }
