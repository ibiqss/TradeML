# -*- coding: utf-8 -*-
"""Mechanism-first strategy research contracts.

Mechanisms are pre-strategy hypotheses. They must explain why SOL 1h should
move before any blueprint, adapter, or backtest is allowed to exist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class NextAction(str, Enum):
    MECHANISM_REJECTED = "MECHANISM_REJECTED"
    NEEDS_DATA = "NEEDS_DATA"
    RUN_MECHANISM_DIAGNOSTICS = "RUN_MECHANISM_DIAGNOSTICS"
    MECHANISM_RANDOM_LIKE = "MECHANISM_RANDOM_LIKE"
    REGIME_CONDITIONAL = "REGIME_CONDITIONAL"
    BLUEPRINT_READY = "BLUEPRINT_READY"
    VALIDATION_FAILED_WITH_FORWARD_EDGE = "VALIDATION_FAILED_WITH_FORWARD_EDGE"
    VALIDATION_FAILED_NO_EDGE = "VALIDATION_FAILED_NO_EDGE"
    RESEARCH_MORE = "RESEARCH_MORE"


REQUIRED_MECHANISM_FIELDS = (
    "id",
    "family",
    "market_mechanism",
    "why_edge_should_exist",
    "trapped_actor",
    "pressure_source",
    "observable_pressure",
    "observable_pressure_features",
    "release_trigger",
    "release_trigger_features",
    "our_trade",
    "why_now",
    "autopsy_plan",
    "required_data",
    "observable_event",
    "expected_forward_behavior",
    "eligible_regimes",
    "falsification_tests",
    "kill_criteria",
    "promotion_criteria",
    "research_budget",
)


MECHANISM_DATA_ALIASES = {
    "SOL_1H_OHLCV": "SOL_1H_OHLCV",
    "BTC_1H_OHLCV": "BTC_1H_OHLCV",
    "ETH_1H_OHLCV": "ETH_1H_OHLCV",
    "FEATURE_LAYER": "FEATURE_LAYER",
    "FUTURES_CONTEXT": "FUTURES_CONTEXT",
    "FUNDING": "FUNDING",
    "PREMIUM_INDEX": "PREMIUM_INDEX",
    "MICROSTRUCTURE": "MICROSTRUCTURE",
    "AGGTRADES": "MICROSTRUCTURE",
    "AGGTRADES_1H": "MICROSTRUCTURE",
    "PERP_AGGTRADES": "MICROSTRUCTURE",
    "PERP_MICROSTRUCTURE": "MICROSTRUCTURE",
    "SPOT_AGGTRADES": "SPOT_MICROSTRUCTURE",
    "SPOT_MICROSTRUCTURE": "SPOT_MICROSTRUCTURE",
    "LIQUIDATIONS": "LIQUIDATIONS",
    "ORDER_BOOK": "ORDER_BOOK",
    "BOOKDEPTH": "ORDER_BOOK",
    "BTC_SPOT_1H": "BTC_SPOT_1H",
    "BTC_COIN_M_DELIVERY_1H": "BTC_COIN_M_DELIVERY_1H",
}


BLOCKED_NO_MECHANISM_REVIEW = "BLOCKED_NO_MECHANISM_REVIEW"


@dataclass(frozen=True)
class MechanismSpec:
    data: dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.data.get("id", ""))

    def required_data(self) -> set[str]:
        raw = self.data.get("required_data", [])
        if not isinstance(raw, list):
            return set()
        return {normalize_required_data(item) for item in raw}


@dataclass(frozen=True)
class MechanismReviewResult:
    mechanism_id: str
    status: str
    next_action: NextAction
    missing_fields: tuple[str, ...]
    missing_data: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanism_id": self.mechanism_id,
            "status": self.status,
            "next_action": self.next_action.value,
            "missing_fields": list(self.missing_fields),
            "missing_data": list(self.missing_data),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MechanismDiagnosticsResult:
    mechanism_id: str
    next_action: NextAction
    sample_size: int
    reason: str
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanism_id": self.mechanism_id,
            "next_action": self.next_action.value,
            "sample_size": int(self.sample_size),
            "reason": self.reason,
            "metrics": self.metrics,
        }


def normalize_required_data(value: Any) -> str:
    raw = str(value).strip().upper().replace("/", "_").replace("-", "_").replace(" ", "_")
    return MECHANISM_DATA_ALIASES.get(raw, raw)


def has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def validate_mechanism(spec: dict[str, Any]) -> tuple[bool, tuple[str, ...]]:
    missing = tuple(
        field for field in REQUIRED_MECHANISM_FIELDS if not has_content(spec.get(field))
    )
    return not missing, missing


def load_mechanism(path: str | Path) -> dict[str, Any]:
    item = Path(path)
    data = json.loads(item.read_text(encoding="utf-8"))
    data.setdefault("id", item.stem)
    data["_source_path"] = str(item)
    return data


def load_mechanisms(path: str | Path) -> list[dict[str, Any]]:
    mechanism_dir = Path(path)
    if not mechanism_dir.exists():
        return []
    return [load_mechanism(item) for item in sorted(mechanism_dir.glob("*.json"))]


def load_negative_evidence(path: str | Path) -> list[dict[str, Any]]:
    item = Path(path)
    if not item.exists():
        return []
    try:
        payload = json.loads(item.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    evidence = payload.get("negative_evidence", payload)
    return evidence if isinstance(evidence, list) else []


def negative_evidence_ids(evidence: list[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for row in evidence:
        if isinstance(row, dict) and row.get("mechanism_id"):
            ids.add(str(row["mechanism_id"]))
    return ids
