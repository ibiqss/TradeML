# -*- coding: utf-8 -*-
"""Coverage inventory for the frozen four-sleeve shadow registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SLEEVE_MECHANISM_MAP = {
    "sideways_long": ["balance_rotation", "liquidity_reversal"],
    "sideways_short": ["balance_rotation", "liquidity_reversal"],
    "high_vol_long": ["volatility_expansion", "trend_continuation"],
    "high_vol_short": ["volatility_expansion", "liquidity_reversal"],
}


def build_sleeve_inventory(
    registry_path: str | Path = "analysis/reports/shadow_paper_candidate_registry.json",
) -> dict[str, Any]:
    """Audit the frozen registry without changing it or promoting anything."""

    path = Path(registry_path)
    if not path.exists():
        return {
            "registry_path": str(path),
            "status": "REGISTRY_NOT_FOUND",
            "frozen_registry_mutated": False,
            "candidates": [],
            "family_coverage": {},
            "coverage_gaps": ["registry_unavailable"],
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates", []) if isinstance(payload, dict) else []
    rows = []
    coverage: dict[str, list[str]] = {}
    for candidate in candidates:
        sleeve = str(candidate.get("sleeve", "unknown"))
        families = SLEEVE_MECHANISM_MAP.get(sleeve, [])
        rows.append(
            {
                "sleeve": sleeve,
                "candidate_id": candidate.get("candidate_id"),
                "side": candidate.get("side"),
                "timeframe": candidate.get("timeframe"),
                "status": candidate.get("status"),
                "validation_status": candidate.get("validation_status"),
                "mechanism_assumptions": families,
                "symbols": candidate.get("symbols", "not_explicit_in_registry"),
            }
        )
        for family in families:
            coverage.setdefault(family, []).append(sleeve)
    all_families = {"trend_continuation", "volatility_expansion", "liquidity_reversal", "balance_rotation", "relative_strength"}
    return {
        "registry_path": str(path),
        "registry_status": payload.get("registry_status") if isinstance(payload, dict) else None,
        "status": "AUDITED",
        "frozen_registry_mutated": False,
        "candidate_count": len(rows),
        "candidates": rows,
        "family_coverage": coverage,
        "coverage_gaps": sorted(all_families - set(coverage)),
        "interpretation": "Existing sleeves are frozen observations, not the foundation of the new alpha portfolio.",
    }
