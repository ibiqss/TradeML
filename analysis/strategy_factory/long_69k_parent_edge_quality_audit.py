# -*- coding: utf-8 -*-
"""Audit whether the reconstructible 69k parent is also a validated alpha.

Event parity proves that an old research result can be replayed.  It does not
prove that the composition was selected without data snooping.  This audit
reads the exact source lineage and reports selection complexity, unvalidated
gates, and the validation work still required before the parent can be called
a shadow-ready strategy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
VERSION = "long_69k_parent_edge_quality_audit_v1"
SOURCE_SEARCH = ROOT / "analysis/reports/long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json"
COMBO_SEARCH = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
RECONSTRUCTION = ROOT / "analysis/reports/long_69k_parent_reconstruction_20260831.json"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_edge_quality_audit_20260904.json"


def _resolve_archived_artifact(path: Path) -> Path:
    """Resolve a known report relocation without substituting another artifact.

    The historical strategy-surface reports were moved under the managed
    archive.  Keep the canonical report names above for provenance, but allow
    read-only audits to consume that explicit relocation.  A missing basename
    remains an error; no fuzzy or newest-file fallback is permitted.
    """

    if path.exists():
        return path
    archived = ROOT / "archive" / "strategy_surface_overflow_20260903" / path.name
    return archived if archived.exists() else path


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"not an object: {path}")
    return payload


def _choice_complexity(choices: dict[str, Any]) -> dict[str, Any]:
    per_symbol: dict[str, Any] = {}
    total = 0
    for symbol, item in choices.items():
        config = item.get("base_config", {}) if isinstance(item, dict) else {}
        rule = item.get("rule", {}) if isinstance(item, dict) else {}
        active_config = {key: value for key, value in config.items() if value not in (None, False, 0, 0.0, "none")}
        active_rule = {key: value for key, value in rule.items() if key not in {"name", "prior_shift"} and value is not None}
        per_symbol[str(symbol)] = {
            "base_config_name": config.get("family"),
            "temporal_rule_name": rule.get("name"),
            "active_base_conditions": active_config,
            "active_temporal_bounds": active_rule,
            "condition_count": len(active_config) + len(active_rule),
        }
        total += per_symbol[str(symbol)]["condition_count"]
    return {"per_symbol": per_symbol, "total_active_conditions": total}


def _gate_audit(gates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, gate in enumerate(gates, start=1):
        controls = gate.get("controls", {}) if isinstance(gate, dict) else {}
        exact = gate.get("exact", {}) if isinstance(gate, dict) else {}
        output.append({
            "gate_number": index,
            "scope": gate.get("scope"),
            "mode": gate.get("mode"),
            "condition_count": len(gate.get("conditions", [])),
            "conditions": gate.get("conditions", []),
            "selection_evidence": {
                "row_level_delta_bps": gate.get("row_level_delta_bps"),
                "loss_saved_bps": gate.get("loss_saved_bps"),
                "winner_cost_bps": gate.get("winner_cost_bps"),
            },
            "exact_full_net_bps": exact.get("full", {}).get("net_return_bps") if isinstance(exact, dict) else None,
            "controls_status": controls.get("status", "MISSING") if isinstance(controls, dict) else "MISSING",
            "controls_reason": controls.get("reason") if isinstance(controls, dict) else None,
            "validated_for_parent_quality": bool(isinstance(controls, dict) and controls.get("status") == "PASS"),
        })
    return output


def build_report() -> dict[str, Any]:
    source_path = _resolve_archived_artifact(SOURCE_SEARCH)
    combo_path = _resolve_archived_artifact(COMBO_SEARCH)
    reconstruction_path = _resolve_archived_artifact(RECONSTRUCTION)
    source = _read(source_path)
    combo = _read(combo_path)
    reconstruction = _read(reconstruction_path)
    rank_one = source.get("results", [])[0]
    combo_one = combo.get("results", [])[0]
    choices = rank_one.get("mechanism_research", {}).get("choices", {})
    gate_audit = _gate_audit(combo_one.get("gates", []))
    unvalidated = [item for item in gate_audit if not item["validated_for_parent_quality"]]
    reconstruction_pass = reconstruction.get("status") == "PARENT_PARITY_PASS" and reconstruction.get("parity", {}).get("mismatch_count") == 0
    flags = []
    if reconstruction_pass:
        flags.append("EVENT_PARITY_PASS")
    else:
        flags.append("EVENT_PARITY_FAIL")
    if choices:
        flags.append("PER_SYMBOL_SEARCH_COMPOSITION")
    if unvalidated:
        flags.append("FULL_SAMPLE_LOSS_GATES_WITHOUT_TIMING_CONTROLS")
    flags.extend(["SELECTED_EXTENSION_MIX", "NO_STANDALONE_PARENT_VALIDATION_SNAPSHOT"])
    status = "RESEARCH_MORE" if reconstruction_pass else "NON_COMPARABLE"
    return {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_EDGE_QUALITY_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "status": status,
        "source": {
            "per_symbol_search": str(source_path.relative_to(ROOT)).replace("\\", "/"),
            "per_symbol_search_sha256": _sha256(source_path),
            "loss_gate_search": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "loss_gate_search_sha256": _sha256(combo_path),
            "reconstruction": str(reconstruction_path.relative_to(ROOT)).replace("\\", "/"),
            "reconstruction_sha256": _sha256(reconstruction_path),
        },
        "event_parity": {
            "pass": reconstruction_pass,
            "generated_trades": reconstruction.get("actual", {}).get("generated_trades"),
            "generated_net_bps": reconstruction.get("actual", {}).get("generated_net_return_bps"),
        },
        "selection_complexity": _choice_complexity(choices),
        "loss_gate_audit": gate_audit,
        "quality_flags": flags,
        "decision": {
            "status": status,
            "interpretation": "Reconstructible is not synonymous with validated. The 69k parent may stay a frozen economic reference, but it cannot be promoted or risk-scaled as an independently proven alpha while source gates are selected compositionally and timing controls are absent.",
            "required_before_parent_quality_claim": [
                "Ablate each source loss gate and each symbol rule against the same scheduler; report incremental contribution in every chronological fold.",
                "Run purged walk-forward selection: calibrate choices only on past data, then generate the next fold without reusing its labels.",
                "Run shifted-signal and random-timing controls on every selected fold, not only the final aggregate.",
                "Keep final untouched evidence separate from any feature/context diagnostic already inspected.",
                "Only after this passes, test stops, profit-taking, sizing and add overlays on the fixed parent."
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT), help="report JSON path")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "flags": report["quality_flags"], "unvalidated_gate_count": len([item for item in report["loss_gate_audit"] if not item["validated_for_parent_quality"]])}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
