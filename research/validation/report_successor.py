"""Immutable gate/artifact updates validated by the existing governance boundary."""
from __future__ import annotations

import copy

FIELD = "gate_evidence_update"
SCHEMA = "single_gate_evidence_successor_v1"
BATCH_SCHEMA = "gate_evidence_batch_successor_v1"
ARTIFACT_SCHEMA = "single_artifact_evidence_successor_v1"
RAW_CONTROL_ARTIFACT = "selected_raw_control_successor"
LINEAGE_FIELDS = frozenset({FIELD, "forward_evidence_parent_report", "selected_raw_control_successor_artifact"})


def _new_successor(parent):
    successor = copy.deepcopy(parent)
    for field in LINEAGE_FIELDS:
        successor.pop(field, None)
    # Preserve legacy raw evidence as content when extending its old envelope.
    if "selected_raw_control_successor_artifact" in parent:
        successor["artifacts"][RAW_CONTROL_ARTIFACT] = copy.deepcopy(parent["selected_raw_control_successor_artifact"])
    return successor


def attach_gate_update(parent, parent_ref, gate, check, human_ref):
    from analysis.strategy_factory import research_governance as gov
    if not isinstance(gate, str) or gate not in gov.CHECKS:
        raise ValueError("CAPABILITY_REQUIRED: unsupported single-gate report update")
    successor = _new_successor(parent)
    # Earlier updates remain immutable and fully reachable through parent_ref.
    # Their old root-only guards must not misinterpret a later gate update.
    successor[FIELD] = {"schema_version": SCHEMA, "parent_report": dict(parent_ref), "check_id": gate}
    successor["checks"][gate] = copy.deepcopy(check)
    successor["artifacts"]["human_report"] = dict(human_ref)
    return successor


def attach_artifact_update(parent, parent_ref, name, reference):
    if name != RAW_CONTROL_ARTIFACT:
        raise ValueError("CAPABILITY_REQUIRED: unsupported report artifact update")
    successor = _new_successor(parent)
    if name in successor["artifacts"]:
        raise ValueError("selected raw-control evidence is already attached")
    successor[FIELD] = {"schema_version": ARTIFACT_SCHEMA, "parent_report": dict(parent_ref), "artifact_id": name}
    successor["artifacts"][name] = dict(reference)
    return successor


def attach_gate_batch(parent, parent_ref, checks, human_ref):
    """One immutable report revision, never n recursive rewrites of metrics."""
    from analysis.strategy_factory import research_governance as gov
    if not isinstance(checks, dict) or not checks or not set(checks) <= set(gov.CHECKS):
        raise ValueError("unsupported gate batch")
    successor = _new_successor(parent)
    successor[FIELD] = dict(schema_version=BATCH_SCHEMA, parent_report=dict(parent_ref), check_ids=sorted(checks))
    successor["checks"].update(copy.deepcopy(checks))
    successor["artifacts"]["human_report"] = dict(human_ref)
    return successor


def validate_gate_update(report, root):
    from analysis.strategy_factory import research_governance as gov

    update = report.get(FIELD)
    if not isinstance(update, dict):
        raise ValueError("single-gate successor metadata is malformed")
    batch = update.get("schema_version") == BATCH_SCHEMA
    is_gate = update.get("schema_version") == SCHEMA or batch
    expected = {"schema_version", "parent_report", "check_ids" if batch else "check_id" if is_gate else "artifact_id"}
    if set(update) != expected:
        raise ValueError("single-gate successor metadata is malformed")
    gate = update.get("check_id") if is_gate and not batch else None
    gates = update.get("check_ids") if batch else [gate] if is_gate else []
    artifact = update.get("artifact_id") if not is_gate else None
    if (is_gate and (not isinstance(gates, list) or not gates or any(not isinstance(v, str) or v not in gov.CHECKS for v in gates)
            or gates != sorted(set(gates)))) or (
        not is_gate and (update.get("schema_version") != ARTIFACT_SCHEMA or artifact != RAW_CONTROL_ARTIFACT)
    ):
        raise ValueError("single-gate successor method/gate is unsupported")
    if any(field in report for field in LINEAGE_FIELDS - {FIELD}):
        raise ValueError("single-gate successor cannot retain competing root lineage markers")
    parent_ref = update["parent_report"]
    if not isinstance(parent_ref, dict) or set(parent_ref) != {"path", "sha256"}:
        raise ValueError("single-gate successor requires a hashed immutable parent")
    parent = gov._read_verified_json(root, parent_ref)
    if not isinstance(parent, dict):
        raise ValueError("single-gate successor parent is not a report")
    validation = gov.validate_report(parent, root)
    if validation.get("report_hash") != gov.digest(parent):
        raise ValueError("single-gate successor parent was not attested")
    if any(not isinstance(value.get(key), dict) for value in (report, parent) for key in ("checks", "artifacts")):
        raise ValueError("single-gate successor requires check and artifact objects")
    successor_core = {key: value for key, value in report.items() if key not in LINEAGE_FIELDS | {"checks", "artifacts"}}
    parent_core = {key: value for key, value in parent.items() if key not in LINEAGE_FIELDS | {"checks", "artifacts"}}
    if successor_core != parent_core:
        raise ValueError("single-gate successor changed immutable report identity/selection/metrics")
    parent_artifacts = copy.deepcopy(parent.get("artifacts", {}))
    if "selected_raw_control_successor_artifact" in parent:
        parent_artifacts[RAW_CONTROL_ARTIFACT] = parent["selected_raw_control_successor_artifact"]
    ignored_artifacts = {"human_report"} if is_gate else {artifact}
    if {key: value for key, value in report.get("checks", {}).items() if key not in gates} != {
        key: value for key, value in parent.get("checks", {}).items() if key not in gates
    } or {key: value for key, value in report.get("artifacts", {}).items() if key not in ignored_artifacts} != {
        key: value for key, value in parent_artifacts.items() if key not in ignored_artifacts
    }:
        raise ValueError("single-gate successor cannot change unrelated evidence")
    if not is_gate and (artifact in parent_artifacts or artifact not in report.get("artifacts", {})):
        raise ValueError("artifact successor must add exactly one previously absent evidence reference")
    # This only checks the immutable delta. validate_report continues normally
    # and independently recomputes every PASS/FAIL gate on the child as well.
