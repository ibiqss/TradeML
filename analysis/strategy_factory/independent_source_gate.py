"""Strict independent-source validation gate for the active strategy catalog.

The existing VectorBT/Backtrader audit is intentionally narrow: it replays an
already materialised entry/exit ledger and checks arithmetic.  That is useful,
but it cannot establish that the signal itself was independently regenerated.
This module makes that distinction executable and difficult to accidentally
paper over.

An independent-source pass requires explicit, machine-readable evidence for
every active candidate.  Free-form notes, a profitable metric, or an engine
parity PASS never satisfy the gate.  The gate is research-only: observation may
remain allowed by the normal contract, while independent validation and live
eligibility remain blocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = ROOT / "analysis/reports/strategy_surface_20260903.json"
DEFAULT_SURFACE = ROOT / "analysis/reports/independent_backtest_surface_20260904.json"
DEFAULT_SAVE = ROOT / "analysis/reports/independent_source_gate_20260904.json"
DEFAULT_MD = ROOT / "analysis/reports/independent_source_gate_20260904.md"

REQUIRED_EVIDENCE = (
    "source_artifact_integrity",
    "signal_replay",
    "data_lineage",
    "execution_replay",
    "risk_sized_replay",
    "stress_replay",
    "pristine_lockbox",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str | None:
    try:
        if not path.exists() or not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except (OSError, ValueError, RuntimeError):
        return None


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except (OSError, ValueError, RuntimeError):
        try:
            return str(path.absolute())
        except (OSError, RuntimeError):
            return str(path)


def _artifact_signatures(refs: Any) -> list[dict[str, Any]]:
    """Return explicit file identity for declared candidate evidence.

    Missing files are retained as records rather than silently omitted.  This
    makes a broken lineage visible in the gate output and prevents a filename
    that happens to exist elsewhere from satisfying the contract.
    """

    if not isinstance(refs, list):
        return []
    signatures: list[dict[str, Any]] = []
    for raw in refs:
        reference = str(raw or "").strip()
        if not reference:
            signatures.append(
                {
                    "declared_path": reference,
                    "resolved_path": None,
                    "exists": False,
                    "sha256": None,
                    "mtime": None,
                    "size_bytes": None,
                }
            )
            continue
        path = Path(reference)
        try:
            if not path.is_absolute():
                path = ROOT / path
            path = path.resolve()
            exists = path.is_file()
            stat = path.stat() if exists else None
        except (OSError, ValueError, RuntimeError):
            exists = False
            stat = None
        signatures.append(
            {
                "declared_path": reference,
                "resolved_path": _relative(path),
                "exists": exists,
                "sha256": _sha256(path),
                "mtime": stat.st_mtime if stat else None,
                "size_bytes": stat.st_size if stat else None,
            }
        )
    return signatures


def _resolve_ref(reference: str) -> Path:
    path = Path(reference)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _artifact_hash_matches(reference: Any, declared_hash: Any) -> bool:
    value = str(reference or "").strip()
    expected = str(declared_hash or "").strip().lower()
    if not value or not expected:
        return False
    try:
        actual = _sha256(_resolve_ref(value))
    except (OSError, ValueError, RuntimeError):
        return False
    return actual is not None and actual.lower() == expected


def _evidence_artifact_payload(item: dict[str, Any]) -> dict[str, Any]:
    """Load a declared evidence artifact, returning an empty object on failure.

    Evidence fields are consumed by a governance gate, so a matching hash is
    not enough: the referenced file must also be a readable JSON object.  The
    empty-object sentinel keeps the predicate construction below fail-closed
    without allowing malformed evidence to raise out of the audit.
    """

    try:
        reference = str(item.get("artifact_path") or "").strip()
        if not reference or not _artifact_hash_matches(reference, item.get("artifact_sha256")):
            return {}
        path = _resolve_ref(reference)
        if path.suffix.lower() != ".json" or not path.is_file():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RuntimeError):
        return {}
    return payload if isinstance(payload, dict) else {}


_EVIDENCE_PROOF_REQUIREMENTS: dict[str, dict[str, tuple[str, ...]]] = {
    "signal_replay": {
        "artifacts": ("raw_input_artifact", "generated_signal_artifact"),
        "result": ("matched_events", "mismatched_events", "extra_events", "missing_events"),
    },
    "data_lineage": {
        "artifacts": ("input_snapshot_artifact", "feature_snapshot_artifact"),
        "result": ("input_rows", "feature_rows", "input_hash_match", "feature_hash_match", "input_snapshot_hash", "feature_snapshot_hash"),
    },
    "execution_replay": {
        "artifacts": ("raw_input_artifact", "execution_output_artifact"),
        "result": ("bar_count", "trade_count", "used_trade_ledger", "execution_profile_hash"),
    },
    "risk_sized_replay": {
        "artifacts": ("wallet_artifact", "risk_replay_artifact"),
        "result": ("trade_count", "sizing_recomputed", "risk_profile_hash"),
    },
    "stress_replay": {
        "artifacts": ("cost_model_artifact", "stress_replay_artifact"),
        "result": ("scenario_id", "trade_count", "costs_applied", "net_bps", "cost_model_hash"),
    },
    "pristine_lockbox": {
        "artifacts": ("snapshot_artifact", "lock_manifest_artifact"),
        "result": ("locked", "used_for_selection", "snapshot_hash"),
    },
}

_EVIDENCE_PROOF_RESULT_KEYS = {
    "signal_replay": "comparison",
    "data_lineage": "lineage",
    "execution_replay": "replay",
    "risk_sized_replay": "sizing",
    "stress_replay": "scenario",
    "pristine_lockbox": "selection_lock",
}


def _canonical_json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _proof_artifact_matches(value: Any, expected_identity: str, expected_type: str, expected_role: str) -> bool:
    if not isinstance(value, dict):
        return False
    reference = str(value.get("path") or "").strip()
    declared_hash = str(value.get("sha256") or "").strip()
    declared_role = str(value.get("artifact_role") or "").strip()
    if not reference or not declared_hash:
        return False
    if not expected_identity or _identity_values(value) != {expected_identity} or declared_role != expected_role:
        return False
    try:
        suffix = _resolve_ref(reference).suffix.lower()
    except (OSError, ValueError, RuntimeError):
        return False
    if suffix != ".json":
        return False
    payload = _evidence_artifact_payload({"artifact_path": reference, "artifact_sha256": declared_hash})
    content = payload.get("content")
    if payload.get("schema_version") != "independent_proof_artifact_v1":
        return False
    if payload.get("evidence_type") != expected_type:
        return False
    if _identity_values(payload) != {expected_identity}:
        return False
    if payload.get("artifact_role") != expected_role:
        return False
    if not isinstance(content, (dict, list)) or not content:
        return False
    if isinstance(content, dict) and set(content) <= {"verified", "kind"}:
        return False
    return payload.get("content_sha256") == _canonical_json_hash(content)


def _nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _proof_result_valid(value: Any, key: str, item: dict[str, Any]) -> bool:
    if not isinstance(value, dict):
        return False
    required = _EVIDENCE_PROOF_REQUIREMENTS[key]["result"]
    if any(field not in value for field in required):
        return False
    if key == "signal_replay":
        counts = (value[field] for field in required)
        return all(_nonnegative_int(item) for item in counts) and all(
            value[field] == 0 for field in ("mismatched_events", "extra_events", "missing_events")
        )
    if key == "data_lineage":
        return (
            _nonnegative_int(value["input_rows"])
            and _nonnegative_int(value["feature_rows"])
            and value["input_hash_match"] is True
            and value["feature_hash_match"] is True
            and bool(str(value["input_snapshot_hash"] or "").strip())
            and bool(str(value["feature_snapshot_hash"] or "").strip())
        )
    if key == "execution_replay":
        return (
            _nonnegative_int(value["bar_count"])
            and _nonnegative_int(value["trade_count"])
            and value["used_trade_ledger"] is False
            and bool(str(value["execution_profile_hash"] or "").strip())
        )
    if key == "risk_sized_replay":
        return _nonnegative_int(value["trade_count"]) and value["sizing_recomputed"] is True and bool(str(value["risk_profile_hash"] or "").strip())
    if key == "stress_replay":
        return (
            bool(str(value["scenario_id"] or "").strip())
            and _nonnegative_int(value["trade_count"])
            and value["costs_applied"] is True
            and _finite_number(value["net_bps"])
            and bool(str(value["cost_model_hash"] or "").strip())
        )
    return value["locked"] is True and value["used_for_selection"] is False and bool(str(value["snapshot_hash"] or "").strip())


def _proof_result_matches_item(value: dict[str, Any], key: str, item: dict[str, Any]) -> bool:
    matches = {
        "data_lineage": (("input_snapshot_hash", "input_snapshot_hash"), ("feature_snapshot_hash", "feature_snapshot_hash")),
        "execution_replay": (("execution_profile_hash", "execution_profile_hash"),),
        "risk_sized_replay": (("risk_profile_hash", "risk_profile_hash"),),
        "stress_replay": (("scenario_id", "scenario_id"), ("cost_model_hash", "cost_model_hash")),
        "pristine_lockbox": (("snapshot_hash", "snapshot_hash"),),
    }.get(key, ())
    return all(
        bool(str(item.get(item_key) or "").strip()) and value.get(proof_key) == item.get(item_key)
        for proof_key, item_key in matches
    )


def _proof_content_valid(payload: dict[str, Any], key: str, expected_identity: str, item: dict[str, Any]) -> bool:
    proof = payload.get("proof")
    if not isinstance(proof, dict):
        return False
    for field in _EVIDENCE_PROOF_REQUIREMENTS[key]["artifacts"]:
        if not _proof_artifact_matches(proof.get(field), expected_identity, key, field):
            return False
    result = proof.get(_EVIDENCE_PROOF_RESULT_KEYS[key])
    return _proof_result_valid(result, key, item) and _proof_result_matches_item(result, key, item)


def _finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _identity_values(payload: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in ("candidate_id", "strategy_id", "declared_identity"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            values.add(value.strip())
    identity = payload.get("identity")
    if isinstance(identity, str) and identity.strip():
        values.add(identity.strip())
    elif isinstance(identity, dict):
        for key in ("candidate_id", "strategy_id"):
            value = identity.get(key)
            if isinstance(value, str) and value.strip():
                values.add(value.strip())
    return values


def _evidence_artifact_predicates(
    item: dict[str, Any],
    key: str,
    candidate: dict[str, Any],
) -> list[tuple[str, bool]]:
    payload = _evidence_artifact_payload(item)
    expected_identity = str(candidate.get("strategy_id") or candidate.get("candidate_id") or "").strip()
    item_identities = _identity_values(item)
    return [
        ("declared_evidence_identity_consistent", not item_identities or item_identities == {expected_identity}),
        ("artifact_path", bool(str(item.get("artifact_path") or "").strip())),
        ("artifact_hash_match", _artifact_hash_matches(item.get("artifact_path"), item.get("artifact_sha256"))),
        ("artifact_json_object", bool(payload)),
        ("artifact_schema_version", payload.get("schema_version") == "independent_evidence_v1"),
        ("artifact_type_matches_check", payload.get("evidence_type") == key),
        ("artifact_status=PASS", _pass(payload.get("status"))),
        ("artifact_identity_binding", bool(expected_identity and _identity_values(payload) == {expected_identity})),
        ("substantive_proof_content", _proof_content_valid(payload, key, expected_identity, item)),
    ]


def _obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _pass(value: Any) -> bool:
    return str(value).upper() == "PASS"


def _required_check(
    evidence: dict[str, Any],
    key: str,
    *,
    reason: str,
    predicates: list[tuple[str, bool]],
) -> dict[str, Any]:
    item = _obj(evidence.get(key))
    missing = [name for name, ok in predicates if not ok]
    status = "PASS" if item and not missing else "BLOCKED"
    return {
        "status": status,
        "required": True,
        "evidence_present": bool(item),
        "failed_requirements": missing,
        "reason": None if status == "PASS" else reason,
        "evidence": item,
    }


def assess_candidate(candidate: dict[str, Any], surface: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate one candidate without inferring missing provenance.

    ``independent_source_validation`` is the only accepted evidence location.
    This deliberate separation prevents an old report's generic ``gates`` or
    engine status from being mistaken for a source-independent replay.
    """

    candidate = _obj(candidate)
    surface = _obj(surface)
    explicit = _obj(candidate.get("independent_source_validation"))
    if not explicit:
        explicit = _obj(surface.get("independent_source_validation"))
    signal_hint = _obj(explicit.get("signal_replay"))
    legacy_fill_replay = bool(surface) and (
        not explicit
        or signal_hint.get("used_trade_ledger") is True
        or str(signal_hint.get("mode", "")).lower() == "immutable_fill_replay"
    )

    signal = _obj(explicit.get("signal_replay"))
    data = _obj(explicit.get("data_lineage"))
    execution = _obj(explicit.get("execution_replay"))
    risk = _obj(explicit.get("risk_sized_replay"))
    stress = _obj(explicit.get("stress_replay"))
    lockbox = _obj(explicit.get("pristine_lockbox"))

    artifact_predicates = {
        key: _evidence_artifact_predicates(_obj(explicit.get(key)), key, candidate)
        for key in (
            "signal_replay",
            "data_lineage",
            "execution_replay",
            "risk_sized_replay",
            "stress_replay",
            "pristine_lockbox",
        )
    }
    expected_identity = str(candidate.get("strategy_id") or candidate.get("candidate_id") or "").strip()
    candidate_identities = _identity_values(candidate)

    checks = {
        "candidate_identity_consistency": {
            "status": "PASS" if expected_identity and candidate_identities == {expected_identity} else "BLOCKED",
            "required": True,
            "evidence_present": bool(candidate_identities),
            "failed_requirements": [] if expected_identity and candidate_identities == {expected_identity} else ["candidate_identity_aliases_agree"],
            "reason": None if expected_identity and candidate_identities == {expected_identity} else "candidate strategy_id/candidate_id aliases conflict or are missing",
            "evidence": {"identities": sorted(candidate_identities)},
        },
        "signal_replay": _required_check(
            explicit,
            "signal_replay",
            reason="signal regeneration from raw bars/features is not proven; immutable fills are not sufficient",
            predicates=[
                ("status=PASS", _pass(signal.get("status"))),
                ("standalone_raw_reconstruction", str(signal.get("mode", "")) in {"standalone_raw_reconstruction", "raw_signal_replay"}),
                ("used_trade_ledger=false", signal.get("used_trade_ledger") is False),
                ("signal_source_declared", bool(str(signal.get("signal_source") or "").strip())),
                *artifact_predicates["signal_replay"],
            ],
        ),
        "data_lineage": _required_check(
            explicit,
            "data_lineage",
            reason="an independent immutable input/feature snapshot is not proven",
            predicates=[
                ("status=PASS", _pass(data.get("status"))),
                ("independent_data_lineage=true", data.get("independent_data_lineage") is True),
                ("input_snapshot_hash", bool(str(data.get("input_snapshot_hash") or "").strip())),
                ("feature_snapshot_hash", bool(str(data.get("feature_snapshot_hash") or "").strip())),
                *artifact_predicates["data_lineage"],
            ],
        ),
        "execution_replay": _required_check(
            explicit,
            "execution_replay",
            reason="independent bar-by-bar execution replay is not proven",
            predicates=[
                ("status=PASS", _pass(execution.get("status"))),
                ("mode=independent_bar_replay", str(execution.get("mode", "")) in {"independent_bar_replay", "raw_bar_replay"}),
                ("used_trade_ledger=false", execution.get("used_trade_ledger") is False),
                ("profile_hash", bool(str(execution.get("execution_profile_hash") or "").strip())),
                *artifact_predicates["execution_replay"],
            ],
        ),
        "risk_sized_replay": _required_check(
            explicit,
            "risk_sized_replay",
            reason="risk-sized portfolio replay is missing or incomplete",
            predicates=[
                ("status=PASS", _pass(risk.get("status"))),
                ("used_trade_ledger=false", risk.get("used_trade_ledger") is False),
                ("wallet_path", bool(str(risk.get("wallet_path") or "").strip())),
                ("position_sizing_declared", bool(str(risk.get("position_sizing") or "").strip())),
                ("risk_profile_hash", bool(str(risk.get("risk_profile_hash") or "").strip())),
                *artifact_predicates["risk_sized_replay"],
            ],
        ),
        "stress_replay": _required_check(
            explicit,
            "stress_replay",
            reason="stress costs/fills were not independently replayed",
            predicates=[
                ("status=PASS", _pass(stress.get("status"))),
                ("scenario_id", bool(str(stress.get("scenario_id") or "").strip())),
                ("used_trade_ledger=false", stress.get("used_trade_ledger") is False),
                ("cost_model_hash", bool(str(stress.get("cost_model_hash") or "").strip())),
                *artifact_predicates["stress_replay"],
            ],
        ),
        "pristine_lockbox": _required_check(
            explicit,
            "pristine_lockbox",
            reason="an untouched, pre-registered lockbox is not proven",
            predicates=[
                ("status=PASS", _pass(lockbox.get("status"))),
                ("locked=true", lockbox.get("locked") is True),
                ("used_for_selection=false", lockbox.get("used_for_selection") is False),
                ("snapshot_hash", bool(str(lockbox.get("snapshot_hash") or "").strip())),
                *artifact_predicates["pristine_lockbox"],
            ],
        ),
    }

    source_signatures = _artifact_signatures(candidate.get("source_artifacts", []))
    source_integrity_pass = bool(source_signatures) and all(
        item.get("exists") is True and bool(item.get("sha256")) for item in source_signatures
    )
    checks["source_artifact_integrity"] = {
        "status": "PASS" if source_integrity_pass else "BLOCKED",
        "required": True,
        "evidence_present": bool(source_signatures),
        "failed_requirements": [] if source_integrity_pass else ["every_declared_artifact_exists_and_is_hashed"],
        "reason": None if source_integrity_pass else "one or more declared candidate artifacts are missing or unhashed",
        "evidence": {"artifacts": source_signatures},
    }

    failed = [key for key, value in checks.items() if value["status"] != "PASS"]
    legacy_reason = (
        "surface report declares VectorBT/Backtrader immutable fill replay; it does not regenerate signals"
        if legacy_fill_replay
        else None
    )
    return {
        "candidate_id": str(candidate.get("strategy_id") or candidate.get("candidate_id") or "UNKNOWN"),
        "side": candidate.get("side"),
        "regime": candidate.get("regime"),
        "timeframe": candidate.get("timeframe"),
        "status": "EVIDENCE_CONTRACT_PASS" if not failed else "BLOCKED_INDEPENDENT_SOURCE",
        "evidence_contract_validated": not failed,
        "independent_source_validated": False,
        "independent_source_validation_scope": "NOT_ESTABLISHED_BY_STATIC_EVIDENCE",
        # This static evidence-contract audit does not establish independent
        # signal generation and cannot authorize shadow observation. Keep the
        # disposition fail-closed even when every artifact-shape check passes.
        "shadow_observation_allowed": False,
        "live_eligibility": "BLOCKED_INDEPENDENT_SOURCE",
        "legacy_fill_replay_detected": legacy_fill_replay,
        "legacy_fill_replay_reason": legacy_reason,
        "checks": checks,
        "failed_checks": failed,
        "source_artifacts": candidate.get("source_artifacts", []),
        "source_artifact_signatures": source_signatures,
        "signal_replay_comparison_ledger_used": signal.get("comparison_ledger_used"),
        "surface_engine_status": {
            "vectorbt": surface.get("vectorbt", {}).get("status") if isinstance(surface.get("vectorbt"), dict) else None,
            "backtrader": surface.get("backtrader", {}).get("status") if isinstance(surface.get("backtrader"), dict) else None,
            "arithmetic_audit": surface.get("arithmetic_audit", {}).get("status") if isinstance(surface.get("arithmetic_audit"), dict) else None,
            "counted_as_source_independence": False,
        },
    }


def _load_json_object(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RuntimeError):
        return None
    return payload if isinstance(payload, dict) else None


def _catalog_validation_errors(catalog: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    strategies = catalog.get("strategies")
    if not isinstance(strategies, list) or not strategies:
        return ["catalog.strategies must be a non-empty list"]
    for index, item in enumerate(strategies):
        if not isinstance(item, dict):
            errors.append(f"catalog.strategies[{index}] must be an object")
            continue
        if not str(item.get("strategy_id") or item.get("candidate_id") or "").strip():
            errors.append(f"catalog.strategies[{index}] is missing strategy_id")
        if not isinstance(item.get("source_artifacts"), list) or not item.get("source_artifacts"):
            errors.append(f"catalog.strategies[{index}] is missing source_artifacts")
    return errors


def build_report(catalog_path: Path = DEFAULT_CATALOG, surface_path: Path = DEFAULT_SURFACE) -> dict[str, Any]:
    catalog_payload = _load_json_object(catalog_path)
    catalog = catalog_payload or {}
    load_warnings: list[str] = []
    validation_errors: list[str] = []
    if catalog_payload is None:
        load_warnings.append("catalog could not be read as a JSON object; the independent-source gate is blocked")
        validation_errors.append("catalog is unreadable or not a JSON object")
    else:
        validation_errors.extend(_catalog_validation_errors(catalog))
    surface_payload: dict[str, Any] = {}
    try:
        surface_exists = surface_path.exists()
        surface_path_error = None
    except (OSError, RuntimeError, ValueError) as exc:
        surface_exists = False
        surface_path_error = f"surface path check failed: {type(exc).__name__}"
        validation_errors.append(surface_path_error)
    if surface_exists:
        loaded_surface = _load_json_object(surface_path)
        surface_payload = loaded_surface or {}
        if loaded_surface is None:
            load_warnings.append("surface report could not be read as a JSON object; source evidence remains blocked")
            validation_errors.append("surface report is unreadable or not a JSON object")
        elif not isinstance(loaded_surface.get("surfaces"), list):
            validation_errors.append("surface.surfaces must be a list when a surface report is supplied")
        else:
            for index, item in enumerate(loaded_surface["surfaces"]):
                if not isinstance(item, dict) or not str(item.get("strategy_id") or "").strip():
                    validation_errors.append(f"surface.surfaces[{index}] must be an object with strategy_id")
    surface_items = surface_payload.get("surfaces", [])
    if not isinstance(surface_items, list):
        surface_items = []
    surfaces = {
        str(item.get("strategy_id")): item
        for item in surface_items
        if isinstance(item, dict) and item.get("strategy_id")
    }
    strategies = catalog.get("strategies", [])
    if not isinstance(strategies, list):
        strategies = []
    candidates = [
        assess_candidate(item, surfaces.get(str(item.get("strategy_id"))))
        for item in strategies
        if isinstance(item, dict) and str(item.get("strategy_id") or item.get("candidate_id") or "").strip()
    ]
    all_pass = not validation_errors and bool(candidates) and all(item["evidence_contract_validated"] for item in candidates)
    return {
        "schema_version": "independent_source_gate_v1",
        "report": "FIVE_STRATEGY_INDEPENDENT_SOURCE_GATE",
        "generated_at": _now(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "shadow_observation": {
            "allowed_by_normal_contract": True,
            "quality_validation": "EVIDENCE_CONTRACT_VALIDATED" if all_pass else "NOT_PROVEN",
            "live_promotion": False,
        },
        "decision": "EVIDENCE_CONTRACT_VALIDATED" if all_pass else "INDEPENDENT_SOURCE_GATE_BLOCKED",
        "gate_contract": {
            "required_evidence": list(REQUIRED_EVIDENCE),
            "missing_evidence_is_blocking": True,
            "fill_replay_is_source_independence": False,
            "selection_or_promotion": False,
            "verdict_scope": "evidence_contract_only",
            "static_evidence_does_not_prove_independent_computation": True,
        },
        "provenance": {
            "catalog": _relative(catalog_path),
            "catalog_sha256": _sha256(catalog_path),
            "surface_report": _relative(surface_path),
            "surface_report_sha256": _sha256(surface_path),
        },
        "candidate_count": len(candidates),
        "candidates": candidates,
        "input_validation": {
            "status": "PASS" if not validation_errors else "BLOCKED",
            "errors": validation_errors,
        },
        "warnings": [
            "Current engine parity is an immutable fill/accounting audit only; it cannot establish independent signal alpha.",
            "A blocked independent-source gate does not delete or stop shadow observation; it blocks claims of external validation and any live path.",
            "An evidence-contract pass validates declared, hashed, typed evidence structure only; it does not prove that the replay was independently computed.",
        ] + load_warnings,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, list):
        return _safe_text(", ".join(str(item) for item in value) or "—")
    return _safe_text(value)


def _safe_text(value: Any) -> str:
    return str(value).encode("utf-8", errors="backslashreplace").decode("utf-8")


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Independent Source Gate — Active Strategy Catalog",
        "",
        "Bu kapı, mevcut engine parity audit’inden daha sıkıdır. VectorBT/Backtrader aynı immutable fill listesini tekrar oynatıyorsa bu **source-independent signal replay** sayılmaz.",
        "",
        f"Karar: **{report.get('decision')}**",
        "",
        "| Candidate | Status | Failed checks | Fill replay note | Live |",
        "|---|---|---|---|---|",
    ]
    for item in report.get("candidates", []):
        lines.append(
            f"| `{_safe_text(item.get('candidate_id'))}` | **{_safe_text(item.get('status'))}** | {_fmt(item.get('failed_checks'))} | {_fmt(item.get('legacy_fill_replay_reason'))} | **{_safe_text(item.get('live_eligibility'))}** |"
        )
    lines.extend(
        [
            "",
            "## Zorunlu kanıt",
            "",
            "Her aday için ham veriden bağımsız sinyal üretimi, bağımsız veri/feature snapshot hash’leri, bağımsız execution replay, risk-sized replay, stress replay ve seçimden önce kilitlenmiş lockbox gerekir.",
            "",
            "Shadow gözlemi normal contract izin veriyorsa sürdürülebilir; bu raporun BLOCKED olması yalnızca bağımsız doğrulama iddiasını ve canlı yolu kapatır.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--surface", default=str(DEFAULT_SURFACE))
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report = build_report(Path(args.catalog).resolve(), Path(args.surface).resolve())
    report["report_hash"] = hashlib.sha256(
        json.dumps(report, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = json.dumps(report, ensure_ascii=True, indent=2) + "\n"
    output = Path(args.save).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    write_markdown(report, Path(args.markdown).resolve())
    print(json.dumps({"decision": report["decision"], "candidate_count": report["candidate_count"], "report": str(output), "markdown": str(Path(args.markdown).resolve())}, ensure_ascii=True))
    return 0 if report["decision"] == "EVIDENCE_CONTRACT_VALIDATED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
