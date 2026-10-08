# -*- coding: utf-8 -*-
"""Load and validate immutable research shadow bundles."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analysis.pipeline_contracts import strategy_policy_completeness
from analysis.pipeline_contracts import canonical_hash, sha256_file


ROOT = Path(__file__).resolve().parents[2]
FREEZE_PATH = ROOT / "config" / "pipeline_freeze.json"
REGISTRY_PATH = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
ACTIVE_SHADOW_STATUSES = {"SHADOW_OBSERVATION_ALLOWED", "SHADOW_RUNNING", "SHADOW_PAUSED"}
# Runtime admission must independently enforce the same mandatory research
# gates as report governance. Keep a contract test against governance.CHECKS;
# this loader must not rely on a cached ALLOWED flag from an old bundle.
REQUIRED_RESEARCH_GATES = frozenset({
    "causality", "data_coverage", "ledger_arithmetic", "minimum_closed_trades",
    "full_pf", "recent_positive", "holdout_positive", "stress_positive",
    "max_drawdown", "walk_forward", "monte_carlo", "timing_controls",
    "cost_stress", "independent_signal", "portfolio_risk", "random_p90_beaten",
})


class ShadowBundleError(RuntimeError):
    pass


def pipeline_freeze() -> dict[str, Any]:
    if not FREEZE_PATH.exists():
        # A missing safety manifest is not an "unfrozen" state.  Callers
        # must be able to distinguish an explicit allow-list from a missing
        # or corrupt control plane and fail closed in both cases.
        raise ShadowBundleError(f"pipeline freeze manifest missing: {FREEZE_PATH}")
    try:
        payload = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ShadowBundleError(f"pipeline freeze manifest unreadable: {FREEZE_PATH}") from exc
    return payload if isinstance(payload, dict) else {}


def assert_shadow_unfrozen() -> None:
    freeze = pipeline_freeze()
    if str(freeze.get("status", "")).startswith("FROZEN_") or freeze.get("allow_new_shadow_signals") is not True:
        raise ShadowBundleError("pipeline is frozen; new shadow signals are disabled")


def _component_horizon(component: str | None) -> int | None:
    """Extract the immutable ``h<N>`` horizon from a paper component id."""

    if not component:
        return None
    for token in reversed(str(component).split("::")):
        if token.lower().startswith("h") and token[1:].isdigit():
            return int(token[1:])
    return None


def _candidate_horizon(candidate_id: str | None) -> int | None:
    """Extract a legacy ``H<N>`` label without treating it as execution truth."""

    if not candidate_id:
        return None
    import re

    match = re.search(r"(?:^|_)H(\d+)$", str(candidate_id), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _resolve_path(path: str | Path, *, root: str | Path | None = None) -> Path:
    item = Path(path)
    root_path = Path(root).resolve() if root is not None else ROOT
    return item if item.is_absolute() else root_path / item


def _resolve_relocated_path(
    path: str | Path,
    *,
    anchor: Path | None = None,
    root: str | Path | None = None,
) -> Path:
    """Resolve a source-of-truth path, including an immutable archive move.

    Research run manifests retain their original repository-relative paths so
    their hashes and provenance remain readable. When a whole run is moved
    under ``archive/<name>/``, resolve that same relative path beneath the
    archive root if the live path no longer exists.
    """

    root_path = Path(root).resolve() if root is not None else ROOT.resolve()
    item = Path(path)
    if item.is_absolute():
        return item
    live = root_path / item
    if live.exists() or anchor is None:
        return live
    try:
        relative_anchor = anchor.resolve().relative_to(root_path)
        parts = relative_anchor.parts
        archive_index = parts.index("archive")
        if archive_index + 1 < len(parts):
            archive_root = root_path.joinpath(*parts[: archive_index + 2])
            relocated = archive_root / item
            if relocated.exists():
                return relocated
    except (ValueError, IndexError):
        pass
    return live


def _reject_reparse_components(path: Path, root: Path) -> None:
    root_path = Path(os.path.abspath(root))
    target = Path(os.path.abspath(path))
    try:
        relative = target.relative_to(root_path)
    except ValueError as exc:
        raise ShadowBundleError(f"path escapes project root: {path}") from exc
    current = root_path
    for part in relative.parts:
        current = current / part
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            continue
        is_junction = getattr(current, "is_junction", None)
        if (
            current.is_symlink()
            or (callable(is_junction) and is_junction())
            or (getattr(metadata, "st_file_attributes", 0) & 0x400) != 0
        ):
            raise ShadowBundleError(f"path contains a symlink/junction: {current}")


def _is_intentional_empty_no_trade_registry(registry: Any) -> bool:
    """Recognize only an explicit, live-disabled research reset."""

    if not isinstance(registry, dict):
        return False
    if registry.get("registry_status") != "RESEARCH_RESTART_EMPTY":
        return False
    if not isinstance(registry.get("active_candidate_count"), int) or isinstance(
        registry.get("active_candidate_count"), bool
    ) or registry.get("active_candidate_count") != 0:
        return False
    candidates = registry.get("candidates")
    if not isinstance(candidates, list) or candidates:
        return False

    # Accept the explicit spellings used by registry generations, but reject
    # any contradictory live flag.  At least one execution/live flag must
    # positively attest that this is a no-trade registry.
    live_flags: list[Any] = []
    live_disabled = False
    for payload in (registry, registry.get("common_rules")):
        if not isinstance(payload, dict):
            continue
        for key in ("live", "live_execution_enabled", "real_orders", "live_promotion"):
            if key in payload:
                live_flags.append(payload[key])
        if payload.get("live") is False or payload.get("live_execution_enabled") is False:
            live_disabled = True
    return bool(live_flags) and all(value is False for value in live_flags) and live_disabled


def load_shadow_registry(
    path: str | Path = REGISTRY_PATH,
    *,
    active_only: bool = True,
    root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load registry entries and their immutable bundles without inference.

    The registry is the only source for the normal multi-sleeve entrypoint.
    Content substring matching or a second hardcoded component list is not
    allowed here.  ``SHADOW_PAUSED`` entries are returned for audit when
    ``active_only`` is false, but are never used for new signals.
    """

    root_path = Path(root).resolve() if root is not None else ROOT.resolve()
    registry_path = _resolve_path(path, root=root_path)
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ShadowBundleError(f"shadow registry unreadable: {registry_path}") from exc
    candidates = registry.get("candidates") if isinstance(registry, dict) else None
    if not isinstance(candidates, list):
        raise ShadowBundleError("shadow registry candidates missing")
    # A deliberate research reset is a valid paused runtime state.  It must be
    # distinguishable from a truncated/corrupt registry (which still fails
    # closed above), so only the explicit status can authorize an empty result.
    empty_reset = active_only and _is_intentional_empty_no_trade_registry(registry)
    if empty_reset:
        return []
    selected: list[dict[str, Any]] = []
    seen_components: set[str] = set()
    seen_candidates: set[str] = set()
    seen_bundles: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ShadowBundleError("shadow registry candidate must be an object")
        status = str(candidate.get("status") or "")
        if active_only and status not in {"SHADOW_OBSERVATION_ALLOWED", "SHADOW_RUNNING"}:
            continue
        component = str(candidate.get("paper_component") or "").strip()
        if not component or component in seen_components:
            raise ShadowBundleError(f"registry component missing/duplicate: {component or candidate.get('candidate_id')}")
        bundle_ref = candidate.get("shadow_bundle") or candidate.get("bundle_path")
        if isinstance(candidate.get("evidence_bundle"), dict):
            bundle_ref = bundle_ref or candidate["evidence_bundle"].get("path")
        if not bundle_ref:
            raise ShadowBundleError(f"registry bundle missing: {candidate.get('candidate_id')}")
        bundle_path = _resolve_relocated_path(
            str(bundle_ref), anchor=registry_path, root=root_path
        )
        bundle = load_shadow_bundle(
            bundle_path,
            require_unfrozen=False,
            verify_manifest=True,
            root=root_path,
        )
        candidate_id = str(candidate.get("candidate_id") or "").strip()
        bundle_id = str(bundle.get("bundle_id") or "").strip()
        if not candidate_id or candidate_id in seen_candidates:
            raise ShadowBundleError(f"registry candidate id missing/duplicate: {candidate_id or '<missing>'}")
        if not bundle_id or bundle_id in seen_bundles:
            raise ShadowBundleError(f"registry bundle id missing/duplicate: {bundle_id or '<missing>'}")
        bundle_status = str(bundle.get("status") or "")
        if active_only and bundle_status in {"SHADOW_PAUSED", "SHADOW_EXPIRED"}:
            raise ShadowBundleError(
                f"active registry references non-runnable bundle: {candidate_id} status={bundle_status}"
            )
        bundle_component = str(bundle.get("component") or bundle.get("paper_component") or "").strip()
        if bundle_component != component:
            raise ShadowBundleError(
                f"component/bundle mismatch: {candidate.get('candidate_id')} registry={component} bundle={bundle_component}"
            )
        for key in ("candidate_id", "candidate_version", "run_id"):
            if candidate.get(key) and str(candidate[key]) != str(bundle.get(key)):
                raise ShadowBundleError(f"registry/bundle {key} mismatch: {candidate.get('candidate_id')}")
        component_horizon = _component_horizon(component)
        profile = bundle.get("execution_profile") or {}
        try:
            profile_horizon = int(profile.get("horizon_bars"))
        except (TypeError, ValueError):
            profile_horizon = None
        if component_horizon is not None and profile_horizon != component_horizon:
            raise ShadowBundleError(
                f"component/profile horizon mismatch: {component} component={component_horizon} profile={profile_horizon}"
            )
        selected.append({"registry": candidate, "bundle": bundle, "bundle_path": str(bundle_path)})
        seen_components.add(component)
        seen_candidates.add(candidate_id)
        seen_bundles.add(bundle_id)
    if active_only and not selected:
        raise ShadowBundleError("no active shadow candidates in registry")
    if active_only and "deployment_contract" in registry:
        _validate_declared_roster(registry["deployment_contract"], selected)
    return selected


def _validate_declared_roster(contract: dict, entries: list[dict]) -> None:
    """A versioned deployment declares identities, not an implicit sleeve count."""
    if not isinstance(contract, dict) or contract.get("schema_version") != "shadow_roster_v1":
        raise ShadowBundleError("invalid shadow deployment contract")
    if contract.get("live_execution_enabled") is not False:
        raise ShadowBundleError("shadow deployment live execution must be false")
    expected = contract.get("candidate_ids")
    if (not isinstance(expected, list) or not expected
            or not all(isinstance(x, str) and x.strip() == x and x for x in expected)
            or len(set(expected)) != len(expected)):
        raise ShadowBundleError("shadow deployment candidate identities invalid")
    actual = [entry["bundle"].get("candidate_id") for entry in entries]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ShadowBundleError("shadow deployment candidate roster mismatch")


def validate_shadow_registry(
    path: str | Path = REGISTRY_PATH,
    *,
    root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Validate the complete active registry and return bundle records."""

    root_path = Path(root).resolve() if root is not None else ROOT.resolve()
    entries = load_shadow_registry(path, active_only=True, root=root_path)
    registry = json.loads(_resolve_path(path, root=root_path).read_text(encoding="utf-8"))
    if _is_intentional_empty_no_trade_registry(registry):
        # A deployment contract still has to be internally valid.  In
        # particular, do not let an empty reset bypass a non-empty declared
        # roster; the normal roster validator will reject that mismatch.
        if "deployment_contract" in registry:
            _validate_declared_roster(registry["deployment_contract"], entries)
        return entries
    if "deployment_contract" in registry:
        _validate_declared_roster(registry["deployment_contract"], entries)
        return entries
    # Preserve legacy semantics; a three-reference deployment must explicitly
    # declare its roster instead of relaxing the old four-sleeve check globally.
    sleeves = {str(item["registry"].get("sleeve") or "") for item in entries}
    if len(entries) != 4 or len(sleeves) != len(entries):
        raise ShadowBundleError(f"active shadow registry must contain four unique sleeves; got {len(entries)}")
    return entries


def _verify_artifact_manifest(
    bundle_path: Path,
    bundle: dict[str, Any],
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    root_path = Path(root).resolve() if root is not None else ROOT.resolve()
    manifest_path = bundle_path.parent / "artifact_manifest.json"
    _reject_reparse_components(manifest_path, root_path)
    if not manifest_path.exists():
        raise ShadowBundleError(f"artifact manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_hash = canonical_hash({
            "run": manifest.get("run"),
            "artifacts": (manifest.get("run") or {}).get("artifacts", []),
        })
    except Exception as exc:
        raise ShadowBundleError(f"artifact manifest unreadable: {manifest_path}") from exc
    if str(bundle.get("artifact_manifest_hash")) != str(manifest_hash):
        raise ShadowBundleError("artifact manifest hash mismatch")

    # Verify the manifest's own lineage, not just the one hash copied into the
    # bundle.  This catches a report/ledger being replaced after packaging.
    run = manifest.get("run") if isinstance(manifest, dict) else None
    if not isinstance(run, dict):
        raise ShadowBundleError("artifact manifest run missing")
    for key in ("run_id", "candidate_id", "candidate_version", "blueprint_hash"):
        if run.get(key) != bundle.get(key):
            raise ShadowBundleError(f"bundle/run identity mismatch: {key}")
    if run.get("parameter_hash") != canonical_hash(bundle.get("strategy_parameters") or {}):
        raise ShadowBundleError("bundle/run parameter hash mismatch")
    if manifest.get("execution_profile") != bundle.get("execution_profile"):
        raise ShadowBundleError("bundle/manifest execution profile mismatch")
    recorded_profile_hash = run.get("execution_profile_hash")
    if recorded_profile_hash is not None:
        if not isinstance(recorded_profile_hash, str) or recorded_profile_hash != canonical_hash(
            bundle.get("execution_profile") or {}
        ):
            raise ShadowBundleError("bundle/run execution profile hash mismatch")
    recorded_run_hash = run.get("run_hash")
    if recorded_run_hash:
        run_without_hash = {key: value for key, value in run.items() if key != "run_hash"}
        if str(recorded_run_hash) != canonical_hash(run_without_hash):
            raise ShadowBundleError("research run hash mismatch")
    if manifest.get("manifest_hash"):
        expected_manifest_hash = canonical_hash({
            "run": run,
            "execution_profile": manifest.get("execution_profile"),
        })
        if str(manifest.get("manifest_hash")) != expected_manifest_hash:
            raise ShadowBundleError("artifact manifest self-hash mismatch")

    # A bundle is immutable only when every copied artifact is still the byte
    # sequence that was hashed at packaging time.  Prefer the immutable copy
    # in the run directory; fall back to the explicit path for older bundles.
    immutable_artifacts = manifest.get("immutable_artifacts")
    registered_artifacts = run.get("artifacts")
    if not isinstance(immutable_artifacts, list) or not immutable_artifacts:
        raise ShadowBundleError("immutable artifact list missing")
    if not isinstance(registered_artifacts, list) or not registered_artifacts:
        raise ShadowBundleError("registered artifact list missing")
    for label, records in (("immutable", immutable_artifacts), ("registered", registered_artifacts)):
        if any(not isinstance(record, dict) for record in records):
            raise ShadowBundleError(f"{label} artifact records must be objects")
        for record in records:
            if (
                not isinstance(record.get("kind"), str)
                or not record.get("kind")
                or not isinstance(record.get("sha256"), str)
                or len(record["sha256"]) != 64
                or any(character not in "0123456789abcdef" for character in record["sha256"].lower())
                or type(record.get("byte_size")) is not int
                or record["byte_size"] < 0
            ):
                raise ShadowBundleError(f"{label} artifact record has invalid hash/size")
    from collections import Counter
    def signatures(records):
        return Counter((r.get("kind"), r.get("sha256"), r.get("byte_size")) for r in records)
    if signatures(immutable_artifacts) != signatures(registered_artifacts):
        raise ShadowBundleError("immutable artifacts differ from registered run")
    run_directory = bundle_path.parent
    immutable_directory = run_directory / "artifacts"
    _reject_reparse_components(run_directory, root_path)
    _reject_reparse_components(immutable_directory, root_path)
    declared_immutable_directory = manifest.get("immutable_artifact_dir")
    if declared_immutable_directory:
        resolved_declared_directory = _resolve_relocated_path(
            str(declared_immutable_directory), anchor=bundle_path, root=root_path
        ).resolve()
        if resolved_declared_directory != immutable_directory.resolve():
            raise ShadowBundleError("immutable artifact directory is not bound to its run")
    resolved_immutable_directory = immutable_directory.resolve()
    for record in immutable_artifacts:
        if not isinstance(record.get("path"), str) or not record["path"]:
            raise ShadowBundleError("immutable artifact record incomplete")
        artifact_path = _resolve_relocated_path(
            str(record["path"]), anchor=bundle_path, root=root_path
        )
        if not artifact_path.exists() and manifest.get("immutable_artifact_dir"):
            artifact_path = immutable_directory / Path(str(record["path"])).name
        resolved_artifact_path = artifact_path.resolve()
        if resolved_artifact_path.parent != resolved_immutable_directory:
            raise ShadowBundleError(
                f"immutable artifact path escapes its run: {record.get('path')}"
            )
        _reject_reparse_components(artifact_path, root_path)
        if not artifact_path.exists() or not artifact_path.is_file():
            raise ShadowBundleError(f"immutable artifact missing: {record.get('path')}")
        if sha256_file(artifact_path) != str(record["sha256"]):
            raise ShadowBundleError(f"immutable artifact hash mismatch: {record.get('path')}")
        expected_size = record.get("byte_size")
        if expected_size is not None and int(artifact_path.stat().st_size) != int(expected_size):
            raise ShadowBundleError(f"immutable artifact size mismatch: {record.get('path')}")
    return run


def _verify_validation_snapshot(
    bundle_path: Path,
    bundle: dict[str, Any],
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    root_path = Path(root).resolve() if root is not None else ROOT.resolve()
    snapshot_path = bundle_path.parent / "validation_snapshot.json"
    _reject_reparse_components(snapshot_path, root_path)
    if not snapshot_path.exists():
        raise ShadowBundleError(f"validation snapshot missing: {snapshot_path}")
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ShadowBundleError(f"validation snapshot unreadable: {snapshot_path}") from exc
    if not isinstance(snapshot, dict):
        raise ShadowBundleError("validation snapshot must be a JSON object")

    expected_outer_hash = canonical_hash(snapshot)
    if str(bundle.get("validation_snapshot_hash") or "") != expected_outer_hash:
        raise ShadowBundleError("validation snapshot hash mismatch")
    snapshot_without_hash = {
        key: value for key, value in snapshot.items() if key != "snapshot_hash"
    }
    if snapshot.get("snapshot_hash") != canonical_hash(snapshot_without_hash):
        raise ShadowBundleError("validation snapshot self-hash mismatch")

    profile = bundle.get("execution_profile") or {}
    identity = {
        "run_id": bundle.get("run_id"),
        "candidate_id": bundle.get("candidate_id"),
        "candidate_version": bundle.get("candidate_version"),
        "execution_profile_id": profile.get("profile_id"),
        "validation_status": bundle.get("validation_status"),
        "live_eligibility": bundle.get("live_eligibility"),
        "scope": bundle.get("research_scope"),
        "scenario": bundle.get("research_scenario_id"),
        "engine": bundle.get("research_engine"),
    }
    for key, expected in identity.items():
        if key not in snapshot or snapshot[key] != expected:
            raise ShadowBundleError(f"validation snapshot identity mismatch: {key}")

    expected_observation_allowed = bundle.get("status") in {
        "SHADOW_OBSERVATION_ALLOWED",
        "SHADOW_RUNNING",
    }
    if snapshot.get("shadow_observation_allowed") is not expected_observation_allowed:
        raise ShadowBundleError("validation snapshot observation permission mismatch")
    gates = snapshot.get("gates")
    if not isinstance(gates, dict):
        raise ShadowBundleError("validation snapshot gates missing or invalid")
    if expected_observation_allowed:
        for key in ("contract_pass", "safety_pass"):
            gate = gates.get(key)
            if not isinstance(gate, dict) or gate.get("status") != "PASS":
                raise ShadowBundleError(f"validation snapshot {key} is not an explicit PASS")
        # pipeline_status is a producer stage label, not a quality grade.
        # A PASS ValidationSnapshot serializes it as RESEARCH_PRODUCED.
        if snapshot.get("validation_status") != "PASS" or snapshot.get("pipeline_status") != "RESEARCH_PRODUCED":
            raise ShadowBundleError("validation snapshot research status is not PASS")
        for key in sorted(REQUIRED_RESEARCH_GATES):
            gate = gates.get(key)
            if not isinstance(gate, dict) or gate.get("status") != "PASS":
                raise ShadowBundleError(f"validation snapshot {key} is not an explicit PASS")
        for key, gate in gates.items():
            if not isinstance(gate, dict) or gate.get("status") != "PASS":
                raise ShadowBundleError(f"validation snapshot {key} is not an explicit PASS")
    return snapshot


def _verify_bundle_hash(payload: dict[str, Any]) -> None:
    recorded = payload.get("bundle_hash")
    if not recorded:
        raise ShadowBundleError("bundle hash missing")
    unsigned = {key: value for key, value in payload.items() if key != "bundle_hash"}
    if str(recorded) != canonical_hash(unsigned):
        raise ShadowBundleError("shadow bundle hash mismatch")


def _finite_number(
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> bool:
    # JSON numbers are part of the runtime contract.  Coercing strings or
    # booleans here would let ambiguous payloads (for example ``"1"`` or
    # ``true``) pass a safety gate while different consumers interpret them
    # differently.
    if type(value) not in {int, float}:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(number):
        return False
    if minimum is not None and number < minimum:
        return False
    if maximum is not None and number > maximum:
        return False
    return True


def _integer_number(value: Any, *, minimum: int = 0) -> bool:
    if not _finite_number(value, minimum=float(minimum)):
        return False
    return float(value).is_integer()


def load_shadow_bundle(
    path: str | Path,
    *,
    require_unfrozen: bool = True,
    verify_manifest: bool = True,
    root: str | Path | None = None,
) -> dict[str, Any]:
    if require_unfrozen:
        assert_shadow_unfrozen()
    root_path = Path(root).resolve() if root is not None else ROOT.resolve()
    item = Path(path)
    if not item.is_absolute():
        item = root_path / item
    # ``latest_shadow_bundle.json`` is an atomic pointer, not a bundle. Keep
    # the resolution here as well as in the supervisor so every caller gets
    # the same immutable artifact and lineage checks.
    try:
        pointer = json.loads(item.read_text(encoding="utf-8"))
    except Exception:
        pointer = None
    if isinstance(pointer, dict) and pointer.get("bundle_path") and not pointer.get("schema_version"):
        target = Path(str(pointer["bundle_path"]))
        item = target if target.is_absolute() else root_path / target
        if verify_manifest:
            _reject_reparse_components(item, root_path)
        item = item.resolve()
        if not item.is_relative_to(root_path):
            raise ShadowBundleError("shadow bundle pointer escapes project root")
    if verify_manifest:
        _reject_reparse_components(item, root_path)
        item = item.resolve()
        if not item.is_relative_to(root_path):
            raise ShadowBundleError("shadow bundle path escapes project root")
    if (item.parent / "INVALIDATED.json").exists():
        raise ShadowBundleError(f"shadow bundle evidence invalidated: {item.parent}")
    try:
        payload = json.loads(item.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ShadowBundleError(f"shadow bundle unreadable: {item}") from exc
    if not isinstance(payload, dict):
        raise ShadowBundleError("shadow bundle must be a JSON object")
    # The bundle's own content hash is mandatory for every load.  The
    # ``verify_manifest`` flag only controls the additional artifact-file
    # checks; validation permission/identity is never optional.
    _verify_bundle_hash(payload)
    errors = []
    for key in (
        "bundle_id",
        "run_id",
        "candidate_id",
        "candidate_version",
        "blueprint_hash",
        "artifact_manifest_hash",
        "execution_profile",
        "symbols",
        "sleeve",
        "component",
        "side",
        "timeframe",
        "parity_scenario_id",
        "validation_status",
    ):
        if not payload.get(key):
            errors.append(f"{key}_missing")
    if payload.get("live_execution_enabled") is True:
        errors.append("live_execution_enabled_true")
    if payload.get("live_eligibility") != "LIVE_INELIGIBLE":
        errors.append("live_eligibility_not_blocked")
    if payload.get("research_scope") not in {None, "registered", "full", "recent_270d", "recent_180d", "recent_120d", "holdout"}:
        errors.append("research_scope_invalid")
    profile = payload.get("execution_profile") or {}
    if isinstance(profile, dict) and profile.get("schema_version") == "registered_native_diagnostic_profile_v1":
        raise ShadowBundleError("native diagnostic profile cannot be consumed by runtime")
    symbols = payload.get("symbols")
    if (
        not isinstance(symbols, list)
        or not symbols
        or any(not isinstance(symbol, str) or not symbol.strip() for symbol in symbols)
        or len(set(symbols)) != len(symbols)
    ):
        errors.append("symbols_invalid")
    if payload.get("side") not in {"LONG", "SHORT", "MIXED"}:
        errors.append("side_invalid")
    if payload.get("side") == "MIXED":
        from research.execution.rule_release import validate_portfolio_binding
        try:
            if profile.get("schema_version") != "registered_rule_execution_profile_v2":
                raise ValueError("mixed runtime requires v2 registered shared-wallet profile")
            parameters = payload.get("strategy_parameters") or {}
            validate_portfolio_binding(parameters.get("rule_portfolio"),symbols)
            if parameters.get("execution_contract", {}).get("side") != "MIXED":
                raise ValueError("mixed bundle differs from registered execution direction")
        except (ValueError,TypeError,KeyError) as exc:
            errors.append("mixed_portfolio_invalid:"+str(exc))
    bundle_timeframe = payload.get("timeframe")
    if not isinstance(bundle_timeframe, str) or bundle_timeframe.lower().strip() not in {"1h", "5m"}:
        errors.append("timeframe_unsupported")
    if not isinstance(profile, dict):
        errors.append("execution_profile_invalid")
        profile = {}
    if profile.get("schema_version") in {"registered_rule_execution_profile_v1", "registered_rule_execution_profile_v2"}:
        from research.execution.economic_backtrader import validate_profile
        try:
            validate_profile(profile)
            if (payload.get("strategy_parameters") or {}).get("economic_profile") != profile:
                errors.append("rule_registered_financial_profile_mismatch")
        except (ValueError, TypeError, KeyError) as exc:
            errors.append("rule_financial_profile_invalid:" + str(exc))
    profile_hash = profile.get("profile_hash")
    profile_without_hash = {key: value for key, value in profile.items() if key != "profile_hash"}
    if not isinstance(profile_hash, str) or profile_hash != canonical_hash(profile_without_hash):
        errors.append("execution_profile_hash_invalid")
    for key in ("profile_id", "timeframe", "horizon_bars", "entry_rule", "exit_index_rule", "pnl_units"):
        if not profile.get(key):
            errors.append(f"execution_profile_{key}_missing")
    if str(profile.get("timeframe", "")).lower().strip() not in {"1h", "5m"}:
        errors.append("execution_profile_timeframe_unsupported")
    # Delayed pending state requires an explicit version shared with the
    # broker; legacy bundles must not silently acquire new entry semantics.
    if not _integer_number(profile.get("entry_latency_bars", 0), minimum=0):
        errors.append("execution_profile_entry_latency_invalid")
    else:
        from .entry_schedule import validate_schedule
        try:
            validate_schedule(profile, payload.get("strategy_parameters") or {})
        except ValueError as exc:
            errors.append(str(exc))
    if not _integer_number(profile.get("horizon_bars"), minimum=1):
        errors.append("execution_profile_horizon_bars_invalid")
    if not _finite_number(profile.get("leverage", 1.0), minimum=0.000001, maximum=20.0):
        errors.append("execution_profile_leverage_invalid")
    for numeric_key in ("fee_bps_per_side", "slippage_bps_per_side", "stress_bps"):
        if not _finite_number(profile.get(numeric_key, 0.0), minimum=0.0, maximum=10000.0):
            errors.append(f"execution_profile_{numeric_key}_invalid")
    required_context = payload.get("required_context", [])
    if (
        not isinstance(required_context, list)
        or any(not isinstance(value, str) or not value.strip() for value in required_context)
        or len(set(required_context)) != len(required_context)
    ):
        errors.append("required_context_invalid")
    # A leveraged observation must have a protective exit before it can be
    # consumed by the runtime.  A fixed-time-only 10x report is still useful
    # as research evidence, but allowing it into paper lifecycle would make a
    # large adverse excursion look like an ordinary wallet drawdown.
    strategy_parameters = payload.get("strategy_parameters")
    if not isinstance(strategy_parameters, dict):
        errors.append("strategy_parameters_invalid")
        strategy_parameters = {}
    exit_policy = strategy_parameters.get("exit_policy") or {}
    risk_policy = strategy_parameters.get("risk_policy") or {}
    execution_policy = strategy_parameters.get("execution_policy") or {}
    try:
        profile_leverage = float(profile.get("leverage", 1.0))
        if profile_leverage > 1.0 and str(exit_policy.get("stop_policy", "none")).lower() in {"none", "", "null"}:
            errors.append("leveraged_shadow_requires_protective_stop")
        if profile_leverage > 1.0 and risk_policy.get("risk_sizing") is not True:
            errors.append("leveraged_shadow_requires_risk_sizing")
    except (TypeError, ValueError):
        errors.append("execution_profile_leverage_invalid")
    for integer_key in ("max_horizon_bars", "time_stop_bars"):
        if not _integer_number(exit_policy.get(integer_key), minimum=1):
            errors.append(f"exit_policy_{integer_key}_invalid")
    stop_numeric_fields = [("target_rr", 0.0, None)]
    fixed_bps_stop = str(exit_policy.get("stop_policy", "")).lower() in {"protective_fixed_bps", "fixed_bps"}
    if str(exit_policy.get("stop_policy", "")).lower() not in {"structural_plus_time", "structural_time", "structural", "protective_fixed_bps", "fixed_bps"}:
        stop_numeric_fields.insert(0, ("stop_atr_mult", 0.000001, None))
    if fixed_bps_stop:
        stop_numeric_fields.insert(0, ("stop_bps", 0.000001, 10000.0))
    for numeric_key, minimum, maximum in stop_numeric_fields:
        if not _finite_number(exit_policy.get(numeric_key), minimum=minimum, maximum=maximum):
            errors.append(f"exit_policy_{numeric_key}_invalid")
    for numeric_key in ("break_even_rr", "trailing_activation_rr", "trailing_atr_mult"):
        value = exit_policy.get(numeric_key)
        if value is not None and not _finite_number(value, minimum=0.000001):
            errors.append(f"exit_policy_{numeric_key}_invalid")
    # Structural-plus-time exits are executable state machines, not free-form
    # metadata.  Validate the complete contract at bundle load so a runtime
    # cannot silently fall back to a fixed/max-time exit.
    stop_policy = str(exit_policy.get("stop_policy", "")).lower()
    if stop_policy in {"structural_plus_time", "structural_time", "structural"}:
        structural_level = str(exit_policy.get("structural_level", "")).lower()
        if structural_level not in {"low", "prev_low", "low20_prev", "low48_prev", "low50_prev", "low96_prev"}:
            errors.append("exit_policy_structural_level_invalid")
        if not _finite_number(exit_policy.get("structural_buffer_atr"), minimum=0.0):
            errors.append("exit_policy_structural_buffer_atr_invalid")
        if str(exit_policy.get("structural_trigger", "")).lower() not in {"intrabar", "close1", "close2"}:
            errors.append("exit_policy_structural_trigger_invalid")
        if not _integer_number(exit_policy.get("structural_activation_bars", 0), minimum=0):
            errors.append("exit_policy_structural_activation_bars_invalid")
        if not _integer_number(exit_policy.get("time_arm_bars"), minimum=1):
            errors.append("exit_policy_time_arm_bars_invalid")
        if not _integer_number(exit_policy.get("time_persistence_bars"), minimum=1):
            errors.append("exit_policy_time_persistence_bars_invalid")
        confirmation_mode = str(exit_policy.get("time_confirmation_mode", "checkpoint")).lower()
        if confirmation_mode not in {"checkpoint", "rolling"}:
            errors.append("exit_policy_time_confirmation_mode_invalid")
        if confirmation_mode == "checkpoint" and not _integer_number(exit_policy.get("time_confirm_bars"), minimum=1):
            errors.append("exit_policy_time_confirm_bars_invalid")
        if str(exit_policy.get("time_mode", "")).lower() not in {"flow_neg", "ema_flow_neg", "ema_and_flow"}:
            errors.append("exit_policy_time_mode_invalid")
        if not _finite_number(exit_policy.get("time_arm_threshold_bps"), minimum=-100000.0, maximum=100000.0):
            errors.append("exit_policy_time_arm_threshold_invalid")
        if not _finite_number(exit_policy.get("time_confirm_threshold_bps"), minimum=-100000.0, maximum=100000.0):
            errors.append("exit_policy_time_confirm_threshold_invalid")
    for numeric_key, minimum, maximum in (
        ("leverage", 0.000001, 20.0),
        ("max_loss_pct", 0.0, 100.0),
        ("max_symbol_exposure", 0.0, 1.5),
        ("max_sleeve_exposure", 0.0, 1.5),
    ):
        if not _finite_number(risk_policy.get(numeric_key), minimum=minimum, maximum=maximum):
            errors.append(f"risk_policy_{numeric_key}_invalid")
    if "risk_sizing" in risk_policy and not isinstance(risk_policy.get("risk_sizing"), bool):
        errors.append("risk_policy_risk_sizing_invalid")
    # A leveraged, risk-sized bundle must carry an explicit wallet budget.
    # The active profile caps this at 5%; accepting a missing or 10% value
    # would make the runtime fall back to an unrelated global setting.
    if bool(risk_policy.get("risk_sizing")) and profile_leverage > 1.0:
        if not str(risk_policy.get("profile_id", "")).strip():
            errors.append("risk_policy_profile_id_missing")
        try:
            if abs(float(risk_policy.get("leverage")) - profile_leverage) > 1e-9:
                errors.append("risk_policy_leverage_profile_mismatch")
        except (TypeError, ValueError):
            errors.append("risk_policy_leverage_invalid")
        if not _finite_number(risk_policy.get("risk_budget_pct"), minimum=0.000001, maximum=0.05):
            errors.append("risk_policy_risk_budget_pct_invalid")
        else:
            try:
                declared_loss = risk_policy.get("max_loss_pct")
                expected_loss = float(risk_policy["risk_budget_pct"]) * 100.0
                if declared_loss is not None and (
                    not _finite_number(declared_loss, minimum=0.0, maximum=100.0)
                    or abs(float(declared_loss) - expected_loss) > 1e-9
                ):
                    errors.append("risk_policy_max_loss_budget_mismatch")
            except (TypeError, ValueError):
                errors.append("risk_policy_max_loss_budget_mismatch")
    for numeric_key in ("fee_bps_per_side", "slippage_bps_per_side"):
        if not _finite_number(execution_policy.get(numeric_key), minimum=0.0, maximum=10000.0):
            errors.append(f"execution_policy_{numeric_key}_invalid")
    if execution_policy.get("live_execution_enabled") is not False:
        errors.append("execution_policy_live_execution_enabled_invalid")
    policy_check = strategy_policy_completeness(strategy_parameters)
    if not policy_check["complete"]:
        errors.extend(f"strategy_policy_{field}" for field in policy_check["missing_fields"])
    if payload.get("live_execution_enabled") is not False:
        errors.append("live_execution_flag_missing_or_true")
    if payload.get("status") not in {"SHADOW_OBSERVATION_ALLOWED", "SHADOW_RUNNING", "SHADOW_PAUSED", "SHADOW_EXPIRED"}:
        errors.append("shadow_status_invalid")
    if payload.get("timeframe") and profile.get("timeframe") and str(payload["timeframe"]).lower() != str(profile["timeframe"]).lower():
        errors.append("timeframe_profile_mismatch")
    component_horizon = _component_horizon(payload.get("component") or payload.get("paper_component"))
    if component_horizon is not None:
        try:
            profile_horizon = int(profile.get("horizon_bars"))
        except (TypeError, ValueError):
            profile_horizon = None
        if profile_horizon != component_horizon:
            errors.append("component_profile_horizon_mismatch")
    expires_at = payload.get("expires_at")
    if expires_at:
        try:
            expiry = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            if expiry <= datetime.now(timezone.utc):
                errors.append("shadow_bundle_expired")
        except ValueError:
            errors.append("expires_at_invalid")
    if errors:
        raise ShadowBundleError("invalid shadow bundle: " + ",".join(errors))
    run_payload = None
    if verify_manifest:
        run_payload = _verify_artifact_manifest(item, payload, root=root_path)
    # A caller may skip the expensive copied-artifact walk for a diagnostic
    # read, but it may not bypass the validation snapshot.  That snapshot is
    # the signed decision about observation permission and candidate identity.
    snapshot_payload = _verify_validation_snapshot(item, payload, root=root_path)
    observation_allowed = payload.get("status") in {
        "SHADOW_OBSERVATION_ALLOWED",
        "SHADOW_RUNNING",
    }
    if observation_allowed and not verify_manifest:
        raise ShadowBundleError("shadow observation requires immutable artifact manifest verification")
    if run_payload is not None:
        run_gates = run_payload.get("governance_gates")
        snapshot_gates = snapshot_payload.get("gates")
        if run_gates is not None:
            if not isinstance(run_gates, dict):
                raise ShadowBundleError("research run governance gates are invalid")
            if not isinstance(snapshot_gates, dict):
                raise ShadowBundleError("validation snapshot gates missing or invalid")
            for key, evidence in run_gates.items():
                if snapshot_gates.get(key) != evidence:
                    raise ShadowBundleError(
                        f"validation snapshot differs from immutable run gate: {key}"
                    )
        if observation_allowed:
            if not isinstance(run_gates, dict):
                raise ShadowBundleError("shadow observation requires immutable research run gates")
            required_run_gates = REQUIRED_RESEARCH_GATES | {
                "protocol_v2",
                "canonical_decision_trace",
            }
            for key in sorted(required_run_gates | set(run_gates)):
                evidence = run_gates.get(key)
                if not isinstance(evidence, dict) or evidence.get("status") != "PASS":
                    raise ShadowBundleError(
                        f"immutable research run gate {key} is not an explicit PASS"
                    )
    if verify_manifest:
        try:
            manifest_payload = json.loads((item.parent / "artifact_manifest.json").read_text(encoding="utf-8"))
            run_payload = manifest_payload.get("run") if isinstance(manifest_payload, dict) else {}
            provenance_aliases = (
                "code_version",
                "input_data_snapshot_id",
                "feature_snapshot_id",
                "signal_start",
                "signal_end",
            )
            run_payload = run_payload or {}
            # v1 manifests used the shorter dataclass names.  Treat those as
            # equivalent only when the underlying artifact/time-range proof
            # is present; new runs emit both names.
            aliases = {
                "code_version": run_payload.get("code_revision"),
                "input_data_snapshot_id": run_payload.get("data_snapshot_id"),
                "feature_snapshot_id": run_payload.get("context_snapshot_id"),
            }
            ranges = [
                bounds
                for artifact in (run_payload.get("artifacts") or [])
                for bounds in (artifact.get("time_range") or {}).values()
                if isinstance(bounds, dict)
            ]
            aliases["signal_start"] = run_payload.get("signal_start") or min(
                (str(item["min"]) for item in ranges if item.get("min")),
                default=None,
            )
            aliases["signal_end"] = run_payload.get("signal_end") or max(
                (str(item["max"]) for item in ranges if item.get("max")),
                default=None,
            )
            missing_provenance = [
                key for key in provenance_aliases
                if not (run_payload.get(key) or aliases.get(key))
            ]
            if missing_provenance:
                payload.setdefault("lineage_warnings", []).append(
                    "research_provenance_missing:" + ",".join(missing_provenance)
                )
        except Exception as exc:
            payload.setdefault("lineage_warnings", []).append(
                f"research_provenance_unreadable:{type(exc).__name__}"
            )
    # Candidate IDs are historical registry handles.  The component/profile
    # is the executable truth, but expose a warning when an old ID suffix was
    # not renamed during a contract repair so dashboard/parity consumers never
    # silently infer the wrong holding horizon.
    profile_horizon = int(profile.get("horizon_bars"))
    id_horizon = _candidate_horizon(payload.get("candidate_id"))
    if id_horizon is not None and id_horizon != profile_horizon:
        repair = payload.get("contract_repair") or {}
        if int(repair.get("horizon_bars", -1)) == profile_horizon:
            payload["lineage_horizon_alias"] = {
                "registry_label_bars": id_horizon,
                "execution_profile_bars": profile_horizon,
                "source": "explicit_contract_repair",
            }
        else:
            payload.setdefault("lineage_warnings", []).append(
                f"candidate_id_horizon_label_{id_horizon}_differs_from_execution_horizon_{profile_horizon}"
            )
    payload["execution_horizon_bars"] = profile_horizon
    payload["_source_path"] = str(item)
    return payload
