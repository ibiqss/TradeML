"""Reconcile the reviewed four-sleeve registry with executable bundle profiles.

This is a migration tool, not a research runner.  It never changes a source
run in place: each repaired bundle is copied to a new immutable run directory,
its component key is aligned with the already-selected execution-profile
horizon, and the pre-migration registry is snapshotted under ``archive/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash, write_json_atomic


REGISTRY = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
ARCHIVE = ROOT / "archive" / "shadow_registry_reconciliation_20260815"

TARGET_COMPONENTS = {
    "SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16": "sideways_long::sell_sweep_delay2::1h::h12",
    "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576": "high_vol_short::sweep_flow_soft::5m::h576",
    "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120": "high_vol_long::impulse_pullback_reclaim::5m::h120",
    "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48": "sideways_short::upper_failed_auction_flow_confirm::1h::h24",
}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _replace_prefix(value: str, source_run: str, target_run: str) -> str:
    prefix = f"analysis/runs/{source_run}/"
    return value.replace(prefix, f"analysis/runs/{target_run}/")


def _repair_one(candidate: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
    candidate_id = str(candidate["candidate_id"])
    expected_component = TARGET_COMPONENTS[candidate_id]
    source_bundle_path = ROOT / str(candidate["shadow_bundle"])
    source_bundle = _read(source_bundle_path)
    profile = source_bundle.get("execution_profile") or {}
    component_horizon = int(expected_component.rsplit("::h", 1)[1])
    profile_horizon = int(profile.get("horizon_bars"))
    if profile_horizon != component_horizon:
        raise ValueError(
            f"{candidate_id}: selected profile horizon {profile_horizon} does not match "
            f"reviewed component {expected_component} ({component_horizon})"
        )
    source_run = str(candidate["run_id"])
    target_run = f"{source_run}_component_horizon_repair_v1"
    source_dir = source_bundle_path.parent
    target_dir = ROOT / "analysis" / "runs" / target_run
    if target_dir.exists():
        existing = target_dir / "shadow_bundle.json"
        if not existing.exists() or _read(existing).get("contract_repair", {}).get("source_bundle") != _relative(source_bundle_path):
            raise FileExistsError(f"repair target exists with a different lineage: {target_dir}")
    elif not dry_run:
        shutil.copytree(source_dir, target_dir)

    repaired = copy.deepcopy(source_bundle)
    repaired["component"] = expected_component
    repaired["bundle_id"] = f"{source_bundle.get('bundle_id', 'shadow')}_component_horizon_repair_v1"
    repaired["contract_repair"] = {
        "schema_version": "shadow_bundle_contract_repair_v1",
        "source_bundle": _relative(source_bundle_path),
        "source_bundle_id": source_bundle.get("bundle_id"),
        "reason": "component suffix aligned with the selected immutable execution-profile horizon",
        "component": expected_component,
        "profile_id": profile.get("profile_id"),
        "horizon_bars": profile_horizon,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    repaired["bundle_hash"] = canonical_hash({key: value for key, value in repaired.items() if key != "bundle_hash"})

    updated = copy.deepcopy(candidate)
    updated["paper_component"] = expected_component
    updated["status"] = "SHADOW_OBSERVATION_ALLOWED"
    updated["migration_status"] = "RISK_CONTRACT_VALIDATED_CONTRACT_REPAIRED"
    updated.pop("status_reason", None)
    updated["contract_repair"] = repaired["contract_repair"]
    updated["shadow_bundle"] = _relative(target_dir / "shadow_bundle.json")
    evidence = updated.get("evidence_bundle")
    if isinstance(evidence, dict):
        evidence["path"] = _replace_prefix(str(evidence.get("path", "")), source_run, target_run)
        evidence["files"] = [
            _replace_prefix(str(path), source_run, target_run)
            for path in (evidence.get("files") or [])
        ]
    if not dry_run:
        write_json_atomic(target_dir / "shadow_bundle.json", repaired)
    return updated


def reconcile(*, dry_run: bool = False) -> dict[str, Any]:
    registry = _read(REGISTRY)
    candidates = registry.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("registry candidates missing")
    selected: list[dict[str, Any]] = []
    removed: list[str] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        candidate_id = str(candidate.get("candidate_id", ""))
        if candidate_id not in TARGET_COMPONENTS:
            removed.append(candidate_id or "<missing-id>")
            continue
        selected.append(_repair_one(candidate, dry_run=dry_run))
    if len(selected) != 4 or {str(item.get("sleeve")) for item in selected} != {"sideways_long", "high_vol_short", "high_vol_long", "sideways_short"}:
        raise ValueError("reconciled registry does not contain exactly one candidate per sleeve")
    output = copy.deepcopy(registry)
    output["candidates"] = selected
    output["registry_status"] = "FOUR_SLEEVE_CONTRACT_RECONCILED"
    output["updated_at"] = datetime.now(timezone.utc).isoformat()
    output["reconciliation"] = {
        "schema_version": "shadow_registry_reconciliation_v1",
        "selected_candidate_ids": [str(item["candidate_id"]) for item in selected],
        "removed_legacy_candidate_ids": removed,
        "source": "current 10x/risk-contract registry snapshot",
        "dry_run": dry_run,
    }
    if not dry_run:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        write_json_atomic(ARCHIVE / "shadow_paper_candidate_registry_pre_reconcile.json", registry)
        write_json_atomic(REGISTRY, output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = reconcile(dry_run=args.dry_run)
    print(json.dumps({
        "registry_status": output.get("registry_status"),
        "candidates": [item.get("candidate_id") for item in output.get("candidates", [])],
        "removed_legacy_candidate_ids": (output.get("reconciliation") or {}).get("removed_legacy_candidate_ids", []),
        "dry_run": args.dry_run,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
