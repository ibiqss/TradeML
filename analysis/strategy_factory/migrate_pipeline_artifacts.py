# -*- coding: utf-8 -*-
"""Read-only audit/migration report for legacy research artifacts.

It never overwrites reports or the shadow registry.  Only artifacts with an
explicit evidence bundle and enough identity fields are marked migratable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import describe_artifact, utc_now, write_json_atomic


def _declared_paths(candidate: dict[str, Any]) -> list[str]:
    values: list[Any] = []
    bundle = candidate.get("evidence_bundle")
    if isinstance(bundle, dict):
        for key in ("path", "manifest", "paths", "reports", "files"):
            value = bundle.get(key)
            values.extend(value if isinstance(value, list) else [value] if value else [])
    elif bundle:
        values.append(bundle)
    values.extend(candidate.get("evidence_files") or [])
    values.extend(candidate.get("evidence_reports") or [])
    result = []
    for value in values:
        if isinstance(value, dict):
            value = value.get("path") or value.get("source_path")
        if value:
            result.append(str(value).replace("\\", "/"))
    return sorted(set(result))


def build_migration_report(root: str | Path) -> dict[str, Any]:
    root_path = Path(root).resolve()
    registry_path = root_path / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception:
        registry = {}
    candidates = registry.get("candidates", []) if isinstance(registry, dict) else []
    rows = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        candidate_id = str(candidate.get("candidate_id") or "")
        declared_paths = _declared_paths(candidate)
        bundle = declared_paths[0] if declared_paths else ""
        required = ["candidate_id", "paper_component", "side", "timeframe", "status"]
        missing = [key for key in required if not candidate.get(key)]
        if not declared_paths:
            missing.append("evidence_bundle_or_files")
        evidence_path = root_path / bundle if bundle else None
        rows.append(
            {
                "candidate_id": candidate_id,
                "candidate_version": candidate.get("candidate_version"),
                "source_registry": "analysis/reports/shadow_paper_candidate_registry.json",
                "evidence_bundle": bundle or None,
                "declared_evidence": declared_paths,
                "evidence_exists": bool(evidence_path and evidence_path.exists()),
                "bundle_manifest": describe_artifact(root_path, evidence_path, kind="evidence_bundle").to_dict() if evidence_path and evidence_path.exists() else None,
                "status": "MIGRATABLE" if not missing and evidence_path and evidence_path.exists() else "LEGACY_UNRESOLVED",
                "missing_fields": missing,
            }
        )
    return {
        "schema_version": "pipeline_migration_report_v1",
        "generated_at": utc_now(),
        "source_registry": str(registry_path.relative_to(root_path).as_posix()),
        "selection_policy": "explicit_evidence_bundle_only_no_content_matching",
        "candidates": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit legacy research artifacts for v2 migration")
    parser.add_argument("--root", default=".")
    parser.add_argument("--save", default="analysis/reports/pipeline_migration_report.json")
    args = parser.parse_args()
    report = build_migration_report(args.root)
    target = Path(args.save)
    if not target.is_absolute():
        target = Path(args.root).resolve() / target
    write_json_atomic(target, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
