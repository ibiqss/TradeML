"""Move non-current report exports out of the active dashboard surface.

The immutable ``analysis/runs`` tree and explicit registry evidence remain the
source of truth.  This utility only moves compatibility exports from
``analysis/reports`` into a dated, reversible archive; it never deletes data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "analysis" / "reports"


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _active_names() -> set[str]:
    keep = {"README.md", "INDEX.md"}
    # A small compatibility set is still imported by legacy audit modules and
    # their regression tests.  They are not candidate-selection inputs; the
    # active dashboard ignores them, but removing them would make the project
    # test suite non-reproducible.
    keep.update({
        "regime_portfolio_execution_trades.parquet",
        "high_return_live_readiness_2026_report.json",
        "leveraged_rotation_2026_report.json",
        "leveraged_rotation_2026_ledger.parquet",
        "leveraged_rotation_risk_hardening_report.json",
        "leveraged_rotation_risk_hardening_ledger.parquet",
        "sideways_absorption_5m_execution_lab_report.json",
        "short_strategy_inventory_report.json",
        "short_strategy_inventory_trades.parquet",
        "pure_long_multisource_stack_20260704_report.json",
        "sideways_absorption_5m_shadow_readiness.json",
        "sideways_absorption_5m_independent_backtests.json",
        "high_return_portfolio_gate_2026_report.json",
        "high_return_portfolio_gate_2026_ledger.parquet",
        "live_risk_candidate_2026_report.json",
    })
    index = REPORTS / "INDEX.md"
    if index.exists():
        for token in index.read_text(encoding="utf-8", errors="replace").split("`"):
            if token and "/" not in token and token.lower().endswith((".json", ".md", ".parquet")):
                keep.add(token)

    # Current data-health exports are intentionally visible next to the
    # runtime reports; old similarly named refresh reports are archived.
    keep.add("live_research_context_audit_2026_report.json")
    keep.add("open_interest_backfill_30d_5m_report.json")
    for path in REPORTS.iterdir():
        name = path.name
        if name.endswith("_refresh_30d_20260815_report.json"):
            keep.add(name)
        if name.endswith("_refresh_7d_5m_20260815_report.json"):
            keep.add(name)

    registry = _read_json(REPORTS / "shadow_paper_candidate_registry.json")
    for candidate in registry.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        evidence = candidate.get("evidence_bundle") or {}
        files = evidence.get("files", []) if isinstance(evidence, dict) else []
        for item in files:
            raw = str(item).replace("\\", "/")
            if raw.startswith("analysis/reports/"):
                keep.add(Path(raw).name)

    # The post-research strategy surface is a separate, explicit catalog while
    # the legacy shadow registry is intentionally empty during the freeze.
    # Preserve every report it names so archiving compatibility exports cannot
    # silently break the five-strategy table or its evidence links.
    catalog = _read_json(REPORTS / "strategy_surface_20260903.json")
    keep.add("strategy_surface_20260903.json")
    keep.add("ACTIVE_STRATEGIES.md")
    for item in [catalog.get("independent_backtest_audit")]:
        raw = str(item or "").replace("\\", "/")
        if raw.startswith("analysis/reports/"):
            keep.add(Path(raw).name)
    for strategy in catalog.get("strategies", []):
        if not isinstance(strategy, dict):
            continue
        for item in strategy.get("source_artifacts", []):
            raw = str(item).replace("\\", "/")
            if raw.startswith("analysis/reports/"):
                keep.add(Path(raw).name)
    return keep


def archive(*, archive_dir: Path, dry_run: bool = False) -> dict:
    keep = _active_names()
    candidates = sorted(
        path for path in REPORTS.iterdir()
        if path.is_file() and path.name not in keep
    )
    moved: list[dict] = []
    if not dry_run:
        archive_dir.mkdir(parents=True, exist_ok=True)
    previous_manifest = _read_json(archive_dir / "manifest.json") if not dry_run else {}
    previous_moved = [
        item for item in previous_manifest.get("moved", [])
        if isinstance(item, dict) and item.get("target")
    ]
    skipped: list[dict] = []
    for source in candidates:
        target = archive_dir / source.name
        if target.exists():
            target = archive_dir / f"{source.stem}_{hashlib.sha1(str(source).encode()).hexdigest()[:8]}{source.suffix}"
        item = {"source": source.relative_to(ROOT).as_posix(), "target": target.relative_to(ROOT).as_posix()}
        if not dry_run:
            try:
                shutil.move(str(source), str(target))
            except OSError as exc:
                # A report can be open in an editor or being written by a
                # running research process.  Do not abort after a partial
                # archive: leave it in place, record the reason, and finish
                # every other reversible move.
                skipped.append({**item, "error": f"{type(exc).__name__}: {exc}"})
                continue
        moved.append(item)
    # A previous run may have been interrupted after moving files but before
    # writing its manifest.  Reconstruct those already-present archive files so
    # the final manifest describes the complete archive, not only the resumed
    # pass.  The explicit flag keeps reconstructed source paths auditable.
    combined_moved = list(previous_moved)
    known_targets = {str(item["target"]) for item in combined_moved}
    for item in moved:
        if item["target"] not in known_targets:
            combined_moved.append(item)
            known_targets.add(item["target"])
    reconstructed: list[dict] = []
    if not dry_run:
        ignored = {"manifest.json", "README.md", "ARCHIVE_COVERAGE.json"}
        for path in archive_dir.rglob("*"):
            if not path.is_file() or path.name in ignored:
                continue
            target_rel = path.relative_to(ROOT).as_posix()
            if target_rel in known_targets:
                continue
            if "generated_regime_completion" in path.parts:
                idx = path.parts.index("generated_regime_completion")
                source_rel = Path("analysis", "generated", "regime_completion", *path.parts[idx + 1:]).as_posix()
            else:
                source_rel = Path("analysis", "reports", path.name).as_posix()
            item = {"source": source_rel, "target": target_rel, "reconstructed": True}
            reconstructed.append(item)
            combined_moved.append(item)
            known_targets.add(target_rel)
    manifest = {
        "schema_version": "legacy_report_archive_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "analysis/reports",
        "archive": archive_dir.relative_to(ROOT).as_posix(),
        "kept_active": sorted(keep),
        "moved": combined_moved,
        "reconstructed_existing": reconstructed,
        "skipped": skipped,
        "dry_run": bool(dry_run),
    }
    if not dry_run:
        (archive_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", default="archive/legacy_reports_20260815")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    archive_dir = Path(args.archive_dir)
    if not archive_dir.is_absolute():
        archive_dir = ROOT / archive_dir
    result = archive(archive_dir=archive_dir, dry_run=args.dry_run)
    print(f"kept={len(result['kept_active'])} moved={len(result['moved'])} dry_run={args.dry_run}")
    if args.dry_run:
        for item in result["moved"][:20]:
            print(f"  {item['source']} -> {item['target']}")


if __name__ == "__main__":
    main()
