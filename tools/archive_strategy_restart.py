"""Archive the pre-reset directional strategy surface without deleting evidence.

The active registry is intentionally reset separately after this utility runs.
This command moves only strategy pointers, their explicitly declared evidence,
the repaired candidate run directories, and old directional blueprints. Raw
market data and durable runtime ledgers are never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
KEEP_BLUEPRINTS = {"fixed_maturity_basis_lock_btc.json"}
POINTER_FILES = (
    "analysis/reports/shadow_paper_candidate_registry.json",
    "analysis/reports/shadow_paper_four_sleeve_readiness.json",
    "analysis/reports/shadow_paper_runtime_readiness.json",
    "analysis/strategy_factory/research_direction.json",
)


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _registry_payload() -> dict:
    try:
        payload = json.loads(REGISTRY.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - operator-facing failure
        raise RuntimeError(f"active registry unreadable: {REGISTRY}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("active registry must be a JSON object")
    return payload


def _candidate_run_dirs(payload: dict) -> list[Path]:
    result: list[Path] = []
    for candidate in payload.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        refs: list[str] = []
        for key in ("shadow_bundle", "bundle_path"):
            if candidate.get(key):
                refs.append(str(candidate[key]))
        evidence = candidate.get("evidence_bundle")
        if isinstance(evidence, dict) and evidence.get("path"):
            refs.append(str(evidence["path"]))
        for raw in refs:
            path = Path(raw)
            if not path.is_absolute():
                path = ROOT / path
            # The bundle itself lives directly inside an immutable run folder.
            if path.exists() and _inside(path, ROOT / "analysis" / "runs"):
                result.append(path.parent)
    return sorted({item.resolve() for item in result})


def _candidate_evidence_files(payload: dict) -> list[Path]:
    result: list[Path] = []
    for candidate in payload.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        evidence = candidate.get("evidence_bundle")
        if not isinstance(evidence, dict):
            continue
        for raw in evidence.get("files", []):
            path = Path(str(raw))
            if not path.is_absolute():
                path = ROOT / path
            if path.exists() and path.is_file() and _inside(path, ROOT / "analysis" / "reports"):
                result.append(path.resolve())
    return sorted(set(result))


def _iter_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path.resolve())
        elif path.is_dir():
            files.extend(item.resolve() for item in path.rglob("*") if item.is_file())
    return sorted(set(files))


def archive(*, archive_dir: Path, dry_run: bool = False) -> dict:
    archive_dir = archive_dir.resolve()
    if not _inside(archive_dir, ROOT):
        raise ValueError("archive directory must stay inside the repository")
    payload = _registry_payload()

    file_sources = [ROOT / item for item in POINTER_FILES]
    file_sources.extend(_candidate_evidence_files(payload))
    blueprint_dir = ROOT / "analysis" / "strategy_factory" / "blueprints"
    file_sources.extend(
        path for path in blueprint_dir.glob("*.json")
        if path.name not in KEEP_BLUEPRINTS
    )
    run_dirs = _candidate_run_dirs(payload)

    # A run directory owns its evidence. Do not enqueue those files again as
    # standalone moves even when a registry evidence list mentions them.
    selected_files = [
        path for path in set(file_sources)
        if not any(_inside(path, run_dir) for run_dir in run_dirs)
    ]
    selected_paths = sorted(set(selected_files + run_dirs))
    for source in selected_paths:
        if not source.exists():
            raise FileNotFoundError(source)
        if _inside(source, archive_dir):
            raise ValueError(f"source is already inside archive: {source}")

    records: list[dict] = []
    for source in selected_paths:
        target = archive_dir / _relative(source)
        if source.is_file():
            records.append({
                "kind": "file",
                "source": _relative(source),
                "target": target.relative_to(ROOT).as_posix(),
                "sha256": _sha256(source),
                "byte_size": source.stat().st_size,
            })
        else:
            for item in _iter_files([source]):
                records.append({
                    "kind": "file_in_directory",
                    "source": _relative(item),
                    "target": (archive_dir / _relative(item)).relative_to(ROOT).as_posix(),
                    "sha256": _sha256(item),
                    "byte_size": item.stat().st_size,
                })

    manifest = {
        "schema_version": "strategy_restart_archive_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "archive": archive_dir.relative_to(ROOT).as_posix(),
        "source_registry_status": payload.get("registry_status"),
        "source_candidate_ids": [
            str(item.get("candidate_id"))
            for item in payload.get("candidates", [])
            if isinstance(item, dict) and item.get("candidate_id")
        ],
        "preserved_blueprints": sorted(KEEP_BLUEPRINTS),
        "moved_sources": sorted({_relative(item) for item in selected_paths}),
        "files": sorted(records, key=lambda item: item["source"]),
        "dry_run": bool(dry_run),
    }
    if not dry_run:
        archive_dir.mkdir(parents=True, exist_ok=True)
        for source in sorted(selected_paths, key=lambda item: len(item.parts), reverse=True):
            target = archive_dir / _relative(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(target)
            shutil.move(str(source), str(target))
        manifest_path = archive_dir / "MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest["manifest_path"] = manifest_path.relative_to(ROOT).as_posix()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", default="archive/strategy_restart_20260825")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    archive_dir = Path(args.archive_dir)
    if not archive_dir.is_absolute():
        archive_dir = ROOT / archive_dir
    result = archive(archive_dir=archive_dir, dry_run=args.dry_run)
    print(
        f"strategy_restart archive: sources={len(result['moved_sources'])} "
        f"files={len(result['files'])} dry_run={args.dry_run}"
    )
    if args.dry_run:
        for source in result["moved_sources"]:
            print(source)


if __name__ == "__main__":
    main()
