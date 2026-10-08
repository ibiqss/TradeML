"""Read-only repository layout and source-of-truth check.

The workspace contains legacy artifacts that cannot safely be bulk-moved:
dashboard/runtime code may refer to their paths and their history is evidence.
This tool makes the boundary explicit and reports drift without changing any
file. It is intentionally dependency-free so it can run before a runtime
startup or a migration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]

CANONICAL_DIRS = {
    "research/features": "pure_research_features",
    "research/execution": "registered_execution_source",
    "research/strategies": "executable_strategy_source",
    "research/validation": "research_validation_source",
    "research": "research_core_source",
    "analysis/generated": "generated_research_scratch",
    "analysis": "analysis_contract_source",
    "analysis/strategy_factory": "research_source",
    "analysis/runs": "immutable_research_runs",
    "analysis/research_protocol": "durable_research_evidence",
    "analysis/research_protocol/plans": "registered_research_plans",
    "analysis/research_protocol/registrations": "immutable_research_registrations",
    "analysis/input": "research_input_artifacts",
    "analysis/reports": "report_export_legacy_evidence",
    "config": "runtime_policy",
    "data": "input_data",
    "strategy": "strategy_helpers",
    "live_trading": "runtime_source",
    "dashboard_web": "read_only_dashboard",
    "logs/runtime": "durable_runtime_evidence",
    "logs": "legacy_runtime_history",
    "deploy": "operations",
    "deploy/releases": "release_artifacts",
    "scripts": "read_only_operator_tools",
    "tools": "maintenance_tools",
    "tests": "tests",
    "docs": "documentation",
    "archive": "frozen_history",
    "work/verification": "local_verification_evidence",
}

PROTECTED_ROOT_FILES = {
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    "README.md",
    "PROJECT_STRUCTURE.md",
    "SKILL.md",
    "requirements.txt",
    "requirements-validation.txt",
    "pytest.ini",
    ".gitignore",
    ".gitattributes",
}

ROOT_ARTIFACT_ROLES = {
    ".coverage": "local_cache",
    ".env": "local_secret",
    "desktop.ini": "local_metadata",
    "openai-chatgpt.vsix": "local_artifact",
    "genetic_optimizer.log": "legacy_root_log",
}

# Timeframes that are no longer part of the active crypto shadow contract.
# This is deliberately a path-level check: a historical report may mention
# 15M in its prose without being an active runtime artifact.
LEGACY_TIMEFRAME_TOKENS = ("15m", "15_min", "15min")


_PRUNED_DIRS = {
    ".git",
    ".agent",
    ".agents",
    ".claude",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".test_artifacts",
    ".venv",
    "venv",
    ".runtime",
    ".codex_tmp",
    ".hypothesis",
    ".local",
    "node_modules",
}


def _is_reparse(path: Path) -> bool:
    metadata = path.lstat()
    return path.is_symlink() or bool(getattr(metadata, "st_file_attributes", 0) & 0x400)


def _files(path: Path) -> Iterable[Path]:
    """Skip local runtimes/caches and never walk through symlinks/junctions."""
    for directory, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = [name for name in dirnames if name not in _PRUNED_DIRS
                       and not _is_reparse(Path(directory) / name)]
        for filename in filenames:
            item = Path(directory) / filename
            if not _is_reparse(item):
                yield item


def _classify(relative: Path) -> str:
    text = relative.as_posix()
    if len(relative.parts) == 1 and relative.name in PROTECTED_ROOT_FILES:
        return "repository_metadata"
    if len(relative.parts) == 1 and relative.name in ROOT_ARTIFACT_ROLES:
        return ROOT_ARTIFACT_ROLES[relative.name]
    if len(relative.parts) == 1 and relative.name.startswith("tradebot-shadow-install-") and text.endswith(".tar.gz"):
        return "release_artifacts"
    for directory, role in sorted(CANONICAL_DIRS.items(), key=lambda item: -len(item[0])):
        if text == directory or text.startswith(directory + "/"):
            return role
    if relative.parts and relative.parts[0] in {".git", ".agent", ".agents", ".claude", ".github"}:
        return "tooling_metadata"
    if any(part in _PRUNED_DIRS for part in relative.parts):
        return "local_cache"
    return "unclassified_root"


_SOURCE_ROLES = {
    "pure_research_features", "executable_strategy_source", "research_validation_source", "research_core_source",
    "registered_execution_source",
    "analysis_contract_source", "research_source", "runtime_source", "strategy_helpers",
    "operations", "read_only_operator_tools", "maintenance_tools", "tests",
    "read_only_dashboard", "documentation", "repository_metadata", "runtime_policy",
    "tooling_metadata", "input_data",
}
_SOURCE_SUFFIXES = {".py", ".ps1", ".sh", ".md", ".yaml", ".yml", ".toml", ".ini", ".js", ".css", ".html"}


def _active_source(relative: Path) -> bool:
    # Nested labs can also hold old human reports. They are evidence, not
    # executable/documentation source, even outside analysis/reports.
    if "reports" in relative.parts:
        return False
    role = _classify(relative)
    if role not in _SOURCE_ROLES:
        return False
    if role == "input_data":
        return relative.suffix.lower() in {".py", ".ps1"} or relative.name == "README.md"
    return (relative.suffix.lower() in _SOURCE_SUFFIXES
            or relative.name in PROTECTED_ROOT_FILES
            or role == "runtime_policy")


def build_git_inventory(root: Path) -> dict:
    """Inventory pending changes; never stage, delete, move, or read secrets.

    Use NUL-delimited paths (including rename pairs) and command-scoped long
    paths so even an unchanged Windows Git configuration sees every artifact.
    Hash active source only: multi-GB data and immutable evidence stay in place.
    """
    try:
        result = subprocess.run(
            ["git", "-c", "core.longpaths=true", "-c", "core.quotepath=false", "status",
             "--porcelain=v1", "-z", "--untracked-files=all"],
            cwd=root, capture_output=True, check=False, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "UNAVAILABLE", "reason": str(exc), "read_only": True}
    if result.returncode:
        return {"status": "UNAVAILABLE", "reason": result.stderr.decode("utf-8", errors="replace").strip(),
                "read_only": True}
    records = iter(result.stdout.decode("utf-8", errors="surrogateescape").split("\0"))
    entries = []
    for record in records:
        if not record:
            continue
        if len(record) < 4 or record[2] != " ":
            raise ValueError("unsupported Git porcelain record")
        status, name = record[:2], record[3:]
        item = {"status": status, "path": name, "role": _classify(Path(name)),
                "active_source": _active_source(Path(name))}
        if any(flag in status for flag in "RC"):
            previous = next(records, None)
            if not previous:
                raise ValueError("Git rename/copy is missing its original path")
            item["previous_path"] = previous
        path = root / name
        if item["active_source"] and path.is_file():
            # Git does not follow directory links, but a tracked file itself
            # may be a link. Never fingerprint bytes outside the workspace.
            if _is_reparse(path) or not path.resolve().is_relative_to(root.resolve()):
                item["fingerprint_status"] = "LINK_BLOCKED"
            else:
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(65536), b""):
                        digest.update(chunk)
                item["sha256"] = digest.hexdigest()
        entries.append(item)
    untracked = [item["path"] for item in entries if item["active_source"] and item["status"] == "??"]
    return {
        "status": "DIRTY" if entries else "CLEAN",
        "counts_by_status": dict(sorted(Counter(item["status"] for item in entries).items())),
        "counts_by_role": dict(sorted(Counter(item["role"] for item in entries).items())),
        "untracked_active_source_count": len(untracked),
        "untracked_active_sources": untracked,
        "entries": entries,
        "warnings": ["active source files are not yet versioned"] if untracked else [],
        "read_only": True,
    }


def build_inventory(root: Path = ROOT, *, include_git: bool = False) -> dict:
    counts: Counter[str] = Counter()
    samples: dict[str, list[str]] = {}
    unclassified: list[str] = []
    legacy_timeframe_paths: list[str] = []

    for item in _files(root):
        if not item.is_file():
            continue
        try:
            relative = item.relative_to(root)
        except ValueError:
            continue
        role = _classify(relative)
        counts[role] += 1
        samples.setdefault(role, [])
        if len(samples[role]) < 12:
            samples[role].append(relative.as_posix())
        if role == "unclassified_root":
            unclassified.append(relative.as_posix())
        path_text = relative.as_posix().lower()
        # Archive and the optional equity-research namespace may retain their
        # own historical 15M material. They are intentionally outside the
        # active crypto research/runtime boundary.
        if not any(part.lower() in {"archive", "equity_research"} for part in relative.parts):
            if any(token in path_text for token in LEGACY_TIMEFRAME_TOKENS):
                legacy_timeframe_paths.append(relative.as_posix())

    expected_missing = [directory for directory in CANONICAL_DIRS if not (root / directory).exists()]
    root_files = sorted(
        path.name
        for path in root.iterdir()
        if path.is_file() and _classify(Path(path.name)) == "unclassified_root"
    )

    warnings: list[str] = []
    if expected_missing:
        warnings.append("missing canonical directories: " + ", ".join(expected_missing))
    if root_files:
        warnings.append("root files outside the documented contract: " + ", ".join(root_files))
    if unclassified:
        warnings.append(f"unclassified files: {len(unclassified)}")
    if legacy_timeframe_paths:
        warnings.append(
            "legacy timeframe paths outside archive/equity namespace: "
            + ", ".join(legacy_timeframe_paths[:12])
        )

    inventory = {
        "schema_version": "project_layout_inventory.v1",
        "root": str(root),
        "canonical_directories": CANONICAL_DIRS,
        "counts_by_role": dict(sorted(counts.items())),
        "samples_by_role": samples,
        "root_files_outside_contract": root_files,
        "missing_canonical_directories": expected_missing,
        "warnings": warnings,
        "legacy_timeframe_paths": sorted(legacy_timeframe_paths),
        "read_only": True,
    }
    if include_git:
        inventory["git"] = build_git_inventory(root)
    return inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of the human summary")
    parser.add_argument("--git", action="store_true", help="include pending changes and active-source fingerprints")
    args = parser.parse_args()
    inventory = build_inventory(include_git=args.git)
    if args.json:
        print(json.dumps(inventory, indent=2, sort_keys=True))
    else:
        print("TradeBOTU layout check (read-only)")
        for role, count in inventory["counts_by_role"].items():
            print(f"  {role:32} {count:>7}")
        if inventory["warnings"]:
            print("Warnings:")
            for warning in inventory["warnings"]:
                print(f"  - {warning}")
        else:
            print("No layout warnings.")
        if args.git:
            state = inventory["git"]
            print(f"Git: {state['status']}; untracked active source files: {state.get('untracked_active_source_count', 'unknown')}")
            for warning in state.get("warnings", []):
                print(f"  - {warning}")
            if state.get("reason"):
                print(f"  - {state['reason']}")
        if inventory["legacy_timeframe_paths"]:
            print("Legacy timeframe paths:")
            for path in inventory["legacy_timeframe_paths"]:
                print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
