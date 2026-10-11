"""Run registered candidates from their frozen source tag while main moves on.

Registered runs re-verify every code input's SHA-256, so a registration made at
tag T can only be executed/reported/gated by T's exact code. ``create`` checks
out T as a detached git worktree, confirms every registered code pin matches
T byte-for-byte, and COPIES in the experiment's protocol store and registered
non-code inputs. (Governance rejects junctions and hard links as artifacts:
evidence must be single-link regular files inside the project root.)
``sync`` copies evidence the frozen run produced back into the main store; a
file that changed on both sides is reported, never overwritten.

    python tools/frozen_worktree.py create <tag> <experiment_id> [<experiment_id> ...]
    cd ../TradeBOTU_frozen/<tag>
    <main>/.venv/Scripts/python.exe -m analysis.strategy_factory.research_governance rule-chain <request>
    python tools/frozen_worktree.py sync <tag>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT.parent / f"{ROOT.name}_frozen"
STORE = Path("analysis/research_protocol")
MANIFEST = ".frozen_worktree.json"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _experiment_files(base: Path, experiment_id: str, *, locks: bool = True):
    """Every store file of the experiment. Lock sentinels are copied out (stores require them to
    exist) but never synced back (each tree owns its own lock state)."""
    store = base / STORE
    if not store.is_dir():
        return
    for kind in sorted(p for p in store.iterdir() if p.is_dir()):
        folder = kind / experiment_id
        if folder.is_dir():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and (locks or path.suffix != ".lock"):
                    yield path.relative_to(base).as_posix()


def create(tag: str, experiments: list[str]) -> dict:
    dest = FROZEN / tag
    if dest.exists():
        raise SystemExit(f"{dest} already exists; use sync, or remove it with git worktree remove")
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(dest), tag], check=True)
    copied, pins = {}, 0
    for experiment_id in experiments:
        registration = json.loads((ROOT / STORE / "registrations" / experiment_id / "registration.json").read_text(encoding="utf-8"))
        for ref in registration["plan"]["inputs"]:
            target = dest / ref["path"]
            if ref.get("role") == "code":
                if not target.is_file() or _sha(target) != ref["sha256"]:
                    raise SystemExit(f"{experiment_id}: code pin {ref['path']} does not match tag {tag}")
                pins += 1
            elif not target.is_file() or _sha(target) != ref["sha256"]:
                source = ROOT / ref["path"]
                if _sha(source) != ref["sha256"]:
                    raise SystemExit(f"{experiment_id}: registered input {ref['path']} drifted in main")
                _copy(source, target)
                copied[ref["path"]] = ref["sha256"]
        for relative in _experiment_files(ROOT, experiment_id):
            if not (dest / relative).exists():
                _copy(ROOT / relative, dest / relative)
                copied[relative] = _sha(dest / relative)
    commit = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    (dest / MANIFEST).write_text(json.dumps(dict(tag=tag, commit=commit, experiments=experiments, copied=copied), indent=1), encoding="utf-8")
    return dict(worktree=str(dest), commit=commit, code_pins_verified=pins, files_copied=len(copied))


def pull(tag: str) -> dict:
    """Copy main-store evidence created after ``create`` (e.g. a newer report) into the worktree; never overwrite."""
    dest = FROZEN / tag
    manifest = json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
    pulled = 0
    for experiment_id in manifest["experiments"]:
        for relative in _experiment_files(ROOT, experiment_id):
            if not (dest / relative).exists():
                _copy(ROOT / relative, dest / relative)
                manifest["copied"][relative] = _sha(dest / relative)
                pulled += 1
    (dest / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return dict(pulled=pulled)


def sync(tag: str, *, dry_run: bool = False) -> dict:
    dest = FROZEN / tag
    manifest = json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
    added, updated, conflicts = [], [], []
    for experiment_id in manifest["experiments"]:
        for relative in _experiment_files(dest, experiment_id, locks=False):
            source, target = dest / relative, ROOT / relative
            if not target.exists():
                added.append(relative)
                if not dry_run:
                    _copy(source, target)
                continue
            current = _sha(target)
            if current == _sha(source):
                continue
            if manifest["copied"].get(relative) == current:
                # Main still holds the version copied out; the frozen run superseded it.
                updated.append(relative)
                if not dry_run:
                    _copy(source, target)
            else:
                conflicts.append(relative)
    return dict(added=len(added), updated=updated, conflicts=conflicts, dry_run=dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    making = sub.add_parser("create")
    making.add_argument("tag")
    making.add_argument("experiments", nargs="+")
    pulling = sub.add_parser("pull")
    pulling.add_argument("tag")
    syncing = sub.add_parser("sync")
    syncing.add_argument("tag")
    syncing.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = (create(args.tag, args.experiments) if args.action == "create" else pull(args.tag) if args.action == "pull"
              else sync(args.tag, dry_run=args.dry_run))
    print(json.dumps(result, indent=2))
    return 1 if result.get("conflicts") else 0


if __name__ == "__main__":
    sys.exit(main())
