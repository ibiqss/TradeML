"""Prepare (never stage) an explicit source-only local Git baseline.

Generated data/evidence, archives, secrets, existing deletions and staged work
are excluded. The operator reviews the JSON and feeds the NUL-delimited roster
to git add. Source hashes are checked again immediately before staging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from tools.verify_layout import ROOT, _active_source, _classify, _is_reparse, build_git_inventory


_CREDENTIAL = re.compile(
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    rb"(?im:^\s*[\"']?(?:api[_-]?key|api[_-]?secret|secret[_-]?key|password|token)[\"']?\s*[:=]\s*(?:[\"'][A-Za-z0-9+/=_-]{24,}[\"']|[A-Za-z0-9+/=_-]{24,}(?=\s*(?:#|$))))"
)


def source_plan(root: Path) -> dict:
    root = root.resolve(strict=True)
    inventory = build_git_inventory(root)
    if inventory.get("status") not in {"CLEAN", "DIRTY"}:
        raise ValueError("Git inventory unavailable")
    if any(row["status"][0] not in {" ", "?"} for row in inventory["entries"]):
        raise ValueError("existing staged work must be preserved; baseline preparation refused")
    # Include unchanged tracked sources as well. With byte-preserving
    # attributes they may need a blob correction from historical CRLF/LF
    # conversion; otherwise the baseline checkout would not match its pins.
    known = {row["path"] for row in inventory["entries"]}
    tracked = subprocess.run(["git", "ls-files", "--cached", "-z"], cwd=root, capture_output=True, check=True)
    for name in tracked.stdout.decode("utf-8").split("\0"):
        relative = Path(name)
        if not name or name in known or not _active_source(relative):
            continue
        path = root / relative
        if not path.is_file():
            continue
        if _is_reparse(path) or not path.resolve().is_relative_to(root):
            raise ValueError("source baseline cannot follow linked/outside source")
        inventory["entries"].append({"path": name, "status": "  ", "role": _classify(relative),
            "active_source": True, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    selected, excluded = [], []
    for row in inventory["entries"]:
        if not row["active_source"] or row["status"] not in {"??", " M", "  "}:
            excluded.append({key: row[key] for key in ("path", "role", "status")})
            continue
        path = root / row["path"]
        if row.get("fingerprint_status") == "LINK_BLOCKED" or not path.resolve().is_relative_to(root):
            raise ValueError("source baseline cannot follow linked/outside source")
        if path.name.startswith(".env") or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            raise ValueError("source baseline cannot include credentials")
        raw = path.read_bytes()
        if _CREDENTIAL.search(raw):
            raise ValueError(f"possible literal credential requires manual inspection: {row['path']}")
        if hashlib.sha256(raw).hexdigest() != row.get("sha256"):
            raise ValueError("source changed during baseline inventory")
        selected.append({key: row[key] for key in ("path", "role", "status", "sha256")})
    return {"schema_version": "source_baseline_plan_v1", "root": str(root),
            "files": selected, "excluded": excluded, "push_allowed": False,
            "note": "Source snapshot only; immutable data, reports and archived history remain external/unmodified."}


def verify_plan(plan: dict, root: Path) -> None:
    """Exact fresh inventory comparison closes roster/hash drift before git add."""
    if source_plan(root) != plan:
        raise ValueError("source baseline roster changed; regenerate and review before staging")


def verify_staged_plan(plan: dict, root: Path) -> None:
    """Check the scoped index AND each blob's exact bytes without changing Git."""
    root = root.resolve(strict=True)
    if plan.get("root") != str(root):
        raise ValueError("source baseline root mismatch")
    paths = [row["path"] for row in plan["files"]]
    if len(paths) != len(set(paths)) or any("\n" in p or "\r" in p for p in paths):
        raise ValueError("source baseline paths are ambiguous")
    changed = subprocess.run(["git", "diff", "--cached", "--name-only", "-z"], cwd=root,
                             capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    if set(filter(None, changed)) - set(paths):
        raise ValueError("index contains work outside the authorized source roster")
    result = subprocess.run(["git", "cat-file", "--batch"], cwd=root,
        input="".join(f":{path}\n" for path in paths).encode("utf-8"), capture_output=True, check=True)
    offset = 0
    for row in plan["files"]:
        boundary = result.stdout.find(b"\n", offset)
        header = result.stdout[offset:boundary].split()
        if boundary < 0 or len(header) != 3 or header[1] != b"blob":
            raise ValueError("authorized source is missing from the index")
        size = int(header[2])
        start = boundary + 1
        blob = result.stdout[start:start + size]
        offset = start + size + 1
        if hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError(f"index blob does not preserve source bytes: {row['path']}")
        path = root / row["path"]
        if _is_reparse(path) or not path.resolve().is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("source changed after its authorized snapshot")
    if offset != len(result.stdout):
        raise ValueError("index blob stream is inconsistent")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Write an ignored review manifest and NUL pathspec; never stage.")
    parser.add_argument("--verify", action="store_true", help="Verify the saved manifest against current source and index.")
    parser.add_argument("--verify-index", action="store_true", help="After explicit staging, check scope and byte-exact index blobs; never commit.")
    args = parser.parse_args()
    base = ROOT / "work/verification/source_baseline_20261001"
    if sum((args.prepare, args.verify, args.verify_index)) > 1:
        parser.error("choose prepare, verify, or verify-index")
    if args.verify_index:
        verify_staged_plan(json.loads((base / "manifest.json").read_text(encoding="utf-8")), ROOT)
        print("Scoped index and every source blob match the authorized byte snapshot; no Git mutation.")
        return 0
    if args.verify:
        verify_plan(json.loads((base / "manifest.json").read_text(encoding="utf-8")), ROOT)
        print("Source baseline roster and hashes verified; no Git mutation.")
        return 0
    plan = source_plan(ROOT)
    if args.prepare:
        base.mkdir(parents=True, exist_ok=True)
        (base / "manifest.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        (base / "paths.nul").write_bytes(b"".join(row["path"].encode("utf-8") + b"\0" for row in plan["files"]))
    print(json.dumps({"selected_source_files": len(plan["files"]), "excluded_paths": len(plan["excluded"]),
                      "manifest": str(base / "manifest.json") if args.prepare else None, "staged": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
