"""Run a governed action on the exact source a registration pinned.

Registrations pin every code file by SHA-256, so once main moves on, an older
registration can no longer be executed/reported/gated from the working tree.
Instead of failing with "source closure drifted", the CLI asks this module:

* ``code_drift``: which pinned code files differ from the working tree;
* ``source_tag``: the git tag whose tree matches ALL pins byte for byte;
* ``dispatch``: create/reuse ``tools/frozen_worktree.py`` for that tag, run the
  same CLI action there with the frozen interpreter path, then sync evidence.

Nothing is relaxed: the frozen run performs every check of its own version;
a drifted registration without a matching tag stays an error.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

INSIDE_FROZEN = "TRADEBOTU_FROZEN_DISPATCH"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_pins(registration: dict) -> dict[str, str]:
    return {ref["path"]: ref["sha256"] for ref in registration["plan"]["inputs"] if ref.get("role") == "code"}


def code_drift(root: Path, registration: dict) -> list[str]:
    drifted = []
    for path, digest in sorted(code_pins(registration).items()):
        target = root / path
        if not target.is_file() or _sha(target.read_bytes()) != digest:
            drifted.append(path)
    return drifted


REGISTERED_ACTIONS = frozenset({"execute", "rule-chain", "rule-controls", "rule-gates", "rule-forward"})


def registration_for_request(root: Path, action: str, request: dict) -> dict | None:
    """The canonical registration a governed request acts on (directly or via its source report)."""
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
    if action not in REGISTERED_ACTIONS or not isinstance(request, dict):
        return None
    reference = request.get("registration")
    if reference is None and isinstance(request.get("source_report"), dict):
        reference = gov._read_verified_json(root, request["source_report"]).get("registration")
    return runner._canonical_registration(root, reference) if isinstance(reference, dict) else None


def _blobs(root: Path, tag: str, paths: list[str]) -> dict[str, bytes | None]:
    """Contents of ``tag:path`` for every path through ONE `git cat-file --batch` process."""
    request = "".join(f"{tag}:{path}\n" for path in paths).encode("utf-8")
    output = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"], input=request, capture_output=True, check=True).stdout
    blobs, cursor = {}, 0
    for path in paths:
        end = output.index(b"\n", cursor)
        header = output[cursor:end].split()
        cursor = end + 1
        if len(header) == 2 and header[1] == b"missing":
            blobs[path] = None
            continue
        size = int(header[2])
        blobs[path] = output[cursor:cursor + size]
        cursor += size + 1  # content is followed by a newline
    return blobs


def source_tag(root: Path, registration: dict) -> str | None:
    """Newest tag whose tree reproduces every pinned code file exactly."""
    pins = code_pins(registration)
    tags = subprocess.run(["git", "-C", str(root), "tag", "--sort=-creatordate"], capture_output=True, text=True, check=True).stdout.split()
    probe = sorted(pins)[:5]  # reject non-matching tags cheaply
    for tag in tags:
        if any(blob is None or _sha(blob) != pins[path] for path, blob in _blobs(root, tag, probe).items()):
            continue
        if all(blob is not None and _sha(blob) == pins[path] for path, blob in _blobs(root, tag, sorted(pins)).items()):
            return tag
    return None


def dispatch(root: Path, registration: dict, argv: list[str]) -> int:
    """Re-run ``research_governance <argv>`` inside the registration's frozen worktree."""
    tag = source_tag(root, registration)
    if tag is None:
        raise ValueError("CAPABILITY_REQUIRED: registered code closure drifted and no git tag reproduces it; "
                         "tag the registration source or run from its original checkout")
    sys.path.insert(0, str(root / "tools"))
    import frozen_worktree
    experiment = registration["plan"]["experiment_id"]
    worktree = frozen_worktree.FROZEN / tag
    if not worktree.exists():
        print(json.dumps(dict(frozen_worktree=frozen_worktree.create(tag, [experiment]))), file=sys.stderr)
    else:
        manifest = json.loads((worktree / frozen_worktree.MANIFEST).read_text(encoding="utf-8"))
        if experiment not in manifest["experiments"]:
            raise ValueError(f"frozen worktree {tag} exists without {experiment}; sync and remove it, then retry")
    frozen_worktree.pull(tag)
    environment = dict(os.environ, **{INSIDE_FROZEN: tag})
    done = subprocess.run([sys.executable, "-m", "analysis.strategy_factory.research_governance", *argv],
                          cwd=worktree, env=environment)
    synced = frozen_worktree.sync(tag)
    print(json.dumps(dict(frozen_dispatch=tag, synced=synced)), file=sys.stderr)
    if synced["conflicts"]:
        raise ValueError(f"frozen evidence conflicts with main for {synced['conflicts']}")
    return done.returncode
