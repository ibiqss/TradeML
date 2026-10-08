"""Preserve hash-verified registered code before a new maintenance version.

No receipts/plans/results are rewritten; this is provenance backup, not PASS.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_trial_runner import _publish_json_artifact
from analysis.strategy_factory.trial_receipts import publish_root_relative_artifact, recover_root_relative_artifact_publication


def capture(root, registration_path):
    root = Path(root).resolve(strict=True)
    path = Path(registration_path).resolve(strict=True)
    path.relative_to(root)
    registration = gov.registration(root, path)
    base = Path("work/verification/registered_sources") / registration["registration_hash"]
    rows = []
    code_refs = [ref for ref in registration["plan"]["inputs"] if ref.get("role") == "code"]
    for ref in code_refs:
        relative_path = Path(ref["path"])
        if relative_path.suffix != ".py" or any(part.startswith(".") for part in relative_path.parts):
            raise ValueError("source backup accepts only registered public Python files")
    for ref in code_refs:
        _, source_bytes = gov._read_verified_bytes(root, ref, "registered source backup")
        relative = (base / ref["path"]).as_posix()
        target = root / relative
        expected = dict(path=relative, sha256=ref["sha256"])
        recover_root_relative_artifact_publication(root, relative)
        if target.exists():
            gov.reference(root, expected)
            snapshot = expected
        else:
            snapshot = publish_root_relative_artifact(root, relative, source_bytes)
        if snapshot != expected:
            raise ValueError("registered source changed during capture")
        rows.append(dict(original_reference={k: ref[k] for k in ("path", "sha256")}, snapshot=snapshot))
    return _publish_json_artifact(root, (base / "manifest.json").as_posix(), dict(
        schema_version="registered_source_backup_v1", registration_hash=registration["registration_hash"],
        registration=dict(path=path.relative_to(root).as_posix(), sha256=gov.file_hash(path)), sources=rows,
        status="PROVENANCE_BACKUP_NOT_ACCEPTANCE"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registrations", nargs="+")
    args = parser.parse_args()
    print(json.dumps([capture(gov.ROOT, path) for path in args.registrations], indent=2))
