"""Build the next versioned reference shadow package from the last release.

This is a runtime-only patch: frozen bundles, seed, activation policy and
historical identities are copied unchanged.  Only the observation/runtime
health, installer safety and read-only dashboard payload are replaced.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
OLD_ID = "reference-shadow-20260911v21"
NEW_ID = "reference-shadow-20260911v33"
OLD_ROOT = ROOT / "deploy" / "releases" / OLD_ID
OUT_ROOT = ROOT / "deploy" / "releases" / NEW_ID


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def jbytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def build() -> None:
    if OUT_ROOT.exists():
        raise FileExistsError(f"output exists: {OUT_ROOT}")
    old = json.loads((OLD_ROOT / "release_manifest.json").read_text(encoding="utf-8"))
    payloads = {}
    with tarfile.open(OLD_ROOT / "release.tar.gz", "r:gz") as source:
        for record in old["files"]:
            payloads[record["path"]] = source.extractfile(source.getmember(record["path"])).read()
    old_dep = old["deployment_manifest"]
    dep_path = f"analysis/three_reference_deployment_{NEW_ID}.json"
    deployment = json.loads(payloads[old_dep].decode())
    deployment["deployment_id"] = NEW_ID
    payloads.pop(old_dep)
    payloads[dep_path] = jbytes(deployment)
    activation_path = old["activation_path"]
    activation = json.loads(payloads[activation_path].decode())
    activation["deployment_id"] = NEW_ID
    activation["deployment_manifest_sha256"] = digest(payloads[dep_path])
    payloads[activation_path] = jbytes(activation)
    for relative in (
        "live_trading/core/research_paper.py",
        "live_trading/core/reference_collector.py",
        "live_trading/core/reference_funding_reconcile.py",
        "live_trading/core/reference_notifications.py",
        "live_trading/core/reference_runtime_health.py",
        "live_trading/reference_dashboard.py",
        "live_trading/reference_notifier_failure.py",
        "live_trading/reference_worker.py",
        "deploy/reference_install.py",
        "deploy/reference_acceptance_check.py",
        "deploy/server_acceptance_check.py",
        "deploy/systemd/README.md",
        "deploy/systemd/tradebot-reference-notifier.service",
        "deploy/systemd/tradebot-reference-notifier-failure.service",
    ):
        payloads[relative] = (ROOT / relative).read_bytes()
    # Keep the frozen artifact payloads byte-identical.  In particular,
    # runtime_safety.json is covered by each immutable artifact_manifest;
    # rewriting it here would invalidate the shadow bundle before startup.
    manifest = deepcopy(old)
    manifest["release_id"] = NEW_ID
    manifest["deployment_manifest"] = dep_path
    manifest["files"] = [
        dict(path=path, sha256=digest(value), bytes=len(value))
        for path, value in sorted(payloads.items())
    ]
    manifest_bytes = jbytes(manifest)
    OUT_ROOT.mkdir(parents=True)
    (OUT_ROOT / "release_manifest.json").write_bytes(manifest_bytes)
    (OUT_ROOT / "deployment.json").write_bytes(payloads[dep_path])
    (OUT_ROOT / "activation.json").write_bytes(payloads[activation_path])
    for name in ("runtime_safety.json", "safety-tests.log", "safety-tests.xml"):
        old_file = OLD_ROOT / name
        if old_file.exists():
            (OUT_ROOT / name).write_bytes(old_file.read_bytes())
    with tarfile.open(OUT_ROOT / "release.tar.gz", "w:gz") as target:
        for path, value in sorted(payloads.items()):
            info = tarfile.TarInfo(path)
            info.size, info.mode = len(value), 0o644
            target.addfile(info, io.BytesIO(value))
        info = tarfile.TarInfo("release_manifest.json")
        info.size, info.mode = len(manifest_bytes), 0o644
        target.addfile(info, io.BytesIO(manifest_bytes))
    archive = (OUT_ROOT / "release.tar.gz").read_bytes()
    print(json.dumps({
        "status": "RUNTIME_PATCH_BUILT_NOT_STARTED",
        "release": str(OUT_ROOT),
        "archive_sha256": digest(archive),
        "manifest_sha256": digest(manifest_bytes),
        "files": len(manifest["files"]),
        "bundle_hashes": activation["bundle_hashes"],
    }, indent=2))


if __name__ == "__main__":
    build()
