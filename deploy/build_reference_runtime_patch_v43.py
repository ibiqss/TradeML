"""Build the v43 operational hotfix from the immutable v42 payload.

Only runtime supervision, crash diagnostics, and durable watchdog recovery
semantics are overlaid.  Bundles, seed, strategy identities, and activation
remain unchanged; the resulting archive is NOT_STARTED until the installer is
explicitly invoked.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
OLD_ID = os.environ.get("REFERENCE_PATCH_OLD_ID", "reference-shadow-20260912v42")
NEW_ID = os.environ.get("REFERENCE_PATCH_NEW_ID", "reference-shadow-20260913v43")
OLD_ROOT = ROOT / "deploy" / "releases" / OLD_ID
OUT_ROOT = ROOT / "deploy" / "releases" / NEW_ID
PATCH_FILES = (
    "live_trading/core/reference_watchdog.py",
    "live_trading/reference_worker.py",
    "live_trading/core/research_paper.py",
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def jbytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def _read_old_payloads(old_manifest: dict) -> dict[str, bytes]:
    archive_path = OLD_ROOT / "release.tar.gz"
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    payloads: dict[str, bytes] = {}
    with tarfile.open(archive_path, "r:gz") as source:
        for record in old_manifest["files"]:
            payloads[record["path"]] = source.extractfile(source.getmember(record["path"])).read()
    return payloads


def build() -> None:
    if OUT_ROOT.exists():
        raise FileExistsError(f"output exists: {OUT_ROOT}")
    old_manifest_path = OLD_ROOT / "release_manifest.json"
    old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    if old_manifest.get("release_id") != OLD_ID:
        raise ValueError("unexpected previous release identity")
    payloads = _read_old_payloads(old_manifest)

    old_dep = old_manifest["deployment_manifest"]
    dep_path = f"analysis/three_reference_deployment_{NEW_ID}.json"
    deployment = json.loads(payloads[old_dep].decode())
    deployment["deployment_id"] = NEW_ID
    payloads.pop(old_dep)
    payloads[dep_path] = jbytes(deployment)

    activation_path = old_manifest["activation_path"]
    activation = json.loads(payloads[activation_path].decode())
    activation["deployment_id"] = NEW_ID
    activation["deployment_manifest_sha256"] = digest(payloads[dep_path])
    if activation.get("live_execution_enabled") is not False:
        raise ValueError("live execution must remain disabled")
    payloads[activation_path] = jbytes(activation)

    for relative in PATCH_FILES:
        source = ROOT / relative
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(f"explicit patch source missing/unsafe: {source}")
        payloads[relative] = source.read_bytes()

    manifest = deepcopy(old_manifest)
    manifest["release_id"] = NEW_ID
    manifest["deployment_manifest"] = dep_path
    manifest["files"] = [
        {"path": path, "sha256": digest(value), "bytes": len(value)}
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
        "patch_files": list(PATCH_FILES),
        "bundle_hashes": activation["bundle_hashes"],
        "live_execution_enabled": activation["live_execution_enabled"],
    }, indent=2))


if __name__ == "__main__":
    build()
