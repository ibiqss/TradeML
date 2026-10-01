"""Build the v9 runtime-only continuation-policy repair.

This carries the already verified three reference bundles from v8.  It does
not reseal candidates, refit models, alter the activation roster, or start a
service.  Only runtime source/feature continuation and diagnostics code are
replaced.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
OLD_ID = "reference-shadow-20260910v8"
NEW_ID = "reference-shadow-20260910v9"
OLD_ROOT = ROOT / "deploy" / "releases" / OLD_ID
OUT_ROOT = ROOT / "deploy" / "releases" / NEW_ID


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def build() -> None:
    if OUT_ROOT.exists():
        raise FileExistsError(f"output exists: {OUT_ROOT}")
    archive = OLD_ROOT / "release.tar.gz"
    old_manifest = json.loads((OLD_ROOT / "release_manifest.json").read_text(encoding="utf-8"))
    payloads: dict[str, bytes] = {}
    with tarfile.open(archive, "r:gz") as source:
        for record in old_manifest["files"]:
            path = record["path"]
            payloads[path] = source.extractfile(source.getmember(path)).read()  # type: ignore[union-attr]

    old_deployment_path = old_manifest["deployment_manifest"]
    deployment_path = f"analysis/three_reference_deployment_{NEW_ID}.json"
    deployment = json.loads(payloads[old_deployment_path].decode("utf-8"))
    deployment["deployment_id"] = NEW_ID
    payloads.pop(old_deployment_path)
    payloads[deployment_path] = json_bytes(deployment)

    activation_path = old_manifest["activation_path"]
    activation = json.loads(payloads[activation_path].decode("utf-8"))
    activation["deployment_id"] = NEW_ID
    activation["deployment_manifest_sha256"] = digest_bytes(payloads[deployment_path])
    payloads[activation_path] = json_bytes(activation)

    replacements = (
        "live_trading/core/reference_sources.py",
        "live_trading/core/reference_features.py",
        "live_trading/core/reference_collector.py",
        "live_trading/reference_worker.py",
        "live_trading/reference_dashboard.py",
    )
    for relative in replacements:
        source = ROOT / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        payloads[relative] = source.read_bytes()
    diagnostics = ROOT / "live_trading/core/reference_diagnostics.py"
    payloads[diagnostics.relative_to(ROOT).as_posix()] = diagnostics.read_bytes()

    manifest = deepcopy(old_manifest)
    manifest["release_id"] = NEW_ID
    manifest["deployment_manifest"] = deployment_path
    manifest["files"] = [
        dict(path=path, sha256=digest_bytes(value), bytes=len(value))
        for path, value in sorted(payloads.items())
    ]
    manifest_bytes = json_bytes(manifest)

    OUT_ROOT.mkdir(parents=True)
    (OUT_ROOT / "release_manifest.json").write_bytes(manifest_bytes)
    (OUT_ROOT / "deployment.json").write_bytes(payloads[deployment_path])
    (OUT_ROOT / "activation.json").write_bytes(payloads[activation_path])
    for name in ("runtime_safety.json", "safety-tests.log", "safety-tests.xml"):
        source = OLD_ROOT / name
        if source.exists():
            (OUT_ROOT / name).write_bytes(source.read_bytes())

    with tarfile.open(OUT_ROOT / "release.tar.gz", "w:gz") as target:
        for path, value in sorted(payloads.items()):
            info = tarfile.TarInfo(path)
            info.size = len(value)
            info.mode = 0o644
            target.addfile(info, io.BytesIO(value))
        info = tarfile.TarInfo("release_manifest.json")
        info.size = len(manifest_bytes)
        info.mode = 0o644
        target.addfile(info, io.BytesIO(manifest_bytes))

    archive_bytes = (OUT_ROOT / "release.tar.gz").read_bytes()
    print(json.dumps({
        "status": "RUNTIME_PATCH_BUILT_NOT_STARTED",
        "release": str(OUT_ROOT),
        "archive_sha256": digest_bytes(archive_bytes),
        "manifest_sha256": digest_bytes(manifest_bytes),
        "files": len(manifest["files"]),
        "bundle_hashes": activation["bundle_hashes"],
    }, indent=2))


if __name__ == "__main__":
    build()
