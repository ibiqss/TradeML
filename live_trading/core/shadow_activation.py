"""Separate installability from permission to start the paper runtime."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IDS = frozenset(("LONG_FROZEN_CORE_69K", "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
                 "SHORT_CAUSAL_RANKER_TRANSITION_H96"))


def check(activation_path, manifest_path):
    activation = json.loads(Path(activation_path).read_text(encoding="utf-8"))
    if activation.get("schema_version") != "shadow_activation_v1":
        raise ValueError("activation schema mismatch")
    if activation.get("enabled") is not True:
        raise ValueError("shadow activation disabled: installation is not permission to start")
    if activation.get("live_execution_enabled") is not False:
        raise ValueError("live execution must remain blocked")
    raw = Path(manifest_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != activation.get("deployment_manifest_sha256"):
        raise ValueError("deployment manifest hash mismatch")
    manifest = json.loads(raw)
    if manifest.get("deployment_id") != activation.get("deployment_id"):
        raise ValueError("deployment identity mismatch")
    if manifest.get("live_execution_enabled") is not False:
        raise ValueError("deployment live execution must remain blocked")
    entries = manifest.get("candidates")
    if not isinstance(entries, list) or len(entries) != 3:
        raise ValueError("three reference deployment required")
    if {x.get("candidate_id") for x in entries} != IDS:
        raise ValueError("deployment roster mismatch")
    hashes = activation.get("bundle_hashes")
    if not isinstance(hashes, dict) or set(hashes) != IDS:
        raise ValueError("activation bundle roster mismatch")
    from .shadow_bundle import load_shadow_bundle
    for entry in entries:
        if entry.get("observation_eligibility") != "ALLOWED":
            raise ValueError("deployment contains blocked candidate")
        path = (Path(manifest_path).parent / entry["bundle_path"]).resolve()
        if not path.is_relative_to(Path(manifest_path).parent.resolve()):
            raise ValueError("bundle escapes deployment directory")
        bundle = load_shadow_bundle(path, require_unfrozen=True, verify_manifest=True)
        if bundle.get("status") not in {"SHADOW_OBSERVATION_ALLOWED", "SHADOW_RUNNING"}:
            raise ValueError("deployment bundle does not permit observation")
        for key in ("candidate_id", "candidate_version", "bundle_hash"):
            if bundle.get(key) != entry.get(key):
                raise ValueError("deployment bundle identity mismatch: " + key)
        if hashes[entry["candidate_id"]] != bundle["bundle_hash"]:
            raise ValueError("activation bundle hash mismatch")
    return manifest


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation", default=str(ROOT / "config/three_reference_activation.json"))
    parser.add_argument("--manifest", default=str(ROOT / "config/three_reference_deployment/manifest.json"))
    args = parser.parse_args()
    try:
        check(args.activation, args.manifest)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"SHADOW_START_BLOCKED: {exc}\n")


if __name__ == "__main__":
    main()
