import hashlib
import json
from pathlib import Path
import pytest
from live_trading.core.shadow_activation import IDS, check


def test_repository_default_cannot_start():
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="activation disabled"):
        check(root / "config/three_reference_activation.json", "not-even-present.json")


def test_enabled_flag_does_not_bypass_manifest_hash(tmp_path):
    activation = tmp_path / "activation.json"
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{}')
    activation.write_text(json.dumps(dict(schema_version="shadow_activation_v1", enabled=True,
        live_execution_enabled=False, deployment_manifest_sha256="wrong")))
    with pytest.raises(ValueError, match="manifest hash"):
        check(activation, manifest)


def test_blocked_candidate_prevents_start(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(deployment_id="test", live_execution_enabled=False,
        candidates=[dict(candidate_id=x, observation_eligibility="BLOCKED") for x in IDS])))
    activation = tmp_path / "activation.json"
    activation.write_text(json.dumps(dict(schema_version="shadow_activation_v1", enabled=True,
        live_execution_enabled=False, deployment_id="test", bundle_hashes={x: "hash" for x in IDS},
        deployment_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
    with pytest.raises(ValueError, match="blocked candidate"):
        check(activation, manifest)


def test_allowed_manifest_cannot_activate_a_paused_bundle(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(deployment_id="test", live_execution_enabled=False,
        candidates=[dict(candidate_id=x, observation_eligibility="ALLOWED",
                         bundle_path="bundle.json") for x in IDS])))
    activation = tmp_path / "activation.json"
    activation.write_text(json.dumps(dict(schema_version="shadow_activation_v1", enabled=True,
        live_execution_enabled=False, deployment_id="test", bundle_hashes={x: "hash" for x in IDS},
        deployment_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
    monkeypatch.setattr("live_trading.core.shadow_bundle.load_shadow_bundle",
                        lambda *args, **kwargs: {"status": "SHADOW_PAUSED"})
    with pytest.raises(ValueError, match="does not permit observation"):
        check(activation, manifest)
