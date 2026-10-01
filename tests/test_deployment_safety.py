from pathlib import Path
import json
from types import SimpleNamespace
import shutil
import subprocess
import sys
import tarfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("count", ["0", True, -1])
def test_shadow_preflight_does_not_coerce_malformed_candidate_count(count):
    from deploy.shadow_preflight_check import _is_empty_registry_reset

    with pytest.raises(ValueError, match="active_candidate_count"):
        _is_empty_registry_reset({
            "registry_status": "RESEARCH_RESTART_EMPTY",
            "active_candidate_count": count,
            "candidates": [],
        })


def test_shadow_preflight_reports_entrypoint_timeout(monkeypatch):
    from deploy import shadow_preflight_check as preflight

    def timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="live_botv2.py", timeout=30)

    monkeypatch.setattr(preflight.subprocess, "run", timeout)
    result = preflight.Preflight()

    preflight.check_entrypoint(result)

    assert result.failed == 1


def test_server_acceptance_command_is_bounded(monkeypatch, tmp_path):
    import deploy.server_acceptance_check as acceptance

    seen = {}

    def fake_run(command, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(acceptance.subprocess, "run", fake_run)
    acceptance._run(["python", "check.py"], cwd=tmp_path)
    assert seen["timeout"] == 120


def test_reference_acceptance_binds_endpoint_to_release(monkeypatch, tmp_path):
    import hashlib

    import deploy.reference_acceptance_check as acceptance

    root = tmp_path / "release"
    (root / "analysis").mkdir(parents=True)
    (root / "config").mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    deployment = root / "analysis" / "deployment.json"
    activation = root / "config" / "activation.json"
    candidates = ("CANDIDATE_A", "CANDIDATE_B", "CANDIDATE_C")
    deployment_payload = {
        "schema_version": "three_reference_deployment_v1",
        "deployment_id": "release-1",
        "candidates": [{"candidate_id": candidate, "candidate_version": "v1",
                        "bundle_hash": "a" * 64} for candidate in candidates],
        "live_execution_enabled": False,
    }
    deployment.write_text(json.dumps(deployment_payload), encoding="utf-8")
    deployment_hash = hashlib.sha256(deployment.read_bytes()).hexdigest()
    activation_payload = {
        "schema_version": "shadow_activation_v1",
        "enabled": True,
        "live_execution_enabled": False,
        "deployment_id": "release-1",
        "deployment_manifest_sha256": deployment_hash,
    }
    activation.write_text(json.dumps(activation_payload), encoding="utf-8")
    seed = root / "reference_seed.json"
    seed.write_text('{"seed": true}', encoding="utf-8")
    release_payload = {
        "schema_version": "three_reference_release_v1",
        "release_id": "release-1",
        "deployment_manifest": "analysis/deployment.json",
        "activation_path": "config/activation.json",
        "files": [
            {"path": "analysis/deployment.json", "sha256": deployment_hash},
            {"path": "config/activation.json", "sha256": hashlib.sha256(activation.read_bytes()).hexdigest()},
            {"path": "reference_seed.json", "sha256": hashlib.sha256(seed.read_bytes()).hexdigest()},
        ],
        "seed_path": "reference_seed.json",
        "seed_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
        "live_execution_enabled": False,
    }
    (root / "release_manifest.json").write_text(json.dumps(release_payload), encoding="utf-8")
    binding = acceptance._release_binding(root)
    payloads = {
        "status": {
            "live_execution_enabled": False,
            "live_execution_state": "DISABLED",
            "entry_gate": {},
            "decision_matrix": [
                {"candidate_id": candidate, "symbol": symbol}
                for candidate in ("CANDIDATE_A", "CANDIDATE_B", "CANDIDATE_C")
                for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
            ],
            "worker": {"heartbeat_status": "FRESH"},
            "notifier": {"heartbeat_status": "FRESH"},
            "release_id": binding["release_id"],
            "deployment_id": binding["deployment_id"],
            "manifest_sha256": binding["deployment_manifest_sha256"],
            "release_manifest_sha256": binding["release_manifest_sha256"],
            "candidate_versions": dict(binding["candidate_versions"]),
            "bundle_hashes": dict(binding["bundle_hashes"]),
        },
        "api/trades": {"open": [], "pending": [], "closed": []},
        "api/decisions": {
            "decisions": [],
            "matrix": [
                {"candidate_id": candidate, "symbol": symbol}
                for candidate in ("CANDIDATE_A", "CANDIDATE_B", "CANDIDATE_C")
                for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
            ],
            "candidates": ["CANDIDATE_A", "CANDIDATE_B", "CANDIDATE_C"], "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        },
        "api/events": {"events": []},
        "api/notifications": {"counts": {}, "items": []},
    }
    monkeypatch.setattr(acceptance, "_active", lambda _unit: "active")
    monkeypatch.setattr(acceptance, "_get", lambda url: payloads[url.split("8765/", 1)[1]])

    result = acceptance.check(root=root, state_dir=state_dir)

    assert result["status"] == "OK"
    assert result["release_binding"] == binding

    payloads["status"]["deployment_id"] = "stale-deployment"
    result = acceptance.check(root=root, state_dir=state_dir)
    assert result["status"] == "BLOCKED"
    assert "RUNTIME_RELEASE_BINDING_MISMATCH:deployment_id" in result["failures"]

    payloads["status"]["deployment_id"] = binding["deployment_id"]
    payloads["status"].pop("release_manifest_sha256")
    result = acceptance.check(root=root, state_dir=state_dir)
    assert result["status"] == "BLOCKED"
    assert "RUNTIME_RELEASE_BINDING_MISMATCH:release_manifest_sha256" in result["failures"]

    payloads["status"]["release_manifest_sha256"] = binding["release_manifest_sha256"]
    payloads["status"]["candidate_versions"]["CANDIDATE_A"] = "stale-v1"
    result = acceptance.check(root=root, state_dir=state_dir)
    assert result["status"] == "BLOCKED"
    assert "RUNTIME_RELEASE_BINDING_MISMATCH:candidate_versions" in result["failures"]

    payloads["status"]["candidate_versions"] = binding["candidate_versions"]
    payloads["status"]["bundle_hashes"]["CANDIDATE_A"] = "b" * 64
    result = acceptance.check(root=root, state_dir=state_dir)
    assert result["status"] == "BLOCKED"
    assert "RUNTIME_RELEASE_BINDING_MISMATCH:bundle_hashes" in result["failures"]


def test_reference_acceptance_blocks_invalid_endpoint_shape(monkeypatch, tmp_path):
    import hashlib
    import deploy.reference_acceptance_check as acceptance

    root = tmp_path / "release"
    (root / "analysis").mkdir(parents=True)
    (root / "config").mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    deployment = root / "analysis" / "deployment.json"
    candidates = ("CANDIDATE_A", "CANDIDATE_B", "CANDIDATE_C")
    deployment.write_text(json.dumps({
        "schema_version": "three_reference_deployment_v1",
        "deployment_id": "release-1",
        "candidates": [{"candidate_id": candidate, "candidate_version": "v1",
                        "bundle_hash": "a" * 64} for candidate in candidates],
        "live_execution_enabled": False,
    }), encoding="utf-8")
    activation = root / "config" / "activation.json"
    deployment_hash = hashlib.sha256(deployment.read_bytes()).hexdigest()
    activation.write_text(json.dumps({
        "schema_version": "shadow_activation_v1",
        "enabled": True,
        "live_execution_enabled": False,
        "deployment_id": "release-1",
        "deployment_manifest_sha256": deployment_hash,
    }), encoding="utf-8")
    seed = root / "reference_seed.json"
    seed.write_text('{"seed": true}', encoding="utf-8")
    (root / "release_manifest.json").write_text(json.dumps({
        "schema_version": "three_reference_release_v1",
        "release_id": "release-1",
        "deployment_manifest": "analysis/deployment.json",
        "activation_path": "config/activation.json",
        "live_execution_enabled": False,
        "files": [
            {"path": "analysis/deployment.json", "sha256": deployment_hash},
            {"path": "config/activation.json", "sha256": hashlib.sha256(activation.read_bytes()).hexdigest()},
            {"path": "reference_seed.json", "sha256": hashlib.sha256(seed.read_bytes()).hexdigest()},
        ],
        "seed_path": "reference_seed.json",
        "seed_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    binding = acceptance._release_binding(root)
    payloads = {
        "status": {
            "live_execution_enabled": False, "live_execution_state": "DISABLED",
            "entry_gate": {}, "decision_matrix": [{} for _ in range(9)],
            "release_id": binding["release_id"], "deployment_id": binding["deployment_id"],
            "manifest_sha256": binding["deployment_manifest_sha256"],
            "release_manifest_sha256": binding["release_manifest_sha256"],
            "candidate_versions": dict(binding["candidate_versions"]),
            "bundle_hashes": dict(binding["bundle_hashes"]),
        },
        "api/trades": None,
        "api/decisions": {"decisions": [], "matrix": [{} for _ in range(9)], "candidates": [], "symbols": []},
        "api/events": {"events": []},
        "api/notifications": {"counts": {}, "items": []},
    }
    monkeypatch.setattr(acceptance, "_active", lambda _unit: "active")
    monkeypatch.setattr(acceptance, "_get", lambda url: payloads[url.split("8765/", 1)[1]])

    result = acceptance.check(root=root, state_dir=state_dir)

    assert result["status"] == "BLOCKED"
    assert "ENDPOINT_SCHEMA_INVALID:api/trades" in result["failures"]


def test_reference_acceptance_blocks_unhashable_decision_roster(monkeypatch, tmp_path):
    import hashlib
    import deploy.reference_acceptance_check as acceptance

    root = tmp_path / "release"
    (root / "analysis").mkdir(parents=True)
    (root / "config").mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    deployment = root / "analysis" / "deployment.json"
    deployment.write_text(json.dumps({
        "schema_version": "three_reference_deployment_v1",
        "deployment_id": "release-1",
        "candidates": [{"candidate_id": "CANDIDATE_A", "candidate_version": "v1",
                        "bundle_hash": "a" * 64}],
        "live_execution_enabled": False,
    }), encoding="utf-8")
    deployment_hash = hashlib.sha256(deployment.read_bytes()).hexdigest()
    activation = root / "config" / "activation.json"
    activation.write_text(json.dumps({
        "schema_version": "shadow_activation_v1", "enabled": True,
        "live_execution_enabled": False, "deployment_id": "release-1",
        "deployment_manifest_sha256": deployment_hash,
    }), encoding="utf-8")
    seed = root / "reference_seed.json"
    seed.write_text('{"seed": true}', encoding="utf-8")
    (root / "release_manifest.json").write_text(json.dumps({
        "schema_version": "three_reference_release_v1", "release_id": "release-1",
        "deployment_manifest": "analysis/deployment.json", "activation_path": "config/activation.json",
        "live_execution_enabled": False,
        "files": [
            {"path": "analysis/deployment.json", "sha256": deployment_hash},
            {"path": "config/activation.json", "sha256": hashlib.sha256(activation.read_bytes()).hexdigest()},
            {"path": "reference_seed.json", "sha256": hashlib.sha256(seed.read_bytes()).hexdigest()},
        ],
        "seed_path": "reference_seed.json", "seed_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    binding = acceptance._release_binding(root)
    payloads = {
        "status": {
            "live_execution_enabled": False, "live_execution_state": "DISABLED", "entry_gate": {},
            "decision_matrix": [{} for _ in range(3)], "worker": {"heartbeat_status": "FRESH"},
            "notifier": {"heartbeat_status": "FRESH"}, "release_id": binding["release_id"],
            "deployment_id": binding["deployment_id"], "manifest_sha256": binding["deployment_manifest_sha256"],
            "release_manifest_sha256": binding["release_manifest_sha256"],
            "candidate_versions": dict(binding["candidate_versions"]), "bundle_hashes": dict(binding["bundle_hashes"]),
        },
        "api/trades": {"open": [], "pending": [], "closed": []},
        "api/decisions": {"decisions": [], "matrix": [{}], "candidates": [{}], "symbols": ["BTCUSDT"]},
        "api/events": {"events": []}, "api/notifications": {"counts": {}, "items": []},
    }
    monkeypatch.setattr(acceptance, "_active", lambda _unit: "active")
    monkeypatch.setattr(acceptance, "_get", lambda url: payloads[url.split("8765/", 1)[1]])
    result = acceptance.check(root=root, state_dir=state_dir)
    assert result["status"] == "BLOCKED"
    assert "DECISION_CANDIDATE_ROSTER_MISMATCH" in result["failures"]
    assert "DECISION_MATRIX_IDENTITY_INCOMPLETE" in result["failures"]


def test_reference_acceptance_blocks_release_that_declares_live_execution(monkeypatch, tmp_path):
    import deploy.reference_acceptance_check as acceptance

    root = tmp_path / "release"
    root.mkdir()
    (root / "release_manifest.json").write_text(json.dumps({
        "schema_version": "three_reference_release_v1",
        "release_id": "release-1",
        "live_execution_enabled": True,
    }), encoding="utf-8")

    with pytest.raises(ValueError, match="RELEASE_LIVE_EXECUTION_NOT_FALSE"):
        acceptance._release_binding(root)


def test_reference_acceptance_systemctl_failure_is_reported_as_blocked(monkeypatch, tmp_path):
    import deploy.reference_acceptance_check as acceptance

    def fail(*_args, **_kwargs):
        raise OSError("systemctl unavailable")

    monkeypatch.setattr(acceptance.subprocess, "run", fail)

    assert acceptance._active("missing.service") == "unavailable"


def test_deploy_uses_staging_and_does_not_delete_current_release():
    source = (ROOT / "deploy" / "deploy.py").read_text(encoding="utf-8")
    assert "REMOTE_RELEASE_ROOT" in source
    assert "rm -rf ~/live_trading" not in source
    assert "pkill -f live_botv2" not in source
    assert "step_verify_remote(dry_run=" in source
    assert "step_stop_old_bot()" in source
    assert source.rindex("step_verify_remote(dry_run=") < source.rindex("step_stop_old_bot()")


def test_legacy_tmux_deploy_requires_explicit_opt_in(monkeypatch, capsys):
    import deploy.deploy as deployment

    monkeypatch.setattr(sys, "argv", ["deploy.py"])
    assert deployment.main() == 3
    assert "retired tmux flow" in capsys.readouterr().out


def test_remote_verifier_is_relative_to_release_root():
    source = (ROOT / "deploy" / "verify_remote.py").read_text(encoding="utf-8")
    assert "PROJECT_ROOT = Path(__file__).resolve().parent" in source
    assert "Path.home()" not in source


def test_live_deploy_uses_live_boundary_and_never_defaults_environment():
    from deploy.deploy import build_preflight_command

    assert build_preflight_command(dry_run=False, environment="testnet")[1].endswith(
        "live_preflight_check.py"
    )
    assert build_preflight_command(dry_run=False, environment="testnet")[-2:] == [
        "--environment",
        "testnet",
    ]
    with pytest.raises(ValueError):
        build_preflight_command(dry_run=False, environment=None)


def test_staged_release_contains_runtime_import_packages():
    from deploy.deploy import iter_deploy_files

    files = iter_deploy_files()
    relative = {path.relative_to(ROOT).as_posix() for path in files}
    assert "analysis/pipeline_contracts.py" in relative
    assert "analysis/strategy_factory/risk_contract.py" in relative
    assert "analysis/spot_perp_flow_features.py" in relative
    assert "data/candle_clock.py" in relative
    assert "data/stream_archive.py" in relative
    assert "data/historical_loader.py" in relative
    assert "data/historical_snapshot_store.py" in relative
    assert "data/historical_schema.py" in relative
    assert "deploy/shadow_preflight_check.py" in relative
    assert "deploy/shadow_healthcheck.py" in relative
    assert "deploy/requirements-shadow.txt" in relative
    assert "deploy/systemd/release_shadow.py" in relative
    assert "deploy/systemd/tradebot-shadow@.service" in relative
    assert "deploy/telegram_preflight.py" in relative
    assert "deploy/telegram_alert.py" in relative
    assert "live_trading/core/bot.py" in relative
    assert "config/settings.yaml" in relative
    assert not any("fund_research" in path for path in relative)
    assert sum(path.stat().st_size for path in files) < 5 * 1024 * 1024


def test_reference_release_contains_server_acceptance_helper():
    source = (ROOT / "deploy" / "reference_release.py").read_text(encoding="utf-8")
    assert "deploy/reference_acceptance_check.py" in source


def test_isolated_staged_release_passes_remote_verifier(tmp_path, monkeypatch):
    from deploy import deploy
    from deploy.deploy import _declared_shadow_files, build_deploy_archive

    archive = build_deploy_archive(tmp_path / "deploy.tar.gz")
    stage = tmp_path / "release"
    stage.mkdir()
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(stage, filter="data")
    # Test packaging with explicit paused fixtures, not mutable workspace
    # readiness reports or a real candidate's scientific acceptance.
    fixture_root = tmp_path / "control-plane"
    reports = fixture_root / "analysis" / "reports"
    reports.mkdir(parents=True)
    registry = reports / "shadow_paper_candidate_registry.json"
    registry.write_text(json.dumps({"registry_status": "RESEARCH_RESTART_EMPTY",
                                    "active_candidate_count": 0, "candidates": []}), encoding="utf-8")
    for name in ("shadow_paper_runtime_readiness.json", "shadow_paper_four_sleeve_readiness.json"):
        (reports / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(deploy, "ROOT", fixture_root)
    monkeypatch.setattr(deploy, "SHADOW_REGISTRY", registry)
    for source in _declared_shadow_files():
        destination = stage / source.relative_to(fixture_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    shutil.copy2(ROOT / "deploy" / "verify_remote.py", stage / "verify_remote.py")

    result = subprocess.run(
        [sys.executable, "verify_remote.py"],
        cwd=stage,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("missing", ["shadow_paper_runtime_readiness.json", "shadow_paper_four_sleeve_readiness.json"])
def test_staging_still_rejects_missing_readiness_evidence(tmp_path, monkeypatch, missing):
    from deploy import deploy

    reports = tmp_path / "analysis" / "reports"
    reports.mkdir(parents=True)
    registry = reports / "shadow_paper_candidate_registry.json"
    registry.write_text(json.dumps({"registry_status": "RESEARCH_RESTART_EMPTY",
                                    "active_candidate_count": 0, "candidates": []}), encoding="utf-8")
    for name in ("shadow_paper_runtime_readiness.json", "shadow_paper_four_sleeve_readiness.json"):
        if name != missing:
            (reports / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    monkeypatch.setattr(deploy, "SHADOW_REGISTRY", registry)
    with pytest.raises(RuntimeError, match="shadow readiness artifact missing"):
        deploy._declared_shadow_files()


def test_nonempty_staged_shadow_release_includes_validation_snapshot(monkeypatch, tmp_path):
    from analysis.pipeline_contracts import canonical_hash
    from deploy import deploy
    from live_trading.core.shadow_bundle import load_shadow_bundle
    from tests.shadow_bundle_fixture import make_bundle

    run_relative = Path("analysis/runs/staged_candidate")
    bundle_path, bundle = make_bundle(tmp_path / run_relative, "STAGED_NONEMPTY")
    manifest_path = bundle_path.parent / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_relative = (
        bundle_path.parent / "artifacts" / "synthetic_evidence.json"
    ).relative_to(tmp_path).as_posix()
    manifest["run"]["artifacts"][0]["path"] = artifact_relative
    manifest["run"].pop("run_hash", None)
    manifest["run"]["run_hash"] = canonical_hash(manifest["run"])
    manifest["immutable_artifacts"][0]["path"] = artifact_relative
    manifest["immutable_artifact_dir"] = (run_relative / "artifacts").as_posix()
    manifest["manifest_hash"] = canonical_hash({
        "run": manifest["run"],
        "execution_profile": manifest["execution_profile"],
    })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    bundle["artifact_manifest_hash"] = canonical_hash({
        "run": manifest["run"],
        "artifacts": manifest["run"]["artifacts"],
    })
    bundle["bundle_hash"] = canonical_hash(
        {key: value for key, value in bundle.items() if key != "bundle_hash"}
    )
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    report_root = tmp_path / "analysis" / "reports"
    report_root.mkdir(parents=True)
    for filename in (
        "shadow_paper_runtime_readiness.json",
        "shadow_paper_four_sleeve_readiness.json",
    ):
        (report_root / filename).write_text("{}", encoding="utf-8")
    registry_path = report_root / "shadow_paper_candidate_registry.json"
    bundle_relative = bundle_path.relative_to(tmp_path).as_posix()
    registry_path.write_text(json.dumps({
        "candidates": [{
            "candidate_id": bundle["candidate_id"],
            "candidate_version": bundle["candidate_version"],
            "run_id": bundle["run_id"],
            "status": "SHADOW_OBSERVATION_ALLOWED",
            "paper_component": bundle["component"],
            "shadow_bundle": bundle_relative,
        }],
    }), encoding="utf-8")
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    monkeypatch.setattr(deploy, "SHADOW_REGISTRY", registry_path)

    declared = deploy._declared_shadow_files()
    snapshot_path = bundle_path.parent / "validation_snapshot.json"
    assert snapshot_path.resolve() in declared

    stage = tmp_path / "release-stage"
    stage.mkdir()
    for source in declared:
        destination = stage / source.relative_to(tmp_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    loaded = load_shadow_bundle(
        stage / bundle_relative,
        require_unfrozen=False,
        verify_manifest=True,
        root=stage,
    )
    assert loaded["status"] == "SHADOW_OBSERVATION_ALLOWED"


def test_verifier_uses_registry_not_removed_pointer_architecture():
    source = (ROOT / "deploy" / "verify_remote.py").read_text(encoding="utf-8")
    assert "shadow_paper_candidate_registry.json" in source
    assert "validate_shadow_registry" in source
    assert "live_trading.strategies.base" not in source
    assert "live_trading.strategies.indicator_combo" not in source
    assert "strategies" + '" / "active" / "active.json"' not in source


def test_rollback_uses_recorded_release_and_health_requires_main_loop():
    source = (ROOT / "deploy" / "deploy.py").read_text(encoding="utf-8")
    assert "step_record_previous_runtime()" in source
    assert "previous_runtime" in source
    assert "cd ~ && python3 live_trading/live_botv2.py" not in source
    assert "tmux has-session -t bot" in source
    assert "Bot process exists but main loop was not confirmed" in source


def test_rollback_reuses_previous_mode_not_failed_deploy_mode(monkeypatch):
    import deploy.deploy as deployment

    calls = []

    def fake_ssh(command, check=True):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(deployment, "_ssh", fake_ssh)
    previous = deployment.RuntimeTarget(
        release_root="/home/opc/tradebot_releases/previous",
        dry_run=True,
        environment="paper",
    )
    deployment.step_rollback_bot(target=previous)
    assert "--environment paper" in calls[0]
    assert "--live" not in calls[0]
    assert "/home/opc/tradebot_releases/previous" in calls[0]


def test_runtime_metadata_rejects_inconsistent_mode():
    from deploy.deploy import _parse_runtime_target

    with pytest.raises(RuntimeError, match="inconsistent"):
        _parse_runtime_target(
            "/home/opc/tradebot_releases/previous",
            '{"dry_run": true, "environment": "mainnet"}',
        )


def test_live_start_sources_remote_env_and_paper_source_is_optional():
    from deploy.deploy import build_start_command

    live = build_start_command(
        release_root="/home/opc/tradebot_releases/current",
        dry_run=False,
        environment="mainnet",
    )
    paper = build_start_command(
        release_root="/home/opc/tradebot_releases/current",
        dry_run=True,
        environment="paper",
    )
    assert 'test -r "$HOME/.env"' in live
    assert '. "$HOME/.env"' in live
    assert "--environment mainnet --live" in live
    assert 'if [ -r "$HOME/.env" ]' in paper
    assert "--environment paper" in paper
    assert "--live" not in paper


def test_staged_release_links_persistent_logs_and_market_data():
    source = (ROOT / "deploy" / "deploy.py").read_text(encoding="utf-8")
    assert "step_link_shared_runtime()" in source
    assert "REMOTE_SHARED_LOGS" in source
    assert "REMOTE_SHARED_DATA" in source


def test_systemd_release_has_non_activating_install_only_mode():
    source = (ROOT / "deploy" / "systemd" / "release_shadow.py").read_text(encoding="utf-8")
    assert '"--install-only"' in source
    assert "_validate_install_only(target, python_bin)" in source
    assert '["systemctl", "disable", "--now", unit]' in source
    assert "INSTALL_ONLY_OK" in source
    assert 'shutil.chown(writable, user="tradebot", group="tradebot")' in source
    assert "destination.chmod(0o644)" in source
    assert '"tradebot-shadow@.service"' in source
    assert 'src = systemd_dir / unit' in source


def test_install_only_validation_keeps_live_blocked(tmp_path):
    from deploy.systemd.release_shadow import _validate_install_only

    release = tmp_path / "release"
    for relative in (
        "live_trading/live_botv2.py",
        "live_trading/core/shadow_bundle.py",
        "analysis/pipeline_contracts.py",
    ):
        path = release / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    freeze = release / "config" / "pipeline_freeze.json"
    freeze.parent.mkdir(parents=True, exist_ok=True)
    freeze.write_text('{"allow_live_orders": true}', encoding="utf-8")

    with pytest.raises(RuntimeError, match="allow_live_orders=false"):
        _validate_install_only(release, Path(sys.executable))
