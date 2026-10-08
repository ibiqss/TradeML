import pytest

from analysis.strategy_factory import research_governance as gov
from scripts.capture_registered_source import capture
from tests.test_registered_trial_runner import _registered_plan


def test_source_backup_is_immutable_idempotent_and_preserves_hash(tmp_path):
    plan = _registered_plan(tmp_path)
    registration = gov.register(plan, tmp_path)
    first = capture(tmp_path, registration)
    assert capture(tmp_path, registration) == first
    manifest = gov._read_verified_json(tmp_path, first)
    assert manifest["status"] == "PROVENANCE_BACKUP_NOT_ACCEPTANCE"
    assert manifest["sources"]
    for row in manifest["sources"]:
        assert row["snapshot"]["sha256"] == row["original_reference"]["sha256"]
        gov.reference(tmp_path, row["snapshot"])
    source = tmp_path / manifest["sources"][0]["original_reference"]["path"]
    source.write_bytes(source.read_bytes() + b"source drift")
    with pytest.raises(ValueError):
        capture(tmp_path, registration)
    for row in manifest["sources"]:
        gov.reference(tmp_path, row["snapshot"])


def test_non_python_code_role_cannot_be_copied_into_source_backup(tmp_path):
    plan = _registered_plan(tmp_path)
    target = tmp_path / "not_source.json"
    target.write_text('{"diagnostic": true}', encoding="utf-8")
    plan["inputs"].append(dict(path=target.name, sha256=gov.file_hash(target), role="code"))
    registration = gov.register(plan, tmp_path)
    with pytest.raises(ValueError, match="public Python"):
        capture(tmp_path, registration)
