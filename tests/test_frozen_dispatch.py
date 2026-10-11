"""Frozen-code dispatch: drift detection and tag discovery for registered code pins."""
import hashlib
import subprocess

import pytest

from analysis.strategy_factory import frozen_dispatch as fd


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _registration(pins):
    return {"plan": {"experiment_id": "x_v1", "inputs": [
        {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "role": "code"} for path, data in pins.items()]
        + [{"path": "data/a.parquet", "sha256": "0" * 64, "role": "data"}]}}


@pytest.fixture()
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/a.py").write_bytes(b"A = 1\n")
    (tmp_path / "pkg/b.py").write_bytes(b"B = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "v1")
    _git(tmp_path, "tag", "source-v1")
    return tmp_path


def test_no_drift_when_the_tree_matches_the_pins(repo):
    registration = _registration({"pkg/a.py": b"A = 1\n", "pkg/b.py": b"B = 1\n"})
    assert fd.code_drift(repo, registration) == []


def test_drift_is_detected_and_the_matching_tag_is_found(repo):
    registration = _registration({"pkg/a.py": b"A = 1\n", "pkg/b.py": b"B = 1\n"})
    (repo / "pkg/a.py").write_bytes(b"A = 2\n")
    _git(repo, "commit", "-qam", "v2")
    _git(repo, "tag", "source-v2")
    assert fd.code_drift(repo, registration) == ["pkg/a.py"]
    assert fd.source_tag(repo, registration) == "source-v1"


def test_no_tag_reproduces_unknown_pins(repo):
    registration = _registration({"pkg/a.py": b"A = 3\n"})
    assert fd.source_tag(repo, registration) is None


def test_only_governed_registered_actions_dispatch():
    assert {"execute", "rule-chain", "rule-controls", "rule-gates", "rule-forward"} == set(fd.REGISTERED_ACTIONS)
    assert fd.registration_for_request(None, "register", {"registration": {}}) is None
