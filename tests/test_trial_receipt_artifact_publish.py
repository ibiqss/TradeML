import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from analysis.strategy_factory import trial_receipts as store


def test_root_relative_artifact_publish_is_complete_and_no_replace(tmp_path):
    evidence = tmp_path / "evidence"
    payload = b"complete artifact bytes\x00\xff"

    reference = store.publish_root_relative_artifact(tmp_path, "evidence/result.bin", payload)

    assert reference == {
        "path": "evidence/result.bin",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    assert (evidence / "result.bin").read_bytes() == payload
    with pytest.raises(FileExistsError):
        store.publish_root_relative_artifact(tmp_path, "evidence/result.bin", b"replacement")
    assert (evidence / "result.bin").read_bytes() == payload


@pytest.mark.parametrize("relative_path", ["../outside.bin", "/absolute.bin", "a//b", "a/./b", r"a\b", ".ssh/key"])
def test_artifact_paths_must_be_canonical_and_non_secret(tmp_path, relative_path):
    with pytest.raises(ValueError):
        store.publish_root_relative_artifact(tmp_path, relative_path, b"payload")


def test_read_root_relative_artifact_hashes_the_exact_bytes(tmp_path):
    payload = b"raw bytes, including whitespace\n\x00"
    (tmp_path / "result.bin").write_bytes(payload)

    reference, actual = store.read_root_relative_artifact(tmp_path, "result.bin")

    assert actual == payload
    assert reference == {"path": "result.bin", "sha256": hashlib.sha256(payload).hexdigest()}
    with pytest.raises(ValueError, match="secret path"):
        store.read_root_relative_artifact(tmp_path, ".env.private/key")
    with pytest.raises(FileNotFoundError):
        store.read_root_relative_artifact(tmp_path, "missing/result.bin")
    with pytest.raises(FileNotFoundError):
        store.read_root_relative_artifact(tmp_path, "missing.bin")


def test_verified_artifact_integrity_errors_are_distinct_from_json_validation(tmp_path):
    artifact = tmp_path / "result.json"
    malformed_json = b"{not-json"
    artifact.write_bytes(malformed_json)
    reference = {
        "path": "result.json",
        "sha256": hashlib.sha256(malformed_json).hexdigest(),
    }

    with pytest.raises(ValueError) as malformed:
        store._root_json_artifact(tmp_path, reference, label="test artifact")
    assert type(malformed.value) is ValueError

    bad_hash_reference = {**reference, "sha256": "0" * 64}
    with pytest.raises(store.ArtifactIntegrityError, match="SHA-256 mismatch"):
        store._root_verified_bytes(tmp_path, bad_hash_reference, label="test artifact")

    with pytest.raises(store.ArtifactIntegrityError, match="root"):
        store._root_verified_bytes(
            tmp_path / "missing-root",
            reference,
            label="test artifact",
        )


def test_verified_artifact_reader_fails_closed_on_ancestor_redirect(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    outside = tmp_path / "outside"
    evidence.mkdir()
    outside.mkdir()
    payload = b'{"same_bytes_outside_root":true}'
    (evidence / "result.json").write_bytes(payload)
    (outside / "result.json").write_bytes(payload)
    reference = {
        "path": "evidence/result.json",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    safe_open = store._read_root_relative_bytes

    def swap_parent_then_open(root_path, parts, label):
        evidence.rename(tmp_path / "evidence-original")
        try:
            evidence.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"directory symlinks unavailable for redirect test: {exc}")
        return safe_open(root_path, parts, label)

    monkeypatch.setattr(store, "_read_root_relative_bytes", swap_parent_then_open)
    with pytest.raises(store.ArtifactIntegrityError):
        store._root_verified_bytes(tmp_path, reference, label="redirected artifact")
    assert (outside / "result.json").read_bytes() == payload


def _install_directory_redirect(root, original_name, outside):
    original = root / original_name
    moved = root / f"{original_name}-original"
    original.rename(moved)
    try:
        original.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable for redirect test: {exc}")
    return moved


def test_publish_rejects_preexisting_directory_redirect(tmp_path):
    evidence = tmp_path / "evidence"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.bin").write_bytes(b"outside")
    try:
        evidence.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable for redirect test: {exc}")

    with pytest.raises((OSError, ValueError)):
        store.publish_root_relative_artifact(tmp_path, "evidence/escaped.bin", b"payload")
    with pytest.raises(ValueError, match="unsafe|escapes|reparse"):
        store.read_root_relative_artifact(tmp_path, "evidence/escaped.bin")
    assert not (outside / "escaped.bin").exists()
    assert (outside / "victim.bin").read_bytes() == b"outside"


@pytest.mark.skipif(os.name != "nt", reason="Windows directory junction coverage")
def test_publish_rejects_preexisting_windows_junction(tmp_path):
    junction = tmp_path / "evidence-junction"
    outside = tmp_path / "outside"
    outside.mkdir()
    created = subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(outside)],
        capture_output=True,
        text=True,
        check=False,
    )
    if created.returncode != 0:
        pytest.skip(f"could not create a temporary directory junction: {created.stderr or created.stdout}")
    try:
        with pytest.raises((OSError, ValueError)):
            store.publish_root_relative_artifact(
                tmp_path,
                "evidence-junction/escaped.bin",
                b"must not be written through a junction",
            )
        assert not (outside / "escaped.bin").exists()
    finally:
        # Remove only the junction entry; never recurse through its target.
        os.rmdir(junction)


def test_publish_stays_anchored_after_ancestor_directory_swap(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    outside = tmp_path / "outside"
    evidence.mkdir()
    outside.mkdir()
    payload = b"published through the opened directory handle"
    publish_at_handle = store._publish_at_verified_directory
    swap_state = {"swapped": False, "blocked": False, "moved": None}

    def swap_then_publish(parent, leaf, data):
        try:
            moved = evidence.rename(tmp_path / "evidence-original")
        except OSError:
            if os.name != "nt":
                raise
            swap_state["blocked"] = True
            return publish_at_handle(parent, leaf, data)
        try:
            evidence.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"directory symlinks unavailable for race test: {exc}")
        swap_state["swapped"] = True
        swap_state["moved"] = moved
        return publish_at_handle(parent, leaf, data)

    monkeypatch.setattr(store, "_publish_at_verified_directory", swap_then_publish)
    if os.name == "nt":
        reference = store.publish_root_relative_artifact(tmp_path, "evidence/result.bin", payload)
        assert swap_state["blocked"]
        assert not swap_state["swapped"]
        assert reference == {
            "path": "evidence/result.bin",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        assert (evidence / "result.bin").read_bytes() == payload
    else:
        with pytest.raises(ValueError, match="unsafe|escapes|reparse|regular"):
            store.publish_root_relative_artifact(tmp_path, "evidence/result.bin", payload)
        assert swap_state["swapped"]
        assert (swap_state["moved"] / "result.bin").read_bytes() == payload
    assert not (outside / "result.bin").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX hard-link crash boundary")
def test_publish_recovers_linked_staging_file_after_process_crash(tmp_path):
    script = """
import os
import sys
from pathlib import Path
from analysis.strategy_factory import trial_receipts as store

root = Path(sys.argv[1])
parent = store._open_root_relative_parent(root, ())
unlink = os.unlink
def crash_at_staging_unlink(path, *args, **kwargs):
    if isinstance(path, str) and path.startswith('.artifact.') and path.endswith('.tmp'):
        os._exit(73)
    return unlink(path, *args, **kwargs)
os.unlink = crash_at_staging_unlink
store._publish_at_verified_directory(parent, 'result.bin', b'crash-boundary-payload')
os._exit(74)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert completed.returncode == 73, completed.stderr
    target = tmp_path / "result.bin"
    staging = list(tmp_path.glob(".artifact.*.tmp"))
    assert len(staging) == 1
    assert target.stat().st_nlink == 2
    assert staging[0].stat().st_ino == target.stat().st_ino

    with pytest.raises(FileExistsError):
        store.publish_root_relative_artifact(tmp_path, "result.bin", b"crash-boundary-payload")

    assert list(tmp_path.glob(".artifact.*.tmp")) == []
    assert target.stat().st_nlink == 1
    reference, actual = store.read_root_relative_artifact(tmp_path, "result.bin")
    assert actual == b"crash-boundary-payload"
    assert reference["sha256"] == hashlib.sha256(actual).hexdigest()


def _valid_registration():
    plan = {
        "experiment_id": "dispatch_lock_test",
        "selection": {"max_trials": 1},
        "evaluated_periods": [
            {
                "period_id": "evaluation",
                "start": "2025-01-01",
                "end": "2025-06-30",
                "previously_seen": False,
            }
        ],
    }
    unsigned = {
        "schema_version": "research_registration_v2",
        "plan": plan,
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    return {**unsigned, "registration_hash": store._digest(unsigned)}


def test_trial_dispatch_locks_are_distinct_from_each_other_and_store_lock(tmp_path):
    registration = _valid_registration()

    with store.trial_dispatch_lock(tmp_path, registration, "trial/one"):
        with store.trial_dispatch_lock(tmp_path, registration, "trial/two"):
            pass

    assert (tmp_path / "analysis" / "research_protocol" / "trial_dispatch_locks").is_dir()
    assert not (tmp_path / "analysis" / "research_protocol" / "trial_receipts_v2").exists()
