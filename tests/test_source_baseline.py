import subprocess

import pytest

from tools.prepare_source_baseline import source_plan, verify_plan, verify_staged_plan


def _repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    return tmp_path


def test_source_plan_excludes_data_reports_archive_secrets_and_does_not_stage(tmp_path):
    root = _repo(tmp_path)
    for name in ("tests/test_ş.py", "data/update_historical.py", "data/raw.parquet", "analysis/reports/old.md",
                 "analysis/equity_research/reports/old.md", "analysis/research_protocol/plans/plan.json", "archive/old.py", ".env"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    plan = source_plan(root)
    assert {row["path"] for row in plan["files"]} == {"tests/test_ş.py", "data/update_historical.py"}
    assert plan["push_allowed"] is False
    assert not subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=root, check=True,
                              capture_output=True).stdout
    verify_plan(plan, root)
    (root / "tests/test_ş.py").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="roster changed"):
        verify_plan(plan, root)


def test_source_plan_preserves_existing_staged_work(tmp_path):
    root = _repo(tmp_path)
    (root / "README.md").write_text("fixture", encoding="utf-8")
    subprocess.run(["git", "add", "--", "README.md"], cwd=root, check=True, capture_output=True)
    with pytest.raises(ValueError, match="staged work"):
        source_plan(root)


@pytest.mark.parametrize("raw", ["api_key = 'abcdefghijklmnopqrstuvwxyz123456'", "api_key: abcdefghijklmnopqrstuvwxyz123456", "-----BEGIN OPENSSH " + "PRIVATE KEY-----"])
def test_source_plan_blocks_possible_credentials_without_exposing_the_value(tmp_path, raw):
    root = _repo(tmp_path)
    (root / "tests").mkdir()
    (root / "tests/unsafe.py").write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="possible literal credential") as error:
        source_plan(root)
    assert raw not in str(error.value)


def test_source_baseline_preserves_bytes_under_windows_autocrlf(tmp_path):
    root = _repo(tmp_path)
    (root / "README.md").write_bytes(b"current\r\nsource\r\n")
    (root / ".gitattributes").write_bytes(b"* -text\n")
    plan = source_plan(root)
    subprocess.run(["git", "-c", "core.autocrlf=true", "add", "--", ".gitattributes", "README.md"],
                   cwd=root, check=True, capture_output=True)
    blob = subprocess.run(["git", "show", ":README.md"], cwd=root, check=True, capture_output=True).stdout
    assert blob == (root / "README.md").read_bytes()
    verify_staged_plan(plan, root)
    (root / "README.md").write_bytes(b"changed\r\n")
    with pytest.raises(ValueError, match="source changed"):
        verify_staged_plan(plan, root)


def test_index_verification_refuses_out_of_scope_data(tmp_path):
    root = _repo(tmp_path)
    (root / "README.md").write_text("source", encoding="utf-8")
    (root / "raw.parquet").write_text("data", encoding="utf-8")
    plan = source_plan(root)
    subprocess.run(["git", "add", "--", "README.md", "raw.parquet"], cwd=root, capture_output=True, check=True)
    with pytest.raises(ValueError, match="outside the authorized"):
        verify_staged_plan(plan, root)
