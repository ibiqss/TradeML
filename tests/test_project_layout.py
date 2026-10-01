from pathlib import Path

import hashlib
from types import SimpleNamespace

import pytest

from tools.verify_layout import _classify, build_git_inventory, build_inventory


def test_layout_classifies_canonical_boundaries():
    assert _classify(Path("analysis/generated/regime_completion/report.json")) == "generated_research_scratch"
    assert _classify(Path("analysis/runs/example/artifacts/trades.parquet")) == "immutable_research_runs"
    assert _classify(Path("logs/runtime/shadow_paper_1h/runtime_store.sqlite3")) == "durable_runtime_evidence"
    assert _classify(Path("analysis/strategy_factory/ideas/README.md")) == "research_source"
    assert _classify(Path("README.md")) == "repository_metadata"


def test_layout_inventory_is_read_only(tmp_path):
    (tmp_path / "analysis" / "runs" / "run-1").mkdir(parents=True)
    (tmp_path / "analysis" / "runs" / "run-1" / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "README.md").write_text("test", encoding="utf-8")
    before = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*"))

    inventory = build_inventory(tmp_path)

    after = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*"))
    assert before == after
    assert inventory["read_only"] is True
    assert inventory["counts_by_role"]["immutable_research_runs"] == 1
    assert inventory["warnings"]


def test_layout_reports_legacy_timeframe_paths_without_scanning_report_text(tmp_path):
    (tmp_path / "analysis" / "reports").mkdir(parents=True)
    (tmp_path / "analysis" / "reports" / "old_15m_scan.json").write_text(
        '{"note": "15m is historical prose"}', encoding="utf-8"
    )
    (tmp_path / "archive" / "research_legacy_15m").mkdir(parents=True)
    (tmp_path / "archive" / "research_legacy_15m" / "old_15m_scan.json").write_text(
        "{}", encoding="utf-8"
    )

    inventory = build_inventory(tmp_path)

    assert inventory["legacy_timeframe_paths"] == [
        "analysis/reports/old_15m_scan.json"
    ]


def test_legacy_readiness_audit_cannot_overwrite_canonical_snapshot():
    source = (
        Path(__file__).resolve().parents[1]
        / "analysis"
        / "strategy_factory"
        / "shadow_paper_four_sleeve_readiness.py"
    ).read_text(encoding="utf-8")
    assert "tools/refresh_shadow_readiness.py" in source
    assert "legacy_shadow_paper_four_sleeve_readiness_v2.json" in source
    assert 'Path("analysis/reports/shadow_paper_four_sleeve_readiness.json")' not in source


@pytest.mark.parametrize("path,role", [
    ("analysis/research_protocol/plans/run/plan.json", "registered_research_plans"),
    ("analysis/research_protocol/registrations/run/registration.json", "immutable_research_registrations"),
    ("analysis/research_protocol/trial_results_v2/run/receipt/result.json", "durable_research_evidence"),
    ("analysis/research_protocol/reports_v2/run/seal/research_report.json", "durable_research_evidence"),
    ("requirements-validation.txt", "repository_metadata"),
    ("deploy/releases/release/manifest.json", "release_artifacts"),
    ("tradebot-shadow-install-example.tar.gz", "release_artifacts"),
    ("work/verification/test.xml", "local_verification_evidence"),
])
def test_layout_distinguishes_v2_evidence_from_source_and_scratch(path, role):
    assert _classify(Path(path)) == role


def test_layout_skips_local_environments_and_caches_without_deleting_them(tmp_path):
    for name in (".venv", "venv", ".runtime", ".codex_tmp", ".hypothesis", "node_modules"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "old_15m_library.py").write_text("# keep me", encoding="utf-8")
    (tmp_path / "requirements-validation.txt").write_text("pytest", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=not-read", encoding="utf-8")
    before = sorted(str(path) for path in tmp_path.rglob("*"))
    inventory = build_inventory(tmp_path)
    assert sorted(str(path) for path in tmp_path.rglob("*")) == before
    assert "unclassified_root" not in inventory["counts_by_role"]
    assert inventory["root_files_outside_contract"] == []
    assert inventory["legacy_timeframe_paths"] == []


def test_layout_does_not_follow_an_external_directory_link(tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    (external / "evidence.json").write_text("{}", encoding="utf-8")
    root = tmp_path / "workspace"
    root.mkdir()
    try:
        (root / "data").symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("host does not grant symlink creation")
    assert build_inventory(root)["counts_by_role"] == {}


def test_git_inventory_fingerprints_source_not_secrets_or_data(tmp_path, monkeypatch):
    import tools.verify_layout as layout

    (tmp_path / "tools").mkdir()
    source = tmp_path / "tools" / "new source.py"
    source.write_bytes(b"# source\n")
    (tmp_path / ".env").write_text("SECRET=not-read", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "capture.html").write_text("raw payload", encoding="utf-8")
    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=b"?? tools/new source.py\0?? .env\0?? data/capture.html\0", stderr=b"")
    monkeypatch.setattr(layout.subprocess, "run", fake_run)
    inventory = build_git_inventory(tmp_path)
    assert inventory["status"] == "DIRTY"
    assert inventory["untracked_active_sources"] == ["tools/new source.py"]
    assert inventory["entries"][0]["sha256"] == hashlib.sha256(b"# source\n").hexdigest()
    assert all("sha256" not in row for row in inventory["entries"][1:])
    assert "core.longpaths=true" in calls[0][0]
    assert "-z" in calls[0][0]
    assert inventory["read_only"] is True


def test_git_inventory_consumes_rename_pair_without_misreading_old_path(tmp_path, monkeypatch):
    import tools.verify_layout as layout

    monkeypatch.setattr(layout.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout=b"R  tools/new.py\0tools/old.py\0 D archive/old.json\0", stderr=b""))
    inventory = build_git_inventory(tmp_path)
    assert len(inventory["entries"]) == 2
    assert inventory["entries"][0]["previous_path"] == "tools/old.py"
    assert inventory["entries"][1]["role"] == "frozen_history"


def test_git_inventory_reports_unavailable_vcs_not_a_false_clean_tree(tmp_path, monkeypatch):
    import tools.verify_layout as layout

    monkeypatch.setattr(layout.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=128, stdout=b"", stderr=b"not a repository"))
    assert build_git_inventory(tmp_path)["status"] == "UNAVAILABLE"
