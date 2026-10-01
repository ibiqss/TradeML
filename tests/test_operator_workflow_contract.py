"""Keep the operator entry point and curated test coverage from drifting."""
from pathlib import Path
import re
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _matrix_paths():
    source = (ROOT / "scripts/run_test_matrix.ps1").read_text(encoding="utf-8")
    suites = {}
    for name, body in re.findall(r"(?m)^\s*(\w+)\s*=\s*@\(([^\n]*)\)", source):
        suites[name] = set(re.findall(r'"(tests[^\"]*)"', body))
    for name, body in re.findall(r"\$suites\.(\w+)\s*\+=\s*@\(([^\n]*)\)", source):
        suites[name].update(re.findall(r'"(tests[^\"]*)"', body))
    return suites


def test_curated_matrix_does_not_omit_registered_pipeline_tests():
    suites = _matrix_paths()
    assert {"research", "governance", "smoke", "all"} <= suites.keys()
    registered = {path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").glob("test_registered_*.py")}
    assert registered <= suites["research"] | suites["governance"]
    assert "tests/test_operator_workflow_contract.py" in suites["smoke"]
    assert suites["all"] == {"tests"}
    for name, paths in suites.items():
        assert paths, name
        assert all((ROOT / path).exists() for path in paths), name


@pytest.mark.parametrize("relative", ["README.md", "docs/research/README.md", "docs/RESEARCH_PROTOCOL.md"])
def test_operator_docs_share_the_v2_execution_and_evidence_root(relative):
    source = (ROOT / relative).read_text(encoding="utf-8")
    assert "research_governance execute" in source
    assert "registered_trial_reporting" in source
    assert "analysis/research_protocol" in source
    assert "Her deneme başlamadan önce `claim` CLI çağrısı yapılır." not in source


def test_hygiene_does_not_hide_authoritative_sources_or_v2_evidence():
    visible = [
        "analysis/strategy_factory/registered_trial_runner.py",
        "analysis/strategy_factory/registered_trial_reporting.py",
        "tests/test_registered_trial_reporting.py",
        "analysis/research_protocol/plans/example.json",
        "analysis/research_protocol/registrations/example/registration.json",
        "analysis/research_protocol/trial_receipts_v2/example/receipt.json",
        "analysis/research_protocol/reports_v2/example/research_report.json",
    ]
    ignored = [".env", ".venv/example.py", ".test_artifacts/example.xml", "work/verification/example.xml"]
    result = subprocess.run(
        ["git", "-c", "core.excludesfile=", "check-ignore", "--no-index", "--stdin", "-z"],
        cwd=ROOT, input="\0".join(visible + ignored) + "\0",
        text=True, capture_output=True, check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    assert set(result.stdout.rstrip("\0").split("\0")) == set(ignored)
