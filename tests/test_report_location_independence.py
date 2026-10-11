"""Published reports must not depend on where the repository lives (frozen-source worktrees re-publish them)."""
import posixpath
import re

from tests.test_rule_program_pipeline import rule_plan


def test_terminal_report_markdown_has_no_absolute_root_and_links_resolve(tmp_path):
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    plan = rule_plan(tmp_path)
    path = gov.register(plan, tmp_path)
    reference = dict(path=path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(path))
    runner.run_registered_trial(tmp_path, reference, "fixed_rules")
    report = publish_terminal_report(tmp_path, reference)
    parent = gov._read_verified_json(tmp_path, report["report_artifact"])
    markdown_ref = parent["human_report"] if isinstance(parent.get("human_report"), dict) else None
    markdown_path = (markdown_ref["path"] if markdown_ref else
                     posixpath.join(posixpath.dirname(report["report_artifact"]["path"]), "research_report.md"))
    text = (tmp_path / markdown_path).read_text(encoding="utf-8")
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
    links = re.findall(r"\]\(([^)]+)\)", text)
    assert links
    for link in links:
        assert (tmp_path / posixpath.dirname(markdown_path) / link).resolve().is_file(), link
