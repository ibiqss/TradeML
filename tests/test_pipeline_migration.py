import json

from analysis.strategy_factory.migrate_pipeline_artifacts import build_migration_report


def test_legacy_migration_report_only_accepts_explicit_evidence_bundle(tmp_path):
    reports = tmp_path / "analysis" / "reports"
    reports.mkdir(parents=True)
    (reports / "shadow_paper_candidate_registry.json").write_text(
        json.dumps({"candidates": [
            {"candidate_id": "GOOD", "candidate_version": "v1", "paper_component": "sleeve", "side": "LONG", "timeframe": "1h", "status": "SHADOW_READY", "evidence_bundle": "analysis/reports/good.json"},
            {"candidate_id": "LEGACY", "paper_component": "sleeve", "side": "LONG", "timeframe": "1h", "status": "SHADOW_READY"},
        ]}),
        encoding="utf-8",
    )
    (reports / "good.json").write_text(json.dumps({"schema_version": "evidence_v1"}), encoding="utf-8")
    report = build_migration_report(tmp_path)
    statuses = {row["candidate_id"]: row["status"] for row in report["candidates"]}
    assert statuses == {"GOOD": "MIGRATABLE", "LEGACY": "LEGACY_UNRESOLVED"}
