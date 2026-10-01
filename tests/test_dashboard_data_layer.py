import json
from pathlib import Path

import pandas as pd

from dashboard_web.data_layer import DashboardIndex


def _seed_dashboard_root(root: Path) -> DashboardIndex:
    reports = root / "analysis" / "reports"
    runtime = root / "logs" / "runtime" / "shadow_paper_5m"
    reports.mkdir(parents=True)
    runtime.mkdir(parents=True)
    (root / "config").mkdir(parents=True)
    (root / "config" / "live_approval.json").write_text(json.dumps({"status": "DISABLED"}), encoding="utf-8")
    registry = {
        "schema_version": "registry_test_v1",
        "candidates": [{
            "candidate_id": "TEST_CANDIDATE",
            "sleeve": "sideways_long",
            "paper_component": "sideways_long::test::5m",
            "side": "LONG",
            "timeframe": "5m",
            "status": "SHADOW_READY",
            "evidence_bundle": "analysis/reports/test_bundle.json",
        }],
    }
    (reports / "shadow_paper_candidate_registry.json").write_text(json.dumps(registry), encoding="utf-8")
    bundle = {
        "schema_version": "bundle_test_v1",
        "candidate_id": "TEST_CANDIDATE",
        "component": "sideways_long::test::5m",
        "canonical_research": {"last120": {"trades": 12, "profit_factor": 1.8, "total_pnl_bps": 220.0}},
        "checks": {"shadow_signal_parity": True, "monte_carlo_pass": False},
    }
    (reports / "test_bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    events = [
        {"ts": "2026-08-01T00:00:00+00:00", "event_type": "signal_decision", "symbol": "SOL/USDT", "decision_state": "signal_none", "shadow_decision": {"signal": "LONG", "reason": "test"}},
        {"ts": "2026-08-01T00:01:00+00:00", "event_type": "research_paper_signal_queued", "symbol": "SOL/USDT", "side": "LONG"},
    ]
    (runtime / "decision_ledger.jsonl").write_text("\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8")
    return DashboardIndex(root)


def test_index_is_idempotent_and_exposes_candidate_evidence(tmp_path):
    index = _seed_dashboard_root(tmp_path)
    first = index.ensure_index(force=True)
    second = index.ensure_index()
    assert first["rebuilt"] is True
    assert second["rebuilt"] is False

    result = index.candidate("TEST_CANDIDATE")
    assert result is not None
    assert result["data"]["candidate"]["status"] == "SHADOW_READY"
    assert any(item["path"] == "analysis/reports/test_bundle.json" for item in result["data"]["evidence"])
    assert any(item["name"] == "Shadow Signal Parity" and item["status"] == "PASS" for item in result["data"]["gates"])
    assert any(item["name"] == "Monte Carlo Pass" and item["status"] == "FAIL" for item in result["data"]["gates"])


def test_candidate_filters_and_audit_events(tmp_path):
    index = _seed_dashboard_root(tmp_path)
    items = index.candidates({"sleeve": "sideways_long", "side": "LONG"})["data"]["items"]
    assert [item["candidate_id"] for item in items] == ["TEST_CANDIDATE"]

    events = index.audit_events({"runtime": "shadow_paper_5m", "event_type": "signal_decision", "limit": 5})["data"]["items"]
    assert len(events) == 1
    assert events[0]["side"] == "LONG"
    assert events[0]["payload"]["symbol"] == "SOL/USDT"
    page = index.audit_events({"runtime": "shadow_paper_5m", "limit": "not-a-number", "offset": "not-a-number"})["data"]
    assert page["offset"] == 0
    assert page["limit"] == 100
    assert page["total"] == 2


def test_data_health_reports_missing_sources(tmp_path):
    index = _seed_dashboard_root(tmp_path)
    health = index.data_health()
    assert health["schema_version"] == "dashboard_read_model_v1"
    assert "artifacts" in health["data"]
    # Position state is intentionally absent from this fixture.
    assert any("position_state.json" in warning for warning in health["warnings"])


def test_declared_parquet_ledger_is_used_without_substring_contamination(tmp_path):
    index = _seed_dashboard_root(tmp_path)
    ledger = tmp_path / "analysis" / "reports" / "test_trades.parquet"
    pd.DataFrame({
        "candidate_id": ["TEST_CANDIDATE"],
        "candidate_version": ["v1"],
        "component": ["sideways_long::test::5m"],
        "signal_time": pd.to_datetime(["2026-08-01T00:00:00Z"]),
        "net_return_bps": [125.0],
        "symbol": ["SOL/USDT"],
        "side": ["LONG"],
    }).to_parquet(ledger, index=False)
    registry = json.loads((tmp_path / "analysis" / "reports" / "shadow_paper_candidate_registry.json").read_text(encoding="utf-8"))
    registry["candidates"][0]["candidate_version"] = "v1"
    registry["candidates"][0]["evidence_files"] = ["analysis/reports/test_trades.parquet"]
    (tmp_path / "analysis" / "reports" / "shadow_paper_candidate_registry.json").write_text(json.dumps(registry), encoding="utf-8")
    result = index.candidate("TEST_CANDIDATE")
    visuals = result["data"]["visuals"]
    assert visuals["trade_count"] == 1
    assert visuals["trades"][0]["return_pct"] == 1.25
