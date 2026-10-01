import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from analysis.strategy_factory.research_paper_incubation_monitor_2026 import (
    FROZEN_CANDIDATE_ID,
    classify_incubation,
    summarize_runtime_paper,
    live_promotion_preconditions,
)


def test_classify_waits_when_preflight_passes_but_no_runtime_ledger():
    result = classify_incubation(
        {"pass": True},
        {
            "decision_ledger_exists": False,
            "research_context_errors": 0,
            "research_paper_errors": 0,
            "closed_trades": 0,
        },
    )

    assert result["state"] == "PAPER_INCUBATION_WAITING_FOR_RUNTIME_EVIDENCE"


def test_classify_blocks_runtime_context_errors():
    result = classify_incubation(
        {"pass": True},
        {
            "decision_ledger_exists": True,
            "research_context_errors": 1,
            "research_paper_errors": 0,
            "closed_trades": 10,
            "signal_decisions": 100,
            "paper_total_pnl_pct": 10.0,
        },
    )

    assert result["state"] == "PAPER_INCUBATION_BLOCKED_RUNTIME_ERRORS"


def test_classify_blocks_invalid_frozen_risk_contract_signal():
    result = classify_incubation(
        {"pass": True},
        {
            "decision_ledger_exists": True,
            "research_context_errors": 0,
            "research_paper_errors": 0,
            "critical_contract_ignored_signals": 1,
        },
    )

    assert result["state"] == "PAPER_INCUBATION_BLOCKED_CONTRACT_VIOLATION"


def test_classify_blocks_stale_runtime_instead_of_claiming_it_is_waiting():
    result = classify_incubation(
        {"pass": True},
        {
            "decision_ledger_exists": True,
            "research_context_errors": 0,
            "research_paper_errors": 0,
            "critical_contract_ignored_signals": 0,
            "runtime_stale": True,
            "runtime_activity_age_seconds": 900,
        },
    )

    assert result["state"] == "PAPER_INCUBATION_BLOCKED_RUNTIME_STALE"


def test_live_promotion_preconditions_never_arm_execution(monkeypatch):
    class Config:
        research_live_execution_enabled = False

    monkeypatch.setattr(
        "analysis.strategy_factory.research_paper_incubation_monitor_2026.BotConfig.from_project_config",
        lambda _root: Config(),
    )
    monkeypatch.setattr(
        "analysis.strategy_factory.research_paper_incubation_monitor_2026._load_json",
        lambda _path: {"status": "PASS"},
    )

    result = live_promotion_preconditions(
        {"state": "PAPER_INCUBATION_FORWARD_SAMPLE_PASS_RESEARCH_ONLY"}
    )

    assert result["state"] == "LIVE_OPERATOR_REVIEW_REQUIRED"
    assert result["checks"]["operator_arming_disabled"] is True


def test_summarize_runtime_paper_counts_events_and_closed_trades(tmp_path: Path):
    ledger = tmp_path / "decision_ledger.jsonl"
    rows = [
        {"event_type": "signal_decision"},
        {"event_type": "research_paper_signal_queued"},
        {"event_type": "research_paper_entry"},
        {"event_type": "research_paper_exit"},
    ]
    ledger.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    (tmp_path / "research_paper_state.json").write_text(
        json.dumps(
            {
                "pending": None,
                "open": None,
                "trades": [
                    {"candidate_id": FROZEN_CANDIDATE_ID, "pnl_pct": 5.0},
                    {"candidate_id": FROZEN_CANDIDATE_ID, "pnl_pct": -2.0},
                ],
            }
        ),
        encoding="utf-8",
    )

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    summary = summarize_runtime_paper(tmp_path, now=now)

    assert summary["signal_decisions"] == 1
    assert summary["paper_entries"] == 1
    assert summary["paper_exits"] == 1
    assert summary["closed_trades"] == 2
    assert summary["paper_total_pnl_pct"] == 3.0


def test_summarize_runtime_paper_prefers_fresh_heartbeat_to_file_mtime(tmp_path: Path):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    (tmp_path / "decision_ledger.jsonl").write_text(
        json.dumps(
            {
                "event_type": "research_paper_runtime_heartbeat",
                "ts": (now - timedelta(seconds=30)).isoformat(),
            }
        ),
        encoding="utf-8",
    )

    summary = summarize_runtime_paper(tmp_path, now=now)

    assert summary["runtime_activity_source"] == "heartbeat"
    assert summary["runtime_stale"] is False
