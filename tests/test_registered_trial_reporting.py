from __future__ import annotations

import pytest
from pathlib import Path
from datetime import timedelta

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_trial_reporting import (
    _basic_checks, _window_metrics, publish_terminal_report, publish_forward_successor,
)
from analysis.strategy_factory.registered_trial_runner import _publish_json_artifact
from tests.test_research_governance_v2 import _plan, _report


@pytest.mark.parametrize("minimum,short_tail", [(0.0, False), (1e9, False), (0.0, True)])
def test_real_long_forward_successor_uses_raw_engine_and_preserves_immutable_parent(tmp_path, monkeypatch, minimum, short_tail):
    import hashlib
    import pandas as pd
    from tests.test_registered_trial_runner import _registered_long_plan
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.temporal_validation import CONTINUOUS_FORWARD_POLICY, FIXED_RULE_FORWARD_METHOD, walk_forward_schedule_hash

    plan = _registered_long_plan(tmp_path, scope_bars=160)
    start = pd.Timestamp(plan["scope"]["start"])
    plan["split"].update(train_end=(start + pd.Timedelta(hours=1)).isoformat(),
        evaluation_start=(start + pd.Timedelta(hours=52)).isoformat(),
        holdout_start=(start + pd.Timedelta(hours=65 if short_tail else 140)).isoformat(), purge_bars=48, embargo_bars=3)
    plan["execution"].update(max_label_horizon_bars=48, walk_forward_lifecycle=CONTINUOUS_FORWARD_POLICY,
                             walk_forward_min_net_bps=minimum)
    project = Path(__file__).resolve().parents[1]
    for relative in ("analysis/strategy_factory/registered_walk_forward_execution.py", "analysis/strategy_factory/temporal_validation.py"):
        if any(ref["path"] == relative for ref in plan["inputs"]):
            continue
        raw = (project / relative).read_bytes()
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        plan["inputs"].append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "role": "code"})
    schedule = {"schema_version": "registered_walk_forward_schedule_v1", "method": FIXED_RULE_FORWARD_METHOD,
        "timeframe": "1h", "purge_bars": 48, "embargo_bars": 3, "label_horizon_bars": 48,
        "folds": [{"fold_id": f"{s}-{i}", "symbol": s, "train_start": start.isoformat(),
                  "train_end_exclusive": plan["split"]["train_end"],
                  "test_start": (start + pd.Timedelta(hours=lo)).isoformat(),
                  "test_end_exclusive": (start + pd.Timedelta(hours=hi)).isoformat()}
                 for s in sorted(plan["scope"]["symbols"]) for i, (lo, hi) in enumerate(((52, 56), (56, 60)))]}
    schedule["schedule_sha256"] = walk_forward_schedule_hash(schedule)
    plan["walk_forward_schedule"] = schedule
    path = gov.register(plan, tmp_path)
    ref = {"path": path.relative_to(tmp_path).as_posix(), "sha256": gov.file_hash(path)}
    assert runner.run_registered_trial(tmp_path, ref, plan["trial_specs"][0]["trial_id"])["status"] == "RESEARCH_MORE"
    source_ref = publish_terminal_report(tmp_path, ref)["report_artifact"]
    source = gov._read_verified_json(tmp_path, source_ref)
    before = (tmp_path / source_ref["path"]).read_bytes()
    from analysis.strategy_factory import registered_walk_forward_execution as wf
    monkeypatch.setattr(wf, "replay_registered_walk_forward_folds", lambda *a, **k: pytest.fail("cached parent replay must not execute"))
    monkeypatch.setattr(wf, "run_engine", lambda *a, **k: pytest.fail("cached parent engine must not execute"))
    output = publish_forward_successor(tmp_path, source_ref)
    successor = gov._read_verified_json(tmp_path, output["report_artifact"])
    evidence = gov._read_verified_json(tmp_path, successor["checks"]["walk_forward"]["evidence"])
    assert evidence["method"] == "fixed_rule_forward_execution"
    assert evidence["refit_folds"] == 0
    assert evidence["windows"] == 6
    expected = "NON_COMPARABLE" if short_tail else ("PASS" if evidence["aggregate_oos_net_bps"] > minimum else "FAIL")
    assert output["walk_forward_status"] == expected
    assert output["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert output["validation"]["research_status"] == "RESEARCH_MORE"
    assert (tmp_path / source_ref["path"]).read_bytes() == before
    assert successor["gate_evidence_update"]["parent_report"] == source_ref
    assert {k: v for k, v in source["checks"].items() if k != "walk_forward"} == {
        k: v for k, v in successor["checks"].items() if k != "walk_forward"}
    if minimum == 0.0 and not short_tail:
        from research.validation.independent_reporting import publish_independent_successor
        independently_checked = publish_independent_successor(tmp_path, output["report_artifact"])
        combined = gov._read_verified_json(tmp_path, independently_checked["report_artifact"])
        assert independently_checked["independent_signal_status"] == "PASS"
        assert combined["checks"]["walk_forward"] == successor["checks"]["walk_forward"]
        assert combined["gate_evidence_update"]["parent_report"] == output["report_artifact"]
        # Gate producers must compose in either order. A subsequent real WF
        # replay must not discard the independently reconstructed signal proof.
        forward_again = publish_forward_successor(tmp_path, independently_checked["report_artifact"])
        final = gov._read_verified_json(tmp_path, forward_again["report_artifact"])
        assert final["checks"]["independent_signal"] == combined["checks"]["independent_signal"]
        assert final["checks"]["walk_forward"]["status"] == successor["checks"]["walk_forward"]["status"]
        repeated_evidence = gov._read_verified_json(tmp_path, final["checks"]["walk_forward"]["evidence"])
        # The replay manifest is bound to its new parent report; only that
        # provenance reference changes, never the fold calculations or identity.
        assert {k: v for k, v in repeated_evidence.items() if k != "selected_trial_walk_forward_replay_artifact"} == {
            k: v for k, v in evidence.items() if k != "selected_trial_walk_forward_replay_artifact"}
        assert final["gate_evidence_update"]["parent_report"] == independently_checked["report_artifact"]
        assert forward_again["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert publish_forward_successor(tmp_path, source_ref) == output
    import copy
    tampered = copy.deepcopy(successor)
    wrong_evidence = {**evidence, "aggregate_oos_net_bps": evidence["aggregate_oos_net_bps"] + 1}
    if short_tail:
        wrong_evidence["status"] = "PASS"
        tampered["checks"]["walk_forward"]["status"] = "PASS"
    wrong_ref = _publish_json_artifact(tmp_path, "wrong_forward_evidence.json", wrong_evidence)
    tampered["checks"]["walk_forward"]["evidence"] = wrong_ref
    with pytest.raises(ValueError, match="NON_COMPARABLE|aggregate net"):
        gov.validate_report(tampered, tmp_path)
    successor["checks"]["causality"] = {"status": "PASS", "evidence": evidence}
    with pytest.raises(ValueError, match="unrelated evidence"):
        gov.validate_report(successor, tmp_path)


@pytest.mark.parametrize("status", ["PASS", "ERROR"])
def test_terminal_report_preserves_claims_and_never_promotes_empty_ledger(tmp_path, status):
    plan = _plan(tmp_path)
    reg_path = gov.register(plan, tmp_path)
    original = _report(tmp_path, plan, reg_path, [("trial_a", 5.0)], statuses={"trial_a": status})
    ref = original["registration"]
    output = publish_terminal_report(tmp_path, ref)
    report = gov._read_verified_json(tmp_path, output["report_artifact"])
    assert report["trials"] == original["trials"]
    assert output["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert output["validation"]["research_status"] == "RESEARCH_MORE"
    assert output["validation"]["live_eligibility"] == "BLOCKED"
    assert not any(check["status"] == "PASS" for check in report["checks"].values())
    assert report["training_pnl_included_in_headline"] is False
    assert "train_diagnostic" not in report["metrics"]
    assert publish_terminal_report(tmp_path, ref) == output


def test_terminal_report_refuses_unexecuted_registration(tmp_path):
    path = gov.register(_plan(tmp_path), tmp_path)
    ref = {"path": path.relative_to(tmp_path).as_posix(), "sha256": gov.file_hash(path)}
    with pytest.raises(ValueError, match="every claim"):
        publish_terminal_report(tmp_path, ref)


def _native_ledger(rows):
    for row in rows:
        row.setdefault("outcome_available_at", (gov.instant(row["signal_time"]) + timedelta(hours=2)).isoformat())
    return {"artifact_kind": "registered_short_trade_ledger",
            "schema_version": "registered_short_trade_ledger_v1", "rows": rows}


def _checks(tmp_path, plan, rows):
    ledger = _native_ledger(rows)
    ref = _publish_json_artifact(tmp_path, "ledger.json", ledger)
    common = {"candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
              "registration_hash": "a" * 64}
    return _basic_checks(tmp_path, Path("report"), rows, plan, common, ref, ledger), ledger


def test_training_profit_and_trade_count_cannot_make_v2_economic_gates_pass(tmp_path):
    plan = _plan(tmp_path)
    rows = [{"trade_id": f"train-{i}", "signal_time": "2026-01-01T00:00:00Z",
             "net_return_bps": 100.0} for i in range(100)]
    rows += [
        {"trade_id": "oos-win", "signal_time": "2026-01-04T00:00:00Z", "net_return_bps": 1.0},
        {"trade_id": "oos-loss", "signal_time": "2026-01-04T01:00:00Z", "net_return_bps": -10.0},
    ]
    checks, ledger = _checks(tmp_path, plan, rows)
    assert checks["minimum_closed_trades"]["status"] == "FAIL"
    assert checks["full_pf"]["status"] == "FAIL"
    evidence = gov._read_verified_json(tmp_path, checks["full_pf"]["evidence"])
    assert evidence["trade_count"] == 2
    assert evidence["profit_factor"] == pytest.approx(0.1)
    assert evidence["window"]["window_id"] == "evaluation"
    assert _window_metrics(rows, plan, ledger)["evaluation"]["net_bps"] == -9.0


def test_native_boundary_cohorts_match_between_headline_and_validated_gates(tmp_path):
    plan = _plan(tmp_path)
    rows = [
        {"trade_id": "evaluation-close", "signal_time": "2026-01-03T23:00:00Z", "net_return_bps": 20.0},
        {"trade_id": "eval-loss", "signal_time": "2026-01-04T00:00:00Z", "net_return_bps": -5.0},
        {"trade_id": "holdout-close", "signal_time": "2026-01-05T23:00:00Z", "net_return_bps": 10.0},
        {"trade_id": "end-exclusive", "signal_time": "2026-01-09T23:00:00Z", "net_return_bps": -1000.0},
    ]
    checks, ledger = _checks(tmp_path, plan, rows)
    assert checks["full_pf"]["status"] == "PASS"
    assert checks["holdout_positive"]["status"] == "PASS"
    metrics = _window_metrics(rows, plan, ledger)
    for name, metric in (("full_pf", "evaluation"), ("holdout_positive", "holdout"),
                         ("recent_positive", "recent_120d")):
        evidence = gov._read_verified_json(tmp_path, checks[name]["evidence"])
        assert evidence["trade_count"] == metrics[metric]["trade_count"]
        assert evidence["net_bps"] == metrics[metric]["net_bps"]


def test_validator_rejects_v2_training_contaminated_window(tmp_path):
    plan = _plan(tmp_path)
    rows = [{"trade_id": "win", "signal_time": "2026-01-04T00:00:00Z", "net_return_bps": 10.0},
            {"trade_id": "loss", "signal_time": "2026-01-04T01:00:00Z", "net_return_bps": -5.0}]
    checks, _ = _checks(tmp_path, plan, rows)
    evidence = gov._read_verified_json(tmp_path, checks["full_pf"]["evidence"])
    evidence["window"] = {"window_id": "full_scope", "start": plan["scope"]["start"], "end": plan["scope"]["end"]}
    with pytest.raises(ValueError, match="window identity"):
        gov._validate_pass_evidence("full_pf", evidence, tmp_path,
                                    context={"plan": plan, "registered_ledger_ref": evidence["source_artifact"]})


def test_performance_evidence_cannot_retime_registered_trade_ids(tmp_path):
    plan = _plan(tmp_path)
    rows = [{"trade_id": "win", "signal_time": "2026-01-04T00:00:00Z", "net_return_bps": 10.0},
            {"trade_id": "loss", "signal_time": "2026-01-04T01:00:00Z", "net_return_bps": -5.0}]
    checks, _ = _checks(tmp_path, plan, rows)
    evidence = gov._read_verified_json(tmp_path, checks["full_pf"]["evidence"])
    measurement = gov._read_verified_json(tmp_path, evidence["measurement_artifact"])
    measurement["rows"][0]["signal_time"] = "2026-01-05T00:00:00Z"
    evidence["measurement_artifact"] = _publish_json_artifact(tmp_path, "retimed.json", measurement)
    with pytest.raises(ValueError, match="timestamp disagrees"):
        gov._validate_pass_evidence("full_pf", evidence, tmp_path,
                                    context={"plan": plan, "registered_ledger_ref": evidence["source_artifact"]})


@pytest.mark.parametrize("timeframe,open_time", [("1h", "2026-01-03T23:00:00Z"),
                                                ("5m", "2026-01-03T23:55:00Z")])
def test_native_metric_clock_uses_registered_timeframe(tmp_path, timeframe, open_time):
    plan = _plan(tmp_path)
    plan["scope"]["timeframe"] = timeframe
    rows = [{"trade_id": "boundary", "signal_time": open_time, "net_return_bps": 1.0}]
    assert _window_metrics(rows, plan, _native_ledger(rows))["evaluation"]["trade_count"] == 1


def test_generic_and_explicit_availability_are_not_shifted_twice(tmp_path):
    plan = _plan(tmp_path)
    row = {"trade_id": "generic", "signal_time": "2026-01-03T23:00:00Z", "net_return_bps": 1.0}
    assert _window_metrics([row], plan, {"trades": [row]})["evaluation"]["trade_count"] == 0
    row["signal_available_at"] = "2026-01-04T00:00:00Z"
    assert _window_metrics([row], plan, _native_ledger([row]))["evaluation"]["trade_count"] == 1
    row["signal_available_at"] = "2026-01-03T23:59:00Z"
    with pytest.raises(ValueError, match="precedes candle close"):
        _window_metrics([row], plan, _native_ledger([row]))
