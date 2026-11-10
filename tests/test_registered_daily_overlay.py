"""Synthetic receipt and report tests: no market data or strategy execution."""
import json
import subprocess

import pytest

from analysis.strategy_factory import research_governance as gov
from tests.test_research_governance_v2 import _plan
from tools import registered_daily_overlay as bridge


def fixture(tmp_path):
    plan = _plan(tmp_path)
    plan.update(candidate_id="CROWD_F1_PRICE_REJECTION", candidate_version="v1", candidate_family="CROWD_F1")
    identity = plan["strategy_identity"]
    identity.update(candidate_id=plan["candidate_id"], candidate_version="v1")
    identity["identity_hash"] = gov.digest({k: v for k, v in identity.items() if k != "identity_hash"})
    plan["scope"].update(start="2022-01-01T00:00:00Z", end="2026-10-11T00:00:00Z")
    plan["split"].update(train_end="2022-01-30T00:00:00Z", evaluation_start="2022-03-01T00:00:00Z", holdout_start="2025-11-01T00:00:00Z")
    plan["evaluated_periods"] = [{"period_id": "historical", "start": "2022-03-01T00:00:00Z", "end": "2026-10-11T00:00:00Z", "previously_seen": True}]
    plan["execution"].update(profile_id="REAL_USDT_BNB", adapter=bridge.ADAPTER)
    plan["selection"]["max_trials"] = 1
    (tmp_path / "tools").mkdir()
    evaluator = tmp_path / "tools" / "research_eval.py"
    evaluator.write_text("# synthetic evaluator\n", encoding="utf-8")
    plan["inputs"].append({"path": "tools/research_eval.py", "role": "code", "sha256": gov.file_hash(evaluator)})
    params = {"baseline": "CROWD_F1", "filter": "prior_utc_daily_range_rejection_at_episode_start"}
    plan["trial_specs"] = [{"trial_id": bridge.TRIAL, "parameters": params, "seed": 17, "trial_config_hash": gov.digest({"parameters": params, "seed": 17})}]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "plan.json"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "plan"], cwd=tmp_path, check=True)
    return path, gov.register(plan, tmp_path)


def payload(plan):
    return dict(status="FAIL", reason="Synthetic paired decision", summary="Synthetic, no market observations.",
                comparison={}, ledger={}, train_observations=[], trial_ledger_row={},
                metrics={name: bridge._zero_metrics() for name in ("train_diagnostic", "evaluation", "holdout", "recent_120d")})


@pytest.mark.parametrize("fail", [False, True])
def test_receipt_report_and_single_use(tmp_path, fail):
    plan, reg = fixture(tmp_path)
    calls = []
    def evaluate(registered):
        calls.append(registered)
        if fail:
            raise ValueError("synthetic error")
        return payload(registered)
    result = bridge.run_registered_overlay(tmp_path, reg, tmp_path / "out", tmp_path / "trial.jsonl", evaluate, plan_path=plan)
    assert result["status"] == ("ERROR" if fail else "FAIL")
    assert result["audit"]["status"] == "REPORT_CONTRACT_PASS"
    assert result["audit"]["research_status"] == "RESEARCH_MORE"
    assert len(calls) == 1
    assert len((tmp_path / "trial.jsonl").read_text().splitlines()) == 1
    with pytest.raises(ValueError):
        bridge.run_registered_overlay(tmp_path, reg, tmp_path / "other", tmp_path / "trial.jsonl", evaluate, plan_path=plan)
    assert len(calls) == 1


def test_plan_drift_fails_before_callback(tmp_path):
    plan, reg = fixture(tmp_path)
    plan.write_text(plan.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="HEAD bytes"):
        bridge.run_registered_overlay(tmp_path, reg, tmp_path / "out", tmp_path / "trial.jsonl", lambda _: pytest.fail("called"), plan_path=plan)
    assert not (tmp_path / "out").exists()
