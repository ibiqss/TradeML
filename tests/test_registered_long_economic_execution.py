import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_long_economic_execution import REQUIRED_SOURCES
from analysis.strategy_factory.registered_long_risk_plan import build_risk_plan
from tests.test_registered_trial_runner import _registered_long_plan


ROOT = Path(__file__).resolve().parents[1]


def economic_plan(root, strict=False):
    parent = _registered_long_plan(root, scope_bars=400)
    parent["split"].update(holdout_start="2026-01-24T00:00:00Z", purge_bars=100, embargo_bars=3)
    for relative in REQUIRED_SOURCES:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    for ref in parent["inputs"]:
        if ref.get("input_kind") == "funding":
            table = pd.read_parquet(root / ref["path"])
            table["mark_price"] = 100.
            table.to_parquet(root / ref["path"], index=False)
            ref["sha256"] = gov.file_hash(root / ref["path"])
        if ref.get("input_kind") == "ohlcv_1h":
            table = pd.read_parquet(root / ref["path"])[["timestamp", "open", "high", "low", "close"]]
            target = root / f"data/futures_context/{ref['symbol']}USDT_mark_price_1h.parquet"
            table.to_parquet(target, index=False)
    return build_risk_plan(root, parent, "economic_e2e", "2026-01-17T00:00:00Z", strict=strict)


def test_registered_economic_claim_execution_revalidation_and_restart(tmp_path):
    plan = economic_plan(tmp_path)
    path = gov.register(plan, tmp_path)
    ref = dict(path=path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(path))
    result = runner.run_registered_trial(tmp_path, ref, "fixed_risk_raw_rules")
    payload = gov._read_verified_json(tmp_path, result["result_artifact"])
    assert result["status"] == "RESEARCH_MORE", payload.get("reason")
    execution = gov._read_verified_json(tmp_path, payload["execution_artifacts"]["execution"])
    assert execution["cost_model"]["funding_status"] == "ACTUAL_CASH_TIMED"
    assert len(execution["economic_engine_result"]["wallet_timeline"]) == 400
    registration = gov.registration(tmp_path, path)
    gov.validate_registered_trial_result(tmp_path, payload, result["receipt"], registration["plan"])
    repeated = runner.run_registered_trial(tmp_path, ref, "fixed_risk_raw_rules")
    assert repeated["already_terminal"] is True
    assert repeated["result_artifact"] == result["result_artifact"]
    state = runner.get_trial_execution_state(tmp_path, registration)
    assert len(state["claims"]) == 1
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    report = publish_terminal_report(tmp_path, ref)
    assert report["validation"]["status"] == "REPORT_CONTRACT_PASS"
    forged_execution = copy.deepcopy(execution)
    forged_execution["trade_count"] += 1
    forged_execution["execution_hash"] = gov.digest({k: v for k, v in forged_execution.items() if k != "execution_hash"})
    forged = copy.deepcopy(payload)
    forged["execution_artifacts"]["execution"] = runner._publish_json_artifact(tmp_path, "forged_execution.json", forged_execution)
    with pytest.raises(ValueError, match="aliases/source contract"):
        gov.validate_registered_trial_result(tmp_path, forged, result["receipt"], registration["plan"])
    funding_ref = next(ref for ref in plan["inputs"] if ref.get("input_kind") == "funding")
    source = tmp_path / funding_ref["path"]
    source.write_bytes(source.read_bytes() + b"drift")
    with pytest.raises(ValueError):
        gov.validate_registered_trial_result(tmp_path, payload, result["receipt"], registration["plan"])


def test_economic_profile_identity_rejects_unregistered_parameter_change(tmp_path):
    plan = economic_plan(tmp_path)
    changed = copy.deepcopy(plan)
    changed["trial_specs"][0]["parameters"]["economic_profile"]["stop_fraction"] = .01
    with pytest.raises(ValueError):
        gov.validate_plan(changed, tmp_path)
