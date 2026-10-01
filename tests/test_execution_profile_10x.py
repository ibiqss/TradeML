import pytest

from analysis.strategy_factory.build_10x_risk5_profiles import build_report
from analysis.strategy_factory.risk_contract import (
    DEFAULT_RISK_PROFILE_ID,
    DEFAULT_RISK_PROFILE_PATH,
    load_risk_profile,
    risk_profile,
    risk_profile_config,
    apply_risk_sizing,
    validate_risk_profile,
)


def test_shadow_10x_risk5_profile_is_explicit_and_fail_closed():
    profile = load_risk_profile(DEFAULT_RISK_PROFILE_PATH)
    valid, errors = validate_risk_profile(profile)
    assert valid, errors
    assert profile["id"] == DEFAULT_RISK_PROFILE_ID
    assert profile["execution"]["leverage_cap"] == 10.0
    assert profile["execution"]["risk_budget_pct"] == 0.05
    assert profile["safety"]["missing_stop"] == "block_fill"
    assert profile["safety"]["wide_stop"] == "block_fill"
    assert profile["safety"]["live_execution_enabled"] is False


def test_risk_profile_config_only_enables_paper_sizing():
    overrides = risk_profile_config(load_risk_profile())
    assert overrides["leverage"] == 10
    assert overrides["research_paper_risk_sizing_enabled"] is True
    assert overrides["research_paper_risk_budget_pct"] == pytest.approx(0.05)
    assert overrides["dry_run"] is True
    assert overrides["exchange_environment"] == "paper"
    assert overrides["research_live_execution_enabled"] is False


def test_risk_profile_metadata_is_present_for_10x_profile():
    policy = risk_profile(leverage=10.0, risk_budget_pct=0.05)
    assert policy["profile_id"] == DEFAULT_RISK_PROFILE_ID
    assert policy["risk_sizing"] is True
    assert policy["max_loss_pct"] == pytest.approx(5.0)


def test_active_catalog_is_not_falsely_reported_as_10x_ready():
    report = build_report()
    assert report["profile"]["leverage_cap"] == 10.0
    assert report["profile"]["risk_budget_pct"] == 0.05
    assert report["decision"] == "CONFIGURED_BUT_STOP_CALIBRATION_REQUIRED"
    assert len(report["candidates"]) == 5
    assert all(
        row["stop_exit_readiness"]["status"] == "RESEARCH_MORE_STOP_EXIT"
        for row in report["candidates"]
    )


def test_inverted_protective_stop_is_not_risk_valid():
    rows, metrics, gates = apply_risk_sizing(
        [{"side": "LONG", "entry_price": 100.0, "initial_stop_price": 103.0, "net_return_bps": 100.0}],
        leverage=10.0,
        risk_budget_pct=0.05,
    )
    assert rows[0]["risk_stop_valid"] is False
    assert metrics["missing_stop_count"] == 1
    assert gates["risk_budget"]["status"] == "FAIL"
