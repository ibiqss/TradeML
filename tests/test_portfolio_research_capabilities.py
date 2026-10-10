"""Preregistered portfolio test, its daily-Sharpe power plan and the forward lockbox binding.

Synthetic software tests only: no candidate, alpha or admission evidence.
"""
import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory import research_governance as gov
from research.validation.forward_protocol import checkpoint_window, validate_protocol, verify_forward_plan
from research.validation.portfolio_hypothesis import (
    DECISION_RULE, daily_mtm_returns, mtm_hypothesis, validate_preregistration,
)
from research.validation.research_feasibility import assess

DAY = pd.Timedelta(days=1)


def spec(*periods, alpha=.05, min_days=2):
    return dict(schema_version="portfolio_daily_mtm_hypothesis_v1", alpha=alpha, min_days=min_days, decision_rule=DECISION_RULE,
                periods=[dict(period_id=pid, start=start, end=end, previously_seen=seen) for pid, start, end, seen in periods])


def timeline(equity, start="2026-01-01T01:00:00Z"):
    stamps = pd.date_range(start, periods=len(equity), freq="h")
    return [dict(time=t.isoformat(), equity_usdt=float(e)) for t, e in zip(stamps, equity)]


# ---- daily MTM returns ----------------------------------------------------------

def test_daily_returns_use_each_utc_day_close_and_the_previous_day():
    # Hourly stamps 01:00 .. 00:00 of the next day belong to the first UTC day.
    equity = np.r_[np.full(24, 100.), np.full(24, 110.), np.full(24, 99.)]
    pieces = daily_mtm_returns(timeline(equity), spec(("A", "2026-01-02T00:00:00Z", "2026-01-04T00:00:00Z", False))["periods"])
    returns = pieces[0]
    assert list(returns.index) == [pd.Timestamp("2026-01-02", tz="UTC"), pd.Timestamp("2026-01-03", tz="UTC")]
    assert returns.iloc[0] == pytest.approx(.1) and returns.iloc[1] == pytest.approx(99 / 110 - 1)


def test_pooled_test_decides_once_and_keeps_period_detail():
    rng = np.random.default_rng(3)
    days = 400
    daily = 1 + rng.normal(.004, .01, days)
    equity = np.repeat(1e4 * np.cumprod(daily), 24)
    engine = dict(wallet_timeline=timeline(equity), trades=[])
    selected = spec(("seen", "2026-01-10T00:00:00Z", "2026-06-01T00:00:00Z", True),
                    ("fresh", "2026-07-01T00:00:00Z", "2027-01-01T00:00:00Z", False), min_days=100)
    result = mtm_hypothesis(engine, selected)
    assert result["hypotheses"] == 1 and result["status"] == "SUPPORTED"
    assert result["pooled"]["days"] == result["periods"]["seen"]["days"] + result["periods"]["fresh"]["days"]
    assert result["pooled"]["t_stat"] == pytest.approx(result["pooled"]["daily_sharpe"] * math.sqrt(result["pooled"]["days"]))
    flat = dict(wallet_timeline=timeline(np.repeat(1e4 * np.cumprod(1 + rng.normal(0, .01, days)), 24)), trades=[])
    assert mtm_hypothesis(flat, selected)["status"] == "NOT_SUPPORTED"
    short = spec(("tiny", "2026-01-10T00:00:00Z", "2026-01-15T00:00:00Z", False), min_days=30)
    assert mtm_hypothesis(engine, short)["status"] == "INSUFFICIENT_DATA"


def test_beta_adjusted_rule_does_not_reward_a_long_book_for_beta():
    from research.validation.portfolio_hypothesis import ALPHA_RULE, daily_market_returns
    rng = np.random.default_rng(5)
    days = 500
    hours = pd.date_range("2026-01-01", periods=days * 24, freq="h", tz="UTC")
    market_daily = rng.normal(.003, .03, days)
    frames = {s: pd.DataFrame(dict(close=np.repeat(100 * np.cumprod(1 + market_daily), 24)), index=hours) for s in ("BTC", "ETH")}
    market = daily_market_returns(frames)
    assert market.iloc[0] == pytest.approx(market_daily[1], rel=1e-9)  # the bar opening 23:00 closes the day
    periods = (("eval", "2026-01-05T00:00:00Z", "2027-05-01T00:00:00Z", False),)

    def wallet(alpha, beta):
        daily = 1 + alpha + beta * market_daily + rng.normal(0, .002, days)
        return dict(wallet_timeline=timeline(np.repeat(1e4 * np.cumprod(daily), 24)), trades=[])
    beta_only = wallet(0., .3)
    assert mtm_hypothesis(beta_only, spec(*periods, min_days=100))["status"] == "SUPPORTED"  # raw rule rewards beta
    adjusted = spec(*periods, min_days=100)
    adjusted["decision_rule"] = ALPHA_RULE
    judged = mtm_hypothesis(beta_only, adjusted, market)
    assert judged["status"] == "NOT_SUPPORTED" and judged["pooled_alpha"]["beta"] == pytest.approx(.3, abs=.02)
    assert mtm_hypothesis(wallet(.0015, .3), adjusted, market)["status"] == "SUPPORTED"
    with pytest.raises(ValueError, match="market"):
        mtm_hypothesis(beta_only, adjusted)


@pytest.mark.parametrize("change", [
    lambda s: s["periods"].append(dict(s["periods"][0], period_id="overlap")),
    lambda s: s["periods"][0].update(start="2026-01-02T05:00:00Z"),
    lambda s: s["periods"][0].update(start="2026-01-02"),
    lambda s: s.update(alpha=.5),
    lambda s: s.update(decision_rule="two_sided"),
    lambda s: s.update(extra=1),
])
def test_preregistration_fails_closed(change):
    selected = spec(("A", "2026-01-02T00:00:00Z", "2026-02-01T00:00:00Z", False))
    change(selected)
    with pytest.raises(ValueError):
        validate_preregistration(selected)


# ---- daily-Sharpe power plan ---------------------------------------------------------

def write(root, name, value):
    path = root / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return dict(path=name, sha256=gov.file_hash(path))


def power_plan(root, *, haircut, tested_days=1000, calibration_start="2020-01-01", sharpe=2.0, overlap=False):
    test_start = pd.Timestamp("2024-01-01", tz="UTC")
    blueprint = write(root, "blueprint.json", dict(portfolio_hypothesis=spec(
        ("eval", test_start.isoformat(), (test_start + tested_days * DAY).isoformat(), True))))
    rng = np.random.default_rng(11)
    values = rng.normal(0, .01, 700)
    values = (values - values.mean()) / values.std(ddof=1) * .01 + sharpe / math.sqrt(365) * .01
    start = test_start if overlap else pd.Timestamp(calibration_start, tz="UTC")
    rows = [dict(day=(start + i * DAY).isoformat(), **{"return": float(v)}) for i, v in enumerate(values)]
    calibration = write(root, "calibration.json", dict(daily_returns=rows))
    return dict(blueprint=blueprint, inputs=[dict(calibration, role="context")],
                research_feasibility=dict(method="portfolio_daily_sharpe_power_v1", calibration_artifact=calibration,
                                          prior_haircut=haircut, alpha=.05, power=.8, max_hypotheses=1))


def test_portfolio_power_plan_applies_the_locked_haircut(tmp_path):
    feasible = assess(power_plan(tmp_path, haircut=.2), tmp_path)
    assert feasible["calibrated_annual_sharpe"] == pytest.approx(2.0, rel=1e-9)
    assert feasible["hypothesized_annual_sharpe"] == pytest.approx(1.6, rel=1e-9)
    assert feasible["minimum_detectable_annual_sharpe"] == pytest.approx(2.4865 * math.sqrt(365 / 1000), rel=1e-3)
    assert feasible["status"] == "FEASIBLE_ASSUMPTIONS"
    assert assess(power_plan(tmp_path, haircut=.5), tmp_path)["status"] == "POWER_COST_BLOCKED"


def test_power_limited_exception_is_explicit_and_single_hypothesis(tmp_path):
    from research.validation.research_feasibility import require_new_mechanism_feasibility
    plan = power_plan(tmp_path, haircut=.5)
    plan.update(selection=dict(max_trials=1), trial_specs=[dict(trial_id="fixed_rules")])
    with pytest.raises(ValueError, match="POWER_COST_BLOCKED"):
        require_new_mechanism_feasibility(plan, tmp_path)
    plan["research_feasibility"]["power_limited_acknowledged"] = True
    result = assess(plan, tmp_path)
    assert result["status"] == "POWER_COST_BLOCKED" and result["registration_exception"] == "POWER_LIMITED_ACKNOWLEDGED"
    assert 0 < result["power_at_hypothesized_sharpe"] < .8
    plan["inputs"].append(dict(path="research/validation/research_feasibility.py", sha256="x", role="code"))
    with pytest.raises(ValueError, match="source-hash bound"):
        require_new_mechanism_feasibility(plan, tmp_path)  # the exception still needs the bound sources
    for change in (lambda p: p["research_feasibility"].update(max_hypotheses=2), lambda p: p["selection"].update(max_trials=2),
                   lambda p: p["research_feasibility"].update(power_limited_acknowledged="yes")):
        broken = copy.deepcopy(plan)
        change(broken)
        with pytest.raises(ValueError):
            assess(broken, tmp_path)


def test_portfolio_power_calibration_cannot_reuse_tested_days(tmp_path):
    with pytest.raises(ValueError, match="tested portfolio periods"):
        assess(power_plan(tmp_path, haircut=.2, overlap=True), tmp_path)
    plan = power_plan(tmp_path, haircut=.2)
    plan["inputs"] = []
    with pytest.raises(ValueError, match="registered immutable"):
        assess(plan, tmp_path)


# ---- forward lockbox ---------------------------------------------------------------------

def protocol(experiment_id, early=1, final=3):
    return dict(schema_version="preregistered_forward_lockbox_v1", source_experiment_id=experiment_id,
                start_rule="first_full_utc_day_after_source_registration", data_policy="same snapshot sources, refreshed after the window",
                checkpoints=[dict(checkpoint_id="F6", days=early, role="early_stop", rule="stop if net < 0 and 2x cost stress < 0"),
                             dict(checkpoint_id="F12", days=final, role="decision", rule="support needs net >= 0")])


def test_forward_window_is_fixed_by_the_registration_time():
    selected = validate_protocol(protocol("p1"))
    assert checkpoint_window(selected, "2026-10-09T13:12:00+00:00", "F12") == (
        pd.Timestamp("2026-10-10", tz="UTC"), pd.Timestamp("2026-10-13", tz="UTC"))
    for change in (lambda p: p["checkpoints"].reverse(), lambda p: p.update(start_rule="any"),
                   lambda p: p["checkpoints"][0].update(role="decision")):
        broken = protocol("p1")
        change(broken)
        with pytest.raises(ValueError):
            validate_protocol(broken)


def registered_pair(root):
    """A bound source plan pinning a forward protocol, its registration file and a bound forward plan."""
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from tests.test_rule_lifecycle_registered import fixture_plan
    from tests.test_rule_program_pipeline import ROOT
    target = root / "research/validation/portfolio_hypothesis.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((ROOT / "research/validation/portfolio_hypothesis.py").read_bytes())
    plan = fixture_plan(root)
    bound_program, bound_profile = plan["execution"]["program_artifact"], plan["execution"]["profile_artifact"]
    lockbox = write(root, "forward_protocol.json", protocol(plan["experiment_id"]))
    blueprint = json.loads((root / plan["blueprint"]["path"]).read_text(encoding="utf-8"))
    blueprint["portfolio_hypothesis"] = spec(("evaluation", "2026-01-04T00:00:00Z", "2026-01-09T00:00:00Z", True))
    plan["blueprint"] = write(root, "blueprint_portfolio.json", blueprint)
    plan["inputs"].append(dict(lockbox, role="catalog"))
    source = bind_rule_plan(plan, root, bound_program, bound_profile)
    registration = dict(schema_version="research_registration_v2", registered_at="2026-01-03T05:00:00+00:00",
                        plan_hash=gov.digest(source), plan=source)
    registration_ref = write(root, "source_registration.json", registration)
    forward = copy.deepcopy(source)
    forward["experiment_id"] = source["experiment_id"] + "_forward_f12"
    forward_blueprint = copy.deepcopy(blueprint)
    forward_blueprint["portfolio_hypothesis"] = spec(("F12", "2026-01-04T00:00:00+00:00", "2026-01-07T00:00:00+00:00", False))
    forward["blueprint"] = write(root, "blueprint_forward.json", forward_blueprint)
    forward = bind_rule_plan(forward, root, bound_program, bound_profile)
    return source, registration_ref, forward


def test_forward_plan_must_be_the_identical_source_strategy(tmp_path):
    source, registration_ref, forward = registered_pair(tmp_path)
    assert "research/validation/portfolio_hypothesis.py" in {r["path"] for r in source["inputs"] if r.get("role") == "code"}
    checked = verify_forward_plan(tmp_path, forward, registration_ref, "F12")
    assert checked["status"] == "FORWARD_BINDING_VALID" and checked["start"].startswith("2026-01-04")
    with pytest.raises(ValueError, match="checkpoint window"):
        verify_forward_plan(tmp_path, forward, registration_ref, "F6")
    drifted = copy.deepcopy(forward)
    code = next(r for r in drifted["inputs"] if r.get("role") == "code")
    code["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="code differs"):
        verify_forward_plan(tmp_path, drifted, registration_ref, "F12")
    retuned = copy.deepcopy(forward)
    retuned["execution"]["profile_hash"] = "1" * 64
    with pytest.raises(ValueError, match="profile_hash"):
        verify_forward_plan(tmp_path, retuned, registration_ref, "F12")


def test_portfolio_test_publishes_on_the_registered_report_chain(tmp_path):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.portfolio_hypothesis import publish
    source, _, _ = registered_pair(tmp_path)
    registration_path = gov.register(source, tmp_path)
    registration = dict(path=registration_path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(registration_path))
    outcome = runner.run_registered_trial(tmp_path, registration, "fixed_rules")
    assert outcome["status"] == "RESEARCH_MORE"
    report = publish_terminal_report(tmp_path, registration)
    published = publish(tmp_path, report["report_artifact"])
    evidence = gov._read_verified_json(tmp_path, published["evidence_artifact"])
    assert evidence["hypotheses"] == 1 and evidence["registration_hash"] == gov.registration(tmp_path, registration_path)["registration_hash"]
    assert evidence["status"] in {"SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_DATA"}
    assert evidence["periods"]["evaluation"]["days"] == 5
    assert (tmp_path / published["summary_artifact"]["path"]).read_text(encoding="utf-8").startswith("# ")
    assert publish(tmp_path, report["report_artifact"]) == published  # immutable, idempotent
