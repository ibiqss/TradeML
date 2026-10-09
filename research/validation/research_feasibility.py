"""Preclaim planning check for NEW mechanism registrations, not an approval gate.

Existing registrations/readers are unchanged. Assumptions and train-only
calibration remain hash-bound to the new plan; feasible != scientific PASS.
"""
import math
from statistics import stdev

from research.validation.research_statistics import power_budget

SOURCE = "research/validation/research_feasibility.py"
STATISTICS_SOURCE = "research/validation/research_statistics.py"
FIELDS = {"method", "calibration_artifact", "expected_trades", "effective_sample_fraction",
          "hypothesized_gross_edge_bps", "expected_funding_debit_bps", "alpha", "power", "max_hypotheses"}


PORTFOLIO_METHOD = "portfolio_daily_sharpe_power_v1"
PORTFOLIO_SOURCE = "research/validation/portfolio_hypothesis.py"
PORTFOLIO_FIELDS = {"method", "calibration_artifact", "prior_haircut", "alpha", "power", "max_hypotheses"}


def _assess_portfolio(plan, root, record):
    """Daily-Sharpe power of the blueprint's preregistered portfolio test.

    The prior is the calibration window's own daily Sharpe after a locked
    haircut; calibration days may not overlap any tested period.
    """
    from analysis.strategy_factory import research_governance as gov
    from statistics import NormalDist, mean
    from research.validation.portfolio_hypothesis import validate_preregistration
    import pandas as pd
    if set(record) not in (PORTFOLIO_FIELDS, PORTFOLIO_FIELDS | {"power_limited_acknowledged"}):
        raise ValueError("complete portfolio power planning record required")
    acknowledged = record.get("power_limited_acknowledged", False)
    if type(acknowledged) is not bool:
        raise ValueError("power_limited_acknowledged must be an explicit boolean")
    ref = record["calibration_artifact"]
    if not any(item.get("role") == "context" and gov._artifact_ref_equal(root, item, ref) for item in plan["inputs"]):
        raise ValueError("power calibration must be a registered immutable context input")
    spec = validate_preregistration(gov._read_verified_json(root, plan["blueprint"]).get("portfolio_hypothesis"))
    rows = gov._read_verified_json(root, ref).get("daily_returns")
    if not isinstance(rows, list) or len(rows) < 30:
        raise ValueError("portfolio calibration requires at least 30 daily returns")
    periods = [(pd.Timestamp(p["start"]), pd.Timestamp(p["end"])) for p in spec["periods"]]
    days, values = set(), []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"day", "return"}:
            raise ValueError("calibration rows require exactly day/return")
        day = pd.Timestamp(row["day"])
        if day.tzinfo is None or day != day.floor("D") or day in days:
            raise ValueError("unique UTC calibration days required")
        if any(start <= day < end for start, end in periods):
            raise ValueError("calibration cannot use a day of the tested portfolio periods")
        value = row["return"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("calibration returns must be finite")
        days.add(day)
        values.append(float(value))
    haircut, alpha, power, hypotheses = record["prior_haircut"], record["alpha"], record["power"], record["max_hypotheses"]
    if isinstance(haircut, bool) or not isinstance(haircut, (int, float)) or not 0 <= haircut < 1:
        raise ValueError("prior haircut must be in [0, 1)")
    if not 0 < alpha < .5 or not .5 < power < 1 or type(hypotheses) is not int or hypotheses < 1:
        raise ValueError("interior alpha/power and a positive hypothesis budget required")
    sd = stdev(values)
    if sd <= 0:
        raise ValueError("calibration returns must vary")
    calibrated = mean(values) / sd * math.sqrt(365)
    hypothesized = calibrated * (1 - haircut)
    tested = sum((end - start).days for start, end in periods)
    normal = NormalDist()
    detectable = (normal.inv_cdf(1 - alpha / hypotheses) + normal.inv_cdf(power)) * math.sqrt(365 / tested)
    feasible = hypothesized >= detectable
    power_at_prior = normal.cdf(hypothesized * math.sqrt(tested / 365) - normal.inv_cdf(1 - alpha / hypotheses))
    # A single preregistered hypothesis may run underpowered only when the plan says so:
    # low power raises missed edges, not false positives at the locked alpha.
    exception = (not feasible and acknowledged and hypotheses == 1 and plan["selection"].get("max_trials") == 1
                 and len(plan.get("trial_specs", [])) == 1)
    if acknowledged and not feasible and not exception:
        raise ValueError("power-limited registration needs exactly one hypothesis and one trial")
    return dict(status="FEASIBLE_ASSUMPTIONS" if feasible else "POWER_COST_BLOCKED",
        registration_exception="POWER_LIMITED_ACKNOWLEDGED" if exception else None, power_at_hypothesized_sharpe=power_at_prior,
        method=PORTFOLIO_METHOD, calibration_artifact=ref, calibration_days=len(values),
        calibrated_annual_sharpe=calibrated, prior_haircut=haircut, hypothesized_annual_sharpe=hypothesized,
        tested_days=tested, minimum_detectable_annual_sharpe=detectable, alpha=alpha, power=power, max_hypotheses=hypotheses,
        scientific_status="NOT_VALIDATED", shadow_allowed=False,
        limitation="Normal approximation with independent days; the prior comes from a previously seen window and is not alpha evidence.")


def assess(plan, root):
    from analysis.strategy_factory import research_governance as gov
    record = plan.get("research_feasibility")
    if record is None:
        return dict(status="NOT_VALIDATED", reason="No preregistered train-only power/cost planning record.", shadow_allowed=False)
    if isinstance(record, dict) and record.get("method") == PORTFOLIO_METHOD:
        return _assess_portfolio(plan, root, record)
    if not isinstance(record, dict) or set(record) != FIELDS or record["method"] != "train_only_power_cost_planning_v1":
        raise ValueError("complete train-only power/cost planning record required")
    ref = record["calibration_artifact"]
    if not any(item.get("role") == "context" and gov._artifact_ref_equal(root, item, ref) for item in plan["inputs"]):
        raise ValueError("power calibration must be a registered immutable context input")
    body = gov._read_verified_json(root, ref)
    rows = body.get("events")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("power calibration requires actual bounded train observations, not metadata")
    start, end = gov.instant(plan["scope"]["start"]), gov.instant(plan["split"]["train_end"])
    ids, values = set(), []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("event_id"), str) or not row["event_id"]
                or row["event_id"] in ids):
            raise ValueError("unique calibration observation IDs required")
        ids.add(row["event_id"])
        if not start <= gov.instant(row["signal_available_at"]) <= gov.instant(row["outcome_available_at"]) <= end:
            raise ValueError("calibration cannot include evaluation/holdout or unavailable outcomes")
        net = row["net_bps"]
        if isinstance(net, bool) or not isinstance(net, (int, float)) or not math.isfinite(net):
            raise ValueError("calibration net bps must be finite")
        values.append(float(net))
    profile = gov._read_verified_json(root, plan["execution"]["profile_artifact"])
    debit = record["expected_funding_debit_bps"]
    if isinstance(debit, bool) or not isinstance(debit, (int, float)) or not math.isfinite(debit) or debit < 0:
        raise ValueError("nonnegative planned funding debit required; credits cannot subsidize assumed costs")
    cost = 2 * (profile["fee_bps_per_side"] + profile["slippage_bps_per_side"]) + debit
    hours = (gov.instant(plan["scope"]["end"]) - gov.instant(plan["split"]["evaluation_start"])).total_seconds() / 3600
    upper_count = math.floor(hours) * min(len(plan["scope"]["symbols"]), profile.get("max_positions", 1))
    if type(record["expected_trades"]) is not int or not 2 <= record["expected_trades"] <= upper_count:
        raise ValueError("forecast trade count exceeds the registered hourly wallet opportunity ceiling")
    result = power_budget(expected_trades=record["expected_trades"], std_bps=stdev(values),
        effective_sample_fraction=record["effective_sample_fraction"],
        gross_edge_bps=record["hypothesized_gross_edge_bps"], cost_bps=cost,
        alpha=record["alpha"], power=record["power"], max_hypotheses=record["max_hypotheses"])
    result.update(calibration_artifact=ref, calibration_observations=len(values),
        maximum_possible_hourly_trades=upper_count,
        cost_basis="planning_roundtrip_entry_notional_plus_nonnegative_funding_debit",
        limitation="Normal planning approximation. Trade count, dependence fraction and gross edge are locked hypotheses; no real market power/PIT/alpha PASS.")
    return result


def require_new_mechanism_feasibility(plan, root):
    result = assess(plan, root)
    if result["status"] != "FEASIBLE_ASSUMPTIONS" and result.get("registration_exception") != "POWER_LIMITED_ACKNOWLEDGED":
        raise ValueError("new mechanism registration blocked by power/cost planning: " + result["status"])
    codes = {ref["path"] for ref in plan["inputs"] if ref.get("role") == "code"}
    required = {SOURCE, STATISTICS_SOURCE} | ({PORTFOLIO_SOURCE} if result["method"] == PORTFOLIO_METHOD else set())
    if not required <= codes:
        raise ValueError("power planning implementation must be source-hash bound")
    return result
