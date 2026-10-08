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


def assess(plan, root):
    from analysis.strategy_factory import research_governance as gov
    record = plan.get("research_feasibility")
    if record is None:
        return dict(status="NOT_VALIDATED", reason="No preregistered train-only power/cost planning record.", shadow_allowed=False)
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
    if result["status"] != "FEASIBLE_ASSUMPTIONS":
        raise ValueError("new mechanism registration blocked by power/cost planning: " + result["status"])
    codes = {ref["path"] for ref in plan["inputs"] if ref.get("role") == "code"}
    if not {SOURCE, STATISTICS_SOURCE} <= codes:
        raise ValueError("power planning implementation must be source-hash bound")
    return result
