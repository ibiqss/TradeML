"""Build the P2 component programs and portfolio JSON (draft, not registered).

P2 = L1 forced-selling rebound LONG (price and open interest both fall over 24h)
     + T trend LONG/SHORT (the P1 C1 definition, unchanged rules).
All components share one context block (open interest from metrics_5m).
"""
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from research.strategies.rule_program import LIFECYCLE_PORTFOLIO_SCHEMA, history_requirement, validate_program  # noqa: E402

spec = importlib.util.spec_from_file_location("build_p1", HERE.parent / "p1" / "build_p1.py")
p1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1)

SYMBOLS = ["BTC", "ETH", "SOL"]
FIELDS = ["open", "high", "low", "close", "volume", "oi_level"]
CONTEXT = {"oi_level": dict(input_kind="metrics_5m", symbol="SELF", column="sum_open_interest", max_age_seconds=600,
                            availability="diagnostic", diagnostic_delay_seconds=0, required_for_decision=True)}
F, V = p1.F, p1.V


def with_context(program):
    program = copy.deepcopy(program)
    program.update(fields=list(FIELDS), context=copy.deepcopy(CONTEXT))
    return program


def rebound():
    features = dict(copy.deepcopy(p1.COMMON),
                    r24=dict(op="pct_change", arg={"field": "close"}, bars=24),
                    r24_sd=dict(op="rolling_std", arg=F("r24"), bars=720, min_periods=360),
                    zr=dict(op="divide", left=F("r24"), right=F("r24_sd")),
                    oi24=dict(op="pct_change", arg={"field": "oi_level"}, bars=24),
                    oi24_mean=dict(op="rolling_mean", arg=F("oi24"), bars=720, min_periods=360),
                    oi24_sd=dict(op="rolling_std", arg=F("oi24"), bars=720, min_periods=360),
                    zo=dict(op="divide", left=dict(op="subtract", left=F("oi24"), right=F("oi24_mean")), right=F("oi24_sd")),
                    vol24=dict(op="multiply", left=F("sigma1h"), right=V(math.sqrt(24))))
    return with_context(dict(
        schema_version=p1.LIFECYCLE_PROGRAM_SCHEMA, side="LONG", timeframe="1h", fields=list(FIELDS), context={}, features=features,
        setup={"left": F("zr"), "op": "le", "right": V(-1)},
        trigger={"left": F("zo"), "op": "le", "right": V(-1)},
        confirmation={"left": F("vol24"), "op": "gt", "right": V(0)},
        invalidation=copy.deepcopy(p1.NEVER),
        entry=dict(latency_bars=0, max_receipt_delay_seconds=60),
        exit=dict(horizon_bars=72, mode="open"),
        lifecycle=p1.lifecycle(
            position_risk=dict(schema_version="closed_volatility_position_risk_v1", volatility=F("vol24"),
                               stop_multiple=3., min_stop_fraction=.01, max_stop_fraction=.15,
                               risk_per_trade_pct=.5, max_notional_multiple=3.),
            risk_budget=dict(schema_version="component_risk_budget_v1", max_gross_exposure_pct=30., max_open_stop_risk_pct=1.5))))


def portfolio():
    children = [("LIQ_REBOUND_LONG", "LIQ_REBOUND_LONG", rebound()),
                ("TREND_LONG", "TREND_LONG", with_context(p1.trend("LONG"))),
                ("TREND_SHORT", "TREND_SHORT", with_context(p1.trend("SHORT")))]
    components = [dict(component_id=cid, candidate_id=cand, candidate_version="p2_draft_20261010", symbols=list(SYMBOLS),
                       program=child, program_hash=canonical_hash(child)) for cid, cand, child in children]
    return dict(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, side="MIXED", timeframe="1h", fields=list(FIELDS), context=copy.deepcopy(CONTEXT),
                entry=dict(latency_bars=0, max_receipt_delay_seconds=60), exit=dict(horizon_bars=72, mode="open"),
                components=components, component_priority=[c["component_id"] for c in components],
                conflict_policy="registered_component_priority_one_net_position",
                lifecycle=p1.lifecycle(exposure_limit=dict(schema_version="net_directional_exposure_v1", max_net_exposure_pct=60.)))


if __name__ == "__main__":
    selected = portfolio()
    for c in selected["components"]:
        validate_program(c["program"])
        print(c["component_id"], "ok, history", history_requirement(c["program"]))
    validate_program(selected)
    print("portfolio ok, hash", canonical_hash(selected))
    for c in selected["components"]:
        (HERE / f"program_{c['component_id'].lower()}.json").write_text(json.dumps(c["program"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (HERE / "portfolio_p2.json").write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
