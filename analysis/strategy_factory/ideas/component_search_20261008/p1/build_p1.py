"""Build the P1 component programs and portfolio JSON (draft, not registered)."""
import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\ibiş\Desktop\TradeBOTU")
sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from research.strategies.rule_lifecycle_contract import empty_lifecycle  # noqa: E402
from research.strategies.rule_program import (  # noqa: E402
    LIFECYCLE_PORTFOLIO_SCHEMA, LIFECYCLE_PROGRAM_SCHEMA, history_requirement, validate_program,
)

OUT = ROOT / "analysis/strategy_factory/ideas/component_search_20261008/p1"
SYMBOLS = ["BTC", "ETH", "SOL"]
F = lambda name: {"feature": name}
V = lambda value: {"value": value}
NEVER = {"left": {"field": "close"}, "op": "le", "right": V(0)}

COMMON = {
    "ret1": dict(op="pct_change", arg={"field": "close"}, bars=1),
    "sigma1h": dict(op="rolling_std", arg=F("ret1"), bars=720, min_periods=720),
    "sigma1h_prev": dict(op="lag", arg=F("sigma1h"), bars=1),
}


def lifecycle(**policies):
    value = dict(empty_lifecycle(), schema_version="registered_rule_lifecycle_v2",
                 signal_exit=None, continuation=None, position_risk=None, risk_budget=None, exposure_limit=None,
                 take_profit=None, scale_out=None, link_group=None, maker_entry=None)
    value.update(policies)
    return value


def trend(side):
    sign = 1 if side == "LONG" else -1
    cmp_, flip = ("gt", "lt") if side == "LONG" else ("lt", "gt")
    features = dict(copy.deepcopy(COMMON),
                    ret720=dict(op="pct_change", arg={"field": "close"}, bars=720),
                    band=dict(op="multiply", left=F("sigma1h"), right=V(sign * 0.5 * math.sqrt(720))),
                    vol24=dict(op="multiply", left=F("sigma1h"), right=V(math.sqrt(24))))
    return dict(
        schema_version=LIFECYCLE_PROGRAM_SCHEMA, side=side, timeframe="1h",
        fields=["open", "high", "low", "close", "volume"], context={}, features=features,
        setup={"left": F("ret720"), "op": cmp_, "right": V(0)},
        trigger={"left": F("ret720"), "op": cmp_, "right": F("band")},
        confirmation={"left": F("vol24"), "op": "gt", "right": V(0)},
        invalidation=copy.deepcopy(NEVER),
        entry=dict(latency_bars=0, max_receipt_delay_seconds=60, decision_cadence_hours=4),
        exit=dict(horizon_bars=72, mode="open"),
        lifecycle=lifecycle(
            signal_exit=dict(schema_version="closed_signal_exit_v1", min_hold_bars=1,
                             condition={"left": F("ret720"), "op": flip, "right": V(0)}),
            continuation=dict(schema_version="closed_signal_continuation_v1", max_horizon_bars=288),
            position_risk=dict(schema_version="closed_volatility_position_risk_v1", volatility=F("vol24"),
                               stop_multiple=3., min_stop_fraction=.01, max_stop_fraction=.15,
                               risk_per_trade_pct=.5, max_notional_multiple=3.),
            risk_budget=dict(schema_version="component_risk_budget_v1", max_gross_exposure_pct=60., max_open_stop_risk_pct=3.),
            maker_entry=dict(schema_version="maker_limit_entry_v1", offset_bps=5., ttl_bars=2, maker_fee_bps_per_side=2.)))


def shock():
    features = dict(copy.deepcopy(COMMON),
                    body=dict(op="subtract", left=dict(op="divide", left={"field": "close"}, right={"field": "open"}), right=V(1)),
                    shock_level=dict(op="multiply", left=F("sigma1h_prev"), right=V(-3.)),
                    vol_median=dict(op="rolling_median", arg={"field": "volume"}, bars=720, min_periods=720),
                    vol_median_prev=dict(op="lag", arg=F("vol_median"), bars=1),
                    vol_ratio=dict(op="divide", left={"field": "volume"}, right=F("vol_median_prev")),
                    vol24=dict(op="multiply", left=F("sigma1h"), right=V(math.sqrt(24))))
    return dict(
        schema_version=LIFECYCLE_PROGRAM_SCHEMA, side="LONG", timeframe="1h",
        fields=["open", "high", "low", "close", "volume"], context={}, features=features,
        setup={"left": F("body"), "op": "le", "right": F("shock_level")},
        trigger={"left": F("vol_ratio"), "op": "ge", "right": V(3)},
        confirmation={"left": F("vol24"), "op": "gt", "right": V(0)},
        invalidation=copy.deepcopy(NEVER),
        entry=dict(latency_bars=0, max_receipt_delay_seconds=60),
        exit=dict(horizon_bars=24, mode="open"),
        lifecycle=lifecycle(
            position_risk=dict(schema_version="closed_volatility_position_risk_v1", volatility=F("vol24"),
                               stop_multiple=2., min_stop_fraction=.01, max_stop_fraction=.15,
                               risk_per_trade_pct=.25, max_notional_multiple=3.),
            risk_budget=dict(schema_version="component_risk_budget_v1", max_gross_exposure_pct=30., max_open_stop_risk_pct=1.)))


def portfolio():
    children = [("C1_LONG", "P1_C1_TREND_LONG", trend("LONG")), ("C1_SHORT", "P1_C1_TREND_SHORT", trend("SHORT")),
                ("C2_LONG", "P1_C2_SHOCK_REBOUND_LONG", shock())]
    components = [dict(component_id=cid, candidate_id=cand, candidate_version="p1_draft_20261009", symbols=list(SYMBOLS),
                       program=child, program_hash=canonical_hash(child)) for cid, cand, child in children]
    return dict(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA, side="MIXED", timeframe="1h",
                fields=["open", "high", "low", "close", "volume"], context={},
                entry=dict(latency_bars=0, max_receipt_delay_seconds=60), exit=dict(horizon_bars=72, mode="open"),
                components=components, component_priority=[c["component_id"] for c in components],
                conflict_policy="registered_component_priority_one_net_position",
                lifecycle=lifecycle(exposure_limit=dict(schema_version="net_directional_exposure_v1", max_net_exposure_pct=60.)))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    selected = portfolio()
    for c in selected["components"]:
        validate_program(c["program"])
        print(c["component_id"], "ok, history", history_requirement(c["program"]))
    validate_program(selected)
    print("portfolio ok, hash", canonical_hash(selected))
    for c in selected["components"]:
        (OUT / f"program_{c['component_id'].lower()}.json").write_text(json.dumps(c["program"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "portfolio_p1.json").write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
