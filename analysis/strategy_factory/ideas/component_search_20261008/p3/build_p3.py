"""Build the TREND_BREADTH_LIQ programs (draft, not registered).

TREND_BREADTH_LONG/SHORT = the frozen TREND rules plus ONE market-breadth condition:
the 30-day return of BTC, ETH and SOL all point in the trade direction (no new
parameter; same 720h lookback). LIQ_REBOUND_LONG is unchanged.
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from research.strategies.rule_program import LIFECYCLE_PORTFOLIO_SCHEMA, history_requirement, validate_program  # noqa: E402

spec = importlib.util.spec_from_file_location("build_p2", HERE.parent / "p2" / "build_p2.py")
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)
p1 = p2.p1

SYMBOLS = ["BTC", "ETH", "SOL"]
PEERS = {f"peer_{s.lower()}_close": s for s in SYMBOLS}
FIELDS = list(p2.FIELDS) + list(PEERS)
CONTEXT = dict(copy.deepcopy(p2.CONTEXT), **{alias: dict(input_kind="ohlcv_1h", symbol=s, column="close", max_age_seconds=3600,
                                                      availability="diagnostic", diagnostic_delay_seconds=0, required_for_decision=True)
                                             for alias, s in PEERS.items()})
F, V = p1.F, p1.V


def with_context(program):
    program = copy.deepcopy(program)
    program.update(fields=list(FIELDS), context=copy.deepcopy(CONTEXT))
    return program


def breadth(side):
    program = with_context(p1.trend(side))
    cmp_ = "gt" if side == "LONG" else "lt"
    for alias in PEERS:
        program["features"][f"{alias}_ret720"] = dict(op="pct_change", arg={"field": alias}, bars=720)
    program["setup"] = {"all": [copy.deepcopy(program["setup"])] + [
        {"left": F(f"{alias}_ret720"), "op": cmp_, "right": V(0)} for alias in PEERS]}
    return program


def portfolio():
    children = [("LIQ_REBOUND_LONG", "LIQ_REBOUND_LONG", with_context(p2.rebound())),
                ("TREND_BREADTH_LONG", "TREND_BREADTH_LONG", breadth("LONG")),
                ("TREND_BREADTH_SHORT", "TREND_BREADTH_SHORT", breadth("SHORT"))]
    components = [dict(component_id=cid, candidate_id=cand, candidate_version="trend_breadth_draft_20261010", symbols=list(SYMBOLS),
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
    (HERE / "portfolio_p3.json").write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
