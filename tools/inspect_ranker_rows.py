from __future__ import annotations

import json
from pathlib import Path

for name in (
    "short_70k_causal_ranker_1h_730d_20260901.json",
    "short_70k_causal_ranker_coin_setup_shift_mc10000_1h_730d_20260902.json",
    "short_70k_transition_horizon_router_mc10000_1h_730d_20260902.json",
    "short_70k_causal_ranker_symbol_latency_profile_1h_730d_20260901.json",
):
    p = Path("analysis/reports") / name
    if not p.exists():
        continue
    doc = json.loads(p.read_text(encoding="utf-8"))
    print("FILE", name)
    rows = doc.get("canonical_validation", doc.get("results", []))
    if isinstance(rows, dict):
        rows = list(rows.values())
    for row in rows:
        if not isinstance(row, dict):
            continue
        mr = row.get("mechanism_research", {})
        pld = row.get("pooled", {})
        full = pld.get("full", {}) if isinstance(pld, dict) else {}
        recent = pld.get("recent_120d", {}) if isinstance(pld, dict) else {}
        hold = pld.get("holdout", {}) if isinstance(pld, dict) else {}
        gates = row.get("gates", {})
        failed = [k for k,v in gates.items() if (v.get("status") if isinstance(v,dict) else v)=="FAIL"]
        print(mr.get("regime"), mr.get("horizon_bars"), mr.get("family"), "full",round(float(full.get("net_return_bps") or 0),1),full.get("trade_count"),"recent",round(float(recent.get("net_return_bps") or 0),1),recent.get("trade_count"),"hold",round(float(hold.get("net_return_bps") or 0),1),hold.get("trade_count"),"status",row.get("status"),"fails",failed)
