from __future__ import annotations

import json
from pathlib import Path

doc = json.loads(Path("analysis/reports/short_70k_target_audit_20260902_scopefix.json").read_text(encoding="utf-8"))
for regime in ("SIDEWAYS_LOWVOL", "TRANSITION"):
    rows = [r for r in doc["candidates"] if str(r.get("regime", "")).upper() == regime]
    ranked = []
    for r in rows:
        fails = [k for k, v in (r.get("gate_statuses") or {}).items() if v == "FAIL"]
        # Treat absent custom gates as unknown rather than passing them.
        ranked.append((len(fails), -float(r.get("full_net_bps") or 0), r, fails))
    ranked.sort(key=lambda x: (x[0], x[1]))
    print("\n", regime)
    for n, _, r, fails in ranked[:40]:
        if float(r.get("full_net_bps") or 0) < 30000:
            continue
        print(n, round(float(r.get("full_net_bps") or 0), 1), r.get("trade_count"), round(float(r.get("recent_120d_net_bps") or 0),1), round(float(r.get("holdout_net_bps") or 0),1), round(float(r.get("stress_net_bps") or 0),1), fails, r.get("family"), r.get("artifact"))
