from __future__ import annotations

import json
from pathlib import Path

for name in (
    "short_70k_active_feature_interaction_search_1h_730d_20260901.json",
    "short_70k_active_feature_interaction_by_regime_1h_730d_20260901.json",
):
    path = Path("analysis/reports") / name
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(f"FILE {name} coarse_count={doc.get('coarse_count')}")
    top = doc.get("coarse_top", {})
    if isinstance(top, dict):
        for regime, rows in top.items():
            print(f"  {regime}")
            for row in (rows if isinstance(rows, list) else [] )[:10]:
                print("   ", row)
    for row in doc.get("full_validation", [])[:20]:
        mr = row.get("mechanism_research", {})
        pooled = row.get("pooled", {})
        print("  VAL", mr, pooled.get("full"), row.get("status"))
