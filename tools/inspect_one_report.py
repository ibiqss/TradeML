from __future__ import annotations

import json
import sys
from pathlib import Path

name = sys.argv[1] if len(sys.argv) > 1 else "short_70k_causal_ranker_1h_730d_20260901.json"
idx = int(sys.argv[2]) if len(sys.argv) > 2 else 1
doc = json.loads((Path("analysis/reports") / name).read_text(encoding="utf-8"))
row = doc.get("canonical_validation", [])[idx]
print("keys", sorted(row.keys()))
print("pooled keys", sorted(row.get("pooled", {}).keys()))
print("monte", row.get("monte_carlo"))
print("controls", row.get("controls"))
print("row", str(row)[:8000])
print("trade field type", type(row.get("trades")), "len", len(row.get("trades", [])) if isinstance(row.get("trades"), list) else None)
if isinstance(row.get("trades"), list):
    print("first trade", row["trades"][:2])
