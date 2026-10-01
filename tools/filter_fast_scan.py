from __future__ import annotations

import json
from pathlib import Path

rows = json.loads(Path("analysis/reports/short_70k_fast_ranker_quantile_scan_1h_730d_20260902.json").read_text(encoding="utf-8"))["rows"]
for regime in ("SIDEWAYS_LOWVOL", "TRANSITION"):
    print("REGIME", regime)
    cand = [r for r in rows if r["regime"] == regime and r["full"]["net_bps"] >= 70000 and r["recent_120d"]["net_bps"] > 0 and r["holdout"]["net_bps"] > 0]
    cand.sort(key=lambda r: (-r["mc_10k"]["p05_final_bps"] if r["mc_10k"]["p05_final_bps"] is not None else 1e18, -r["full"]["net_bps"]))
    for r in cand:
        print({k:r[k] for k in ("horizon_bars","quantile","counts","full","recent_120d","holdout","walk_forward","mc_10k")})
