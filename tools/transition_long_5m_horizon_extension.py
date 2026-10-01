# -*- coding: utf-8 -*-
"""Research-only wrapper extending the 5m TRANSITION LONG horizon grid."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import transition_long_5m_search as base


def run(scope_days: int = 1800) -> dict:
    # 5m bars: 192=16h, 288=24h, 576=2d, 960=3.3d, 1440=5d.
    base.HORIZONS = (192, 288, 576, 960, 1440)
    return base.run_search(scope_days=max(180, int(scope_days)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=1800)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/transition_long_5m_horizon_extension_1800d_20260902.json")
    args = parser.parse_args()
    report = run(args.scope_days)
    report["schema_version"] = "transition_long_5m_horizon_extension_v1"
    report["report"] = "TRANSITION_LONG_5M_HORIZON_EXTENSION"
    report["research_only"] = True
    report["strategy_candidate_generation"] = False
    report["live_promotion"] = False
    report["extension"] = {"horizons_bars": [192, 288, 576, 960, 1440], "scope_days": int(args.scope_days), "selection": "inherited train-first 5m search; no promotion"}
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {target} ranked={len(report.get('ranked', []))} candidates={report.get('candidate_count')}")
    for row in report.get("ranked", [])[: max(1, int(args.top_n))]:
        full, train, hold = row.get("full", {}), row.get("train", {}), row.get("holdout", {})
        print(row.get("family"), row.get("params"), "h", row.get("horizon_bars"), "n", full.get("trades"), "full", round(float(full.get("net_return_bps") or 0), 1), "train", round(float(train.get("net_return_bps") or 0), 1), "hold", round(float(hold.get("net_return_bps") or 0), 1), flush=True)


if __name__ == "__main__":
    main()
