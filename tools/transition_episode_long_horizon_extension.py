# -*- coding: utf-8 -*-
"""Run the predeclared Transition episode catalog at longer horizons.

This is a research-only extension of ``transition_episode_long_search``.  It
keeps its causal episode entry, non-overlap policy, and fixed costs; only the
holding-horizon grid is extended to test whether the apparent Transition
continuation is a genuinely longer-lived effect.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import transition_episode_long_search as base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope-days", type=int, default=1800)
    parser.add_argument("--save", default="analysis/reports/transition_episode_long_horizon_extension_1800d_20260902.json")
    args = parser.parse_args()
    base.HORIZONS = (576, 720, 960, 1440)
    report = base.run(scope_days=max(180, int(args.scope_days)))
    report["schema_version"] = "transition_episode_long_horizon_extension_v1"
    report["report"] = "TRANSITION_EPISODE_LONG_HORIZON_EXTENSION"
    report["horizon_extension"] = {"bars": list(base.HORIZONS), "source_catalog": "transition_episode_long_search_v1"}
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in report["rows"][:20]:
        print(row["mechanism"], row["entry_window_bars"], row["horizon_bars"], row["full"], row["holdout"], row["recent_120d"])


if __name__ == "__main__":
    main()
