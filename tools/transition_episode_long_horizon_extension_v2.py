# -*- coding: utf-8 -*-
"""Research-only predeclared Transition LONG horizon extension.

This changes only the fixed maturity grid of the existing standalone episode
catalog.  It never unions mechanisms or creates strategy/shadow artifacts.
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


def run(scope_days: int = 1800) -> dict:
    base.HORIZONS = (960, 1200, 1440, 1680, 1920)
    report = base.run(scope_days=max(180, int(scope_days)))
    report["schema_version"] = "transition_episode_long_horizon_extension_v2"
    report["report"] = "TRANSITION_EPISODE_LONG_HORIZON_EXTENSION_V2"
    report["horizon_extension"] = {
        "bars": list(base.HORIZONS),
        "source_catalog": "transition_episode_long_search_v1",
        "policy": "same standalone mechanism catalog; one first hit per episode/symbol; no cross-family combination",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=1800)
    parser.add_argument("--save", default="analysis/reports/transition_episode_long_horizon_extension_v2_1800d_20260902.json")
    args = parser.parse_args()
    report = run(args.scope_days)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in report["rows"][:40]:
        print(row["mechanism"], f"w{row['entry_window_bars']}", f"h{row['horizon_bars']}", row["full"], "hold", row["holdout"], "recent", row["recent_120d"])


if __name__ == "__main__":
    main()
