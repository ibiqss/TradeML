#!/usr/bin/env python3
"""Generate exact rolling backtest references for forward shadow trades."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.rolling_shadow_parity import run_rolling_parity


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-dir", action="append", required=True)
    parser.add_argument(
        "--registry",
        default="analysis/reports/shadow_paper_candidate_registry.json",
    )
    args = parser.parse_args()
    registry = Path(args.registry)
    if not registry.is_absolute():
        registry = ROOT / registry
    reports = []
    for value in args.runtime_dir:
        runtime_dir = Path(value)
        reports.append(
            run_rolling_parity(
                root=ROOT,
                runtime_dir=runtime_dir,
                registry_path=registry,
            )
        )
    print(json.dumps([item["summary"] for item in reports], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
