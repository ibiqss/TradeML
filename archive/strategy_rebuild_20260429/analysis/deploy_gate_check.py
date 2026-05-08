# -*- coding: utf-8 -*-
"""Quick deploy gate checker for latest pipeline run.

Usage:
  py -3.13 analysis/deploy_gate_check.py
  py -3.13 analysis/deploy_gate_check.py --run-dir analysis/pipeline_runs/20260305T...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default=None)
    args = parser.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        base = ROOT / "analysis" / "pipeline_runs"
        latest = base / "latest"
        run_dir = latest
        if not (run_dir / "pipeline_summary.json").exists() or not (run_dir / "phase4_walkforward.json").exists():
            candidates = sorted(
                [d for d in base.glob("*") if d.is_dir() and d.name != "latest"],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for c in candidates:
                if (c / "pipeline_summary.json").exists() and (c / "phase4_walkforward.json").exists():
                    run_dir = c
                    break

    p4 = run_dir / "phase4_walkforward.json"
    summary = run_dir / "pipeline_summary.json"

    if not p4.exists():
        raise SystemExit(f"Missing: {p4}")

    p4_data = load_json(p4)
    sum_data = load_json(summary) if summary.exists() else {}

    promoted = int(p4_data.get("promoted_count", 0))
    rejected = int(p4_data.get("rejected_count", 0))
    reject_hist = p4_data.get("reject_reason_histogram", {})

    phase4 = sum_data.get("phase4", {})
    avg_holdout = float(phase4.get("avg_holdout_test_score", 0.0) or 0.0)

    print("DEPLOY GATE CHECK")
    print("=================")
    print(f"Run dir: {run_dir}")
    print(f"Promoted: {promoted}")
    print(f"Rejected: {rejected}")
    print(f"Avg holdout test score: {avg_holdout:.4f}")
    print(f"Top reject reasons: {reject_hist}")

    if promoted <= 0:
        print("\nNO-GO: No promoted strategy.")
        raise SystemExit(2)

    print("\nGO-CANDIDATE: At least one promoted strategy exists. Review live parity + risk before enabling.")


if __name__ == "__main__":
    main()
