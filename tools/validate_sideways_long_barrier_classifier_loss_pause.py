# -*- coding: utf-8 -*-
"""Canonical 730-day validation for the dedicated SIDEWAYS LONG mechanism.

This is the explicit entry point for the SIDEWAYS_LOWVOL sleeve.  The model
itself lives in the regime-parameterized barrier classifier runner; this thin
wrapper prevents an accidental Transition/default invocation and keeps the
artifact command discoverable for review.

Research-only: no candidate, bundle, approval, live configuration, or order is
created.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.validate_transition_long_barrier_classifier_loss_pause import run
from analysis.strategy_factory.research_experiment import save_report


DEFAULT_SAVE = "analysis/reports/sideways_long_barrier_classifier_u500_d300_q70_h48_c6_p36_730d_20260903.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--up-bps", type=float, default=500.0)
    parser.add_argument("--down-bps", type=float, default=300.0)
    parser.add_argument("--horizon", type=int, choices=(12, 24, 48, 72, 96), default=48)
    parser.add_argument("--quantile", type=float, choices=(0.60, 0.65, 0.70, 0.75, 0.80), default=0.70)
    parser.add_argument("--confirmation-delay", type=int, choices=(0, 1, 2, 4, 5, 6, 8), default=6)
    parser.add_argument("--pause-hours", type=int, choices=(24, 36, 48, 60, 72), default=36)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--save", default=DEFAULT_SAVE)
    args = parser.parse_args()
    report = run(
        regime_id="SIDEWAYS_LOWVOL",
        up_bps=args.up_bps,
        down_bps=args.down_bps,
        horizon=args.horizon,
        quantile=args.quantile,
        confirmation_delay=args.confirmation_delay,
        pause_hours=args.pause_hours,
        scope_days=args.scope_days,
        random_runs=args.random_runs,
    )
    path = save_report(report, args.save)
    pooled = report.get("pooled", {})
    print("Saved:", path)
    print("status", report.get("status"), "full", pooled.get("full"), "holdout", pooled.get("holdout"), "recent", pooled.get("recent_120d"), "stress", pooled.get("stress"))
    print("gates", report.get("gates"))


if __name__ == "__main__":
    main()
