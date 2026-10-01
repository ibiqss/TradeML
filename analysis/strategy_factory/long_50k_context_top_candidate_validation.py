# -*- coding: utf-8 -*-
"""Strict LONG-only validation of development-random-pass context cells.

The cells were selected from the development-only random-control screen.  The
final lockbox is not used for selection here.  This audit keeps the frozen
69k LONG signal/entry/exit ledger intact and never creates a candidate,
shadow bundle, or live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory import long_50k_context_weight_validation as validation

SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_top_candidate_validation_730d_20260830.json"
SOURCE_SCREEN = ROOT / "analysis/reports/long_50k_context_random_screen_730d_20260830_weight_escalation.json"

# These definitions are fixed from the earlier development-only shortlist.
# They are not chosen from the lockbox in this run.
HYPOTHESES = (
    {
        "name": "range_low_body_low",
        "description": "range-position low tertile with low body-to-range tertile",
        "conditions": (("range_position", 1, "body_to_range", 1),),
    },
    {
        "name": "range_low_impulse_low",
        "description": "range-position low tertile with low signed impulse/ATR tertile",
        "conditions": (("range_position", 1, "impulse_signed_atr", 1),),
    },
    {
        "name": "range_low_close_location_low",
        "description": "range-position low tertile with low close-location tertile",
        "conditions": (("range_position", 1, "close_location_signed", 1),),
    },
    {
        "name": "volume_mid_breadth_mid",
        "description": "middle volume-percentile tertile with middle cross-sectional-rank tertile",
        "conditions": (("volume_percentile", 2, "cross_sectional_rank", 2),),
    },
    {
        "name": "volatility_change_low_breadth_mid",
        "description": "low volatility-change tertile with middle cross-sectional-rank tertile",
        "conditions": (("volatility_change", 1, "cross_sectional_rank", 2),),
    },
    {
        "name": "range_mid_relative_strength_mid",
        "description": "range-position middle tertile with middle 24-bar relative strength",
        "conditions": (("range_position", 2, "relative_strength", 2),),
    },
)


def run(*, combo_path: Path, save_path: Path) -> dict:
    # Reuse the already-audited strict implementation.  The mutation is local
    # to this process and does not modify the original validator's source.
    validation.HYPOTHESES = HYPOTHESES
    validation.WEIGHTS = (2.00, 2.50, 2.75, 3.00)
    report = validation.run(combo_path=combo_path, save_path=save_path)
    report["selection"]["source_screen"] = str(SOURCE_SCREEN.relative_to(ROOT))
    report["selection"]["source_screen_hash"] = canonical_hash(json.loads(SOURCE_SCREEN.read_text(encoding="utf-8"))) if SOURCE_SCREEN.exists() else None
    report["selection"]["lockbox_used_for_selection"] = False
    report["report_hash"] = canonical_hash(report)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(validation.COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for item in report["results"]:
        full = item["summary"]["full"]
        lock = item["summary"]["lockbox"]
        print(
            f"{item['hypothesis']} w{item['support_weight']:.2f} support={item['support_full']} "
            f"full={full['net_return_bps']:.1f} lock={lock['net_return_bps']:.1f} "
            f"stress={item['stress']['net_return_bps']:.1f} "
            f"shift={item['shifted_controls']['status']} rand={item['random_control']['status']} "
            f"wf={item['walk_forward']['status']} mc={item['monte_carlo']['status']}"
        )
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
