# -*- coding: utf-8 -*-
"""Test seller-flow absorption as an N+4 permission rule for the 69k LONG.

The positive-flow continuation screen was rejected: it removed the core's
best expectancy.  This separate, fixed three-rule screen tests the opposite
market mechanism without tuning a threshold: sell-initiated flow after the
setup may be a pullback/absorption opportunity only if price holds rather
than confirming the sell pressure.  It shares the exact canonical mask,
extension and scheduler replay with the parent reference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_69k_parent_entry_confirmation_screen import (  # noqa: E402
    DECISION_OFFSET,
    _value,
    screen_from_rules,
)


DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_absorption_entry_screen_20260831.json"


def _permit_current_nonpositive_flow(frame: pd.DataFrame, index: int) -> bool:
    flow = _value(frame, "flow_delta", index + DECISION_OFFSET)
    return flow is not None and flow <= 0.0


def _permit_two_bar_nonpositive_flow(frame: pd.DataFrame, index: int) -> bool:
    first = _value(frame, "flow_delta", index + DECISION_OFFSET - 1)
    second = _value(frame, "flow_delta", index + DECISION_OFFSET)
    return first is not None and second is not None and first <= 0.0 and second <= 0.0


def _permit_seller_absorption_price_hold(frame: pd.DataFrame, index: int) -> bool:
    """Two seller-flow bars whose second close does not confirm the selloff."""

    if not _permit_two_bar_nonpositive_flow(frame, index):
        return False
    prior_close = _value(frame, "close", index + DECISION_OFFSET - 1)
    current_close = _value(frame, "close", index + DECISION_OFFSET)
    return prior_close is not None and current_close is not None and current_close >= prior_close


RULES = {
    "baseline_no_extra_confirmation": lambda _frame, _index: True,
    "n4_seller_flow_nonpositive": _permit_current_nonpositive_flow,
    "n3_n4_seller_flow_nonpositive": _permit_two_bar_nonpositive_flow,
    "n3_n4_seller_flow_price_hold": _permit_seller_absorption_price_hold,
}


def build_report() -> dict:
    return screen_from_rules(
        RULES,
        hypothesis="After the frozen 1h setup, N+3/N+4 net sell flow is a pullback only when price holds through it; a positive-flow follow-through is not assumed to be continuation.",
        screen_name="LONG_69K_PARENT_ABSORPTION_ENTRY_SCREEN",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT), help="report JSON path")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["decision"]["status"], "results": [{"name": item["name"], "full": item["base"]["full"], "delta": item["delta_vs_baseline_bps"]} for item in report["results"]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
