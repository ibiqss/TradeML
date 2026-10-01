# -*- coding: utf-8 -*-
"""Test a bounded signal-time funding-crowding veto for the 69k LONG parent.

The diagnostic's only directionally stable signal-time context was funding:
the highest funding-z bucket had lower average return in train, tune and the
historical lockbox.  This screen tests two economically standard, fixed
vetoes--above mean and above +1 standard deviation--without a parameter grid.
It is a causal signal-time permission test, not a sizing study.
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

from analysis.strategy_factory.long_69k_parent_entry_confirmation_screen import _value, screen_from_rules  # noqa: E402


DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_funding_crowding_screen_20260831.json"


def _funding_at_most(frame: pd.DataFrame, index: int, threshold: float) -> bool:
    value = _value(frame, "funding_z_48", index)
    return value is not None and value <= threshold


RULES = {
    "baseline_no_extra_confirmation": lambda _frame, _index: True,
    "signal_funding_z_lte_0": lambda frame, index: _funding_at_most(frame, index, 0.0),
    "signal_funding_z_lte_1": lambda frame, index: _funding_at_most(frame, index, 1.0),
}


def build_report() -> dict:
    return screen_from_rules(
        RULES,
        hypothesis="A long setup in unusually positive funding is more exposed to crowded-long unwind; signal-time funding above a fixed crowding threshold is a veto, not a return label.",
        screen_name="LONG_69K_PARENT_FUNDING_CROWDING_SCREEN",
        decision_contract="permission reads the published funding state on closed signal candle N; permitted setup still fills at N+5 open",
        information_boundary="Closed signal-candle funding only; no post-signal price, flow, MFE, MAE or terminal outcome enters permission",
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
