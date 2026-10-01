# -*- coding: utf-8 -*-
"""Descriptive rolling-window audit for the frozen 50k breaker candidate.

No parameters are selected here.  The extension mix and the causal breaker
are fixed before the audit; each trailing window is reported against the same
unfiltered fixed mix.  The module is research-only and never promotes a
candidate or writes runtime state.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    BEST_MIX,
    COMBO_DEFAULT,
    BreakerSpec,
    _build_events,
    _period,
    apply_breaker,
)
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _summary  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_circuit_breaker_rolling_audit_730d_20260829.json"
SPEC = BreakerSpec(name="global_loss2_pause48h", scope="global", loss_streak=2, cooldown_hours=48)
WINDOWS = (30, 60, 90, 120, 180, 270, 365, 540, 730)


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, extension_mix: str = BEST_MIX) -> dict[str, Any]:
    base, _ = _build_events(combo_path, extension_mix)
    base.sort(key=lambda row: str(row["signal_time"]))
    candidate, diagnostics = apply_breaker(base, SPEC)
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    windows: list[dict[str, Any]] = []
    for days in WINDOWS:
        raw = _period(base, end, days)
        selected = _period(candidate, end, days)
        raw_summary = _summary(raw)
        selected_summary = _summary(selected)
        windows.append(
            {
                "days": int(days),
                "baseline": raw_summary,
                "candidate": selected_summary,
                "delta": {
                    "net_return_bps": float(selected_summary["net_return_bps"] - raw_summary["net_return_bps"]),
                    "loss_bps_abs": float(selected_summary["loss_bps_abs"] - raw_summary["loss_bps_abs"]),
                    "trade_count": int(selected_summary["trade_count"] - raw_summary["trade_count"]),
                },
            }
        )
    report = {
        "schema_version": "long_50k_combo_circuit_breaker_rolling_audit_v1",
        "report": "LONG_50K_COMBO_CIRCUIT_BREAKER_ROLLING_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": extension_mix,
        },
        "as_of": end.isoformat(),
        "breaker": {"name": SPEC.name, "scope": SPEC.scope, "loss_streak": SPEC.loss_streak, "cooldown_hours": SPEC.cooldown_hours},
        "input_trades": len(base),
        "candidate_trades": len(candidate),
        "diagnostics": {"skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"]},
        "windows": windows,
        "interpretation": "Trailing-window description only. No window is used to re-tune the fixed mix or breaker; a positive window does not constitute forward or live evidence.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--extension-mix", default=BEST_MIX)
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save), extension_mix=str(args.extension_mix))
    for item in report["windows"]:
        print(item["days"], "d", "base", round(item["baseline"]["net_return_bps"], 2), "candidate", round(item["candidate"]["net_return_bps"], 2), "delta", round(item["delta"]["net_return_bps"], 2), "loss_delta", round(item["delta"]["loss_bps_abs"], 2), "n", item["candidate"]["trade_count"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
