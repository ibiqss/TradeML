# -*- coding: utf-8 -*-
"""Descriptive trailing-window audit for the frozen rolling-loss candidate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _period,
    _summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_rolling_loss_window_audit_730d_20260829.json"
SPEC = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
WINDOWS = (30, 60, 90, 120, 180, 270, 365, 540, 730)


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict:
    base, _ = _build_events(combo_path, EXTENSION_MIX)
    base.sort(key=lambda row: str(row["signal_time"]))
    candidate, diagnostics = apply_window(base, SPEC)
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    windows = []
    for days in WINDOWS:
        raw = _period(base, end, days)
        selected = _period(candidate, end, days)
        raw_summary = _summary(raw)
        selected_summary = _summary(selected)
        windows.append(
            {
                "days": days,
                "baseline": raw_summary,
                "candidate": selected_summary,
                "delta": {
                    "net_return_bps": float(selected_summary["net_return_bps"] - raw_summary["net_return_bps"]),
                    "loss_bps_abs": float(selected_summary["loss_bps_abs"] - raw_summary["loss_bps_abs"]),
                    "trade_count": int(selected_summary["trade_count"] - raw_summary["trade_count"]),
                },
            }
        )
    per_symbol = {}
    for symbol in ("BTC", "ETH", "SOL"):
        raw = [row for row in base if str(row["symbol"]) == symbol]
        selected = [row for row in candidate if str(row["symbol"]) == symbol]
        per_symbol[symbol] = {
            "baseline": _summary(raw),
            "candidate": _summary(selected),
            "delta_net_bps": float(_summary(selected)["net_return_bps"] - _summary(raw)["net_return_bps"]),
            "delta_loss_bps": float(_summary(selected)["loss_bps_abs"] - _summary(raw)["loss_bps_abs"]),
        }
    report = {
        "schema_version": "long_50k_rolling_loss_window_audit_v1",
        "report": "LONG_50K_ROLLING_LOSS_WINDOW_AUDIT",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "extension_mix": EXTENSION_MIX,
        },
        "as_of": end.isoformat(),
        "overlay": {
            "name": SPEC.name,
            "scope": SPEC.scope,
            "loss_count": SPEC.loss_count,
            "window_hours": SPEC.window_hours,
            "cooldown_hours": SPEC.cooldown_hours,
            "outcomes_available_at": "exit_time",
        },
        "input_trades": len(base),
        "candidate_trades": len(candidate),
        "diagnostics": {"skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"]},
        "windows": windows,
        "per_symbol": per_symbol,
        "interpretation": "Trailing-window description only; no window re-tuning or promotion is performed.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for item in report["windows"]:
        print(item["days"], "d", "base", round(item["baseline"]["net_return_bps"], 2), "candidate", round(item["candidate"]["net_return_bps"], 2), "delta", round(item["delta"]["net_return_bps"], 2), "loss_delta", round(item["delta"]["loss_bps_abs"], 2), "n", item["candidate"]["trade_count"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
