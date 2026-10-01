# -*- coding: utf-8 -*-
"""Research-only screen for protective stops across frozen extension mixes.

The 50k entry alpha and the causal rolling loss-window overlay are frozen.  This
screen varies only the already-researched per-symbol extension mix and the
initial protective stop.  It is a screen, not a validator or promoter.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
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
from analysis.strategy_factory.long_50k_hard_stop_search import _hard_stop_row  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_stop_extension_mix_screen_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
STOP_BPS = (None, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 800.0, 900.0)
MIXES = (
    "SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96",
    "SOL_oi_shock_close_ge_neg100_h96__ETH_mae_neg339_flow_ge_0_h72__BTC_shock_h96",
    "SOL_oi_shock_close_ge_neg100_h96__ETH_mae_neg339_flow_ge_0_h72__BTC_shock_close_ge_neg100_h96",
    "SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_close_ge_neg100_h96",
    "SOL_oi_shock_h72__ETH_mae_neg339_flow_ge_0_h72__BTC_shock_h96",
    "SOL_oi_shock_h72__ETH_none__BTC_shock_h96",
    "SOL_oi_shock_h72__ETH_mae_neg339_recovery_ge_neg100_h72__BTC_shock_h96",
    "SOL_none__ETH_mae_neg339_flow_ge_0_h72__BTC_shock_h96",
    "SOL_none__ETH_none__BTC_shock_h96",
    "SOL_none__ETH_mae_neg339_recovery_ge_neg100_h72__BTC_shock_h96",
    "SOL_oi_shock_close_ge_neg100_h96__ETH_close_neg14_h60__BTC_shock_h96",
    "SOL_oi_shock_h72__ETH_close_neg14_h60__BTC_shock_h96",
)


def _period_stats(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, Any]:
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    chunks = np.array_split(np.asarray(sorted(recent, key=lambda r: str(r["signal_time"])), dtype=object), 6)
    nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {
        "full": _summary(rows),
        "recent_120d": _summary(recent),
        "holdout_219d": _summary(holdout),
        "walk_forward_recent_120d": {
            "window_nets": nets,
            "positive_windows": int(sum(value > 0 for value in nets)),
            "windows": len(nets),
            "status": "PASS" if sum(value > 0 for value in nets) >= 5 else "FAIL",
        },
        "hard_stop_count": int(sum(row.get("exit_reason") == "HARD_STOP" for row in rows)),
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    results: list[dict[str, Any]] = []
    for mix in MIXES:
        base, stress = _build_events(combo_path, mix)
        base.sort(key=lambda row: str(row["signal_time"]))
        stress.sort(key=lambda row: str(row["signal_time"]))
        end = max(pd.Timestamp(row["signal_time"]) for row in base)
        for stop_bps in STOP_BPS:
            stopped = [_hard_stop_row(row, frames[str(row["symbol"])], stop_bps, stress=False) for row in base]
            stress_stopped = [_hard_stop_row(row, frames[str(row["symbol"])], stop_bps, stress=True) for row in stress]
            accepted, diag = apply_window(stopped, OVERLAY)
            stress_accepted, stress_diag = apply_window(stress_stopped, OVERLAY)
            stats = _period_stats(accepted, end)
            stats["stress"] = _summary(stress_accepted)
            results.append(
                {
                    "name": f"{mix}__stop_{'none' if stop_bps is None else int(stop_bps)}bps",
                    "extension_mix": mix,
                    "stop_bps": stop_bps,
                    "stats": stats,
                    "diagnostics": {
                        "input_trades": len(stopped),
                        "accepted_trades": len(accepted),
                        "skipped_trades": int(diag["skipped_trades"]),
                        "trigger_count": int(diag["trigger_count"]),
                        "stress_skipped_trades": int(stress_diag["skipped_trades"]),
                    },
                }
            )
    results.sort(
        key=lambda item: (
            int(item["stats"]["walk_forward_recent_120d"]["positive_windows"]),
            float(item["stats"]["full"]["net_return_bps"]),
            float(item["stats"]["recent_120d"]["net_return_bps"]),
        ),
        reverse=True,
    )
    report = {
        "schema_version": "long_50k_stop_extension_mix_screen_v1",
        "report": "LONG_50K_STOP_EXTENSION_MIX_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/")},
        "contract": {
            "alpha_frozen": True,
            "overlay": OVERLAY.__dict__,
            "stop_path": "first low breach; adverse gap fills at bar open",
            "stop_grid_bps": list(STOP_BPS),
            "selection": "predeclared mix/stop screen; full controls required",
        },
        "results": results,
        "interpretation": "Screen only. No result creates a candidate, bundle, runtime, or live configuration.",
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
    for item in report["results"][:20]:
        stats = item["stats"]
        print(item["name"], "full", round(stats["full"]["net_return_bps"], 2), "loss", round(stats["full"]["loss_bps_abs"], 2), "recent", round(stats["recent_120d"]["net_return_bps"], 2), "hold", round(stats["holdout_219d"]["net_return_bps"], 2), "WF", f"{stats['walk_forward_recent_120d']['positive_windows']}/{stats['walk_forward_recent_120d']['windows']}")
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
