# -*- coding: utf-8 -*-
"""Research-only screen for protective stop and rolling-loss-window coupling."""

from __future__ import annotations

import itertools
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
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events, _period, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_hard_stop_search import _hard_stop_row  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_hard_stop_window_screen_730d_20260829.json"
STOPS = (550.0, 600.0, 650.0)
WINDOWS = (24, 48, 72, 120)
COOLDOWNS = (24, 36, 48, 72)
LOSS_COUNTS = (2, 3)


def _stats(rows: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, Any]:
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    chunks = np.array_split(np.asarray(sorted(recent, key=lambda r: str(r["signal_time"])), dtype=object), 6)
    nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {"full": _summary(rows), "recent_120d": _summary(recent), "holdout_219d": _summary(holdout), "walk_forward_recent_120d": {"window_nets": nets, "positive_windows": int(sum(v > 0 for v in nets)), "windows": len(nets), "status": "PASS" if sum(v > 0 for v in nets) >= 5 else "FAIL"}, "hard_stop_count": int(sum(row.get("exit_reason") == "HARD_STOP" for row in rows))}


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    base.sort(key=lambda r: str(r["signal_time"]))
    stress.sort(key=lambda r: str(r["signal_time"]))
    end = max(pd.Timestamp(r["signal_time"]) for r in base)
    results: list[dict[str, Any]] = []
    for stop, window, cooldown, count in itertools.product(STOPS, WINDOWS, COOLDOWNS, LOSS_COUNTS):
        spec = WindowSpec(f"global_loss{count}_window{window}h_pause{cooldown}h", "global", count, window, cooldown)
        stopped = [_hard_stop_row(r, frames[str(r["symbol"])], stop, stress=False) for r in base]
        stress_stopped = [_hard_stop_row(r, frames[str(r["symbol"])], stop, stress=True) for r in stress]
        accepted, diag = apply_window(stopped, spec)
        stress_accepted, stress_diag = apply_window(stress_stopped, spec)
        stats = _stats(accepted, end)
        stats["stress"] = _summary(stress_accepted)
        results.append({"name": f"stop{int(stop)}__{spec.name}", "stop_bps": stop, "window_spec": spec.__dict__, "stats": stats, "diagnostics": {"input_trades": len(stopped), "accepted_trades": len(accepted), "skipped_trades": int(diag["skipped_trades"]), "trigger_count": int(diag["trigger_count"]), "stress_skipped_trades": int(stress_diag["skipped_trades"])}})
    results.sort(key=lambda x: (int(x["stats"]["walk_forward_recent_120d"]["positive_windows"]), float(x["stats"]["full"]["net_return_bps"]), float(x["stats"]["recent_120d"]["net_return_bps"])), reverse=True)
    report = {"schema_version": "long_50k_hard_stop_window_screen_v1", "report": "LONG_50K_HARD_STOP_WINDOW_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX}, "contract": {"stop_grid_bps": list(STOPS), "window_hours": list(WINDOWS), "cooldown_hours": list(COOLDOWNS), "loss_counts": list(LOSS_COUNTS), "stop_fill": "first low breach; adverse gap fills at bar open", "selection": "predeclared screen; full controls required"}, "results": results, "interpretation": "Screen only; no result creates a candidate or runtime configuration."}
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for item in report["results"][:25]:
        stats = item["stats"]
        print(item["name"], "full", round(stats["full"]["net_return_bps"], 2), "loss", round(stats["full"]["loss_bps_abs"], 2), "recent", round(stats["recent_120d"]["net_return_bps"], 2), "hold", round(stats["holdout_219d"]["net_return_bps"], 2), "WF", f"{stats['walk_forward_recent_120d']['positive_windows']}/{stats['walk_forward_recent_120d']['windows']}")
    print(f"Saved: {args.save}")
