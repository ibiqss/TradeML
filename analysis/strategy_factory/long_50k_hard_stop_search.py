# -*- coding: utf-8 -*-
"""Research-only hard-stop path search for the frozen rolling-window alpha."""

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
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_hard_stop_search_730d_20260829.json"
STOP_BPS = (None, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 800.0, 900.0)
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)


def _hard_stop_row(row: dict, frame: pd.DataFrame, stop_bps: float | None, *, stress: bool) -> dict:
    updated = dict(row)
    if stop_bps is None:
        return updated
    entry_index = int(row["entry_index"])
    deadline = int(row["exit_index"])
    entry = float(row["entry_price"])
    stop_price = entry * (1.0 - float(stop_bps) / 10000.0)
    updated["initial_stop_price"] = float(stop_price)
    # Preserve the unmodified horizon so independent parity can replay a
    # stopped trade against the scheduled close when no breach occurred.
    updated["scheduled_exit_index"] = int(deadline)
    updated["scheduled_exit_time"] = pd.Timestamp(frame.index[deadline]).isoformat()
    updated["hard_stop_valid"] = True
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    hit = None
    for current in range(entry_index, deadline + 1):
        if lows[current] <= stop_price:
            bar_open = float(opens[current])
            hit = (current, bar_open if bar_open <= stop_price else stop_price)
            break
    if hit is None:
        return updated
    exit_index, exit_price = hit
    gross = (exit_price / entry - 1.0) * 10000.0
    fees = float(row.get("fees_bps", 0.0))
    slippage = float(row.get("slippage_bps", 0.0))
    stress_bps = float(row.get("stress_bps", 0.0)) if stress else 0.0
    updated.update(
        {
            "exit_index": int(exit_index),
            "exit_time": pd.Timestamp(frame.index[exit_index]).isoformat(),
            "exit_price": float(exit_price),
            "bars_held": int(exit_index - entry_index + 1),
            "gross_return_bps": float(gross),
            "net_return_bps": float(gross - fees - slippage - stress_bps),
            "stress_bps": stress_bps,
            "exit_reason": "HARD_STOP",
            "hard_stop_bps": float(stop_bps),
        }
    )
    return updated


def _stats(rows: list[dict], end: pd.Timestamp) -> dict:
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    ordered = sorted(recent, key=lambda row: str(row["signal_time"]))
    import numpy as np
    chunks = np.array_split(ordered, 6)
    nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {
        "full": _summary(rows),
        "recent_120d": _summary(recent),
        "holdout_219d": _summary(holdout),
        "walk_forward_recent_120d": {"window_nets": nets, "positive_windows": int(sum(value > 0 for value in nets)), "windows": len(nets), "status": "PASS" if sum(value > 0 for value in nets) >= 5 else "FAIL"},
        "hard_stop_count": int(sum(row.get("exit_reason") == "HARD_STOP" for row in rows)),
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict:
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    results = []
    for stop_bps in STOP_BPS:
        base_stopped = [_hard_stop_row(row, frames[str(row["symbol"])], stop_bps, stress=False) for row in base]
        stress_stopped = [_hard_stop_row(row, frames[str(row["symbol"])], stop_bps, stress=True) for row in stress]
        accepted, diagnostics = apply_window(base_stopped, OVERLAY)
        stress_accepted, stress_diagnostics = apply_window(stress_stopped, OVERLAY)
        stats = _stats(accepted, end)
        stats["stress"] = _summary(stress_accepted)
        results.append(
            {
                "name": "no_hard_stop" if stop_bps is None else f"hard_stop_{int(stop_bps)}bps",
                "stop_bps": stop_bps,
                "stats": stats,
                "diagnostics": {"input_trades": len(base_stopped), "accepted_trades": len(accepted), "skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"], "stress_hard_stop_count": int(sum(row.get("exit_reason") == "HARD_STOP" for row in stress_stopped)), "stress_skipped_trades": stress_diagnostics["skipped_trades"]},
            }
        )
    results.sort(key=lambda item: (item["stats"]["walk_forward_recent_120d"]["positive_windows"], item["stats"]["recent_120d"]["net_return_bps"], item["stats"]["full"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_hard_stop_search_v1",
        "report": "LONG_50K_HARD_STOP_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {"entry_path": "N open; first low breach; adverse gap fills at bar open", "stop_effective": "entry bar onward", "overlay": OVERLAY.__dict__, "selection": "predeclared stop grid; requires full validation"},
        "results": results,
        "interpretation": "Hard-stop path outcomes are diagnostic only. No result creates a candidate or live configuration.",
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
    result = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for item in result["results"]:
        print(item["name"], round(item["stats"]["full"]["net_return_bps"], 2), round(item["stats"]["full"]["loss_bps_abs"], 2), round(item["stats"]["recent_120d"]["net_return_bps"], 2), item["stats"]["walk_forward_recent_120d"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
