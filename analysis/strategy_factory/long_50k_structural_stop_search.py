# -*- coding: utf-8 -*-
"""Research-only structural-stop search for the frozen 50k LONG alpha.

Stops are derived only from the closed signal candle and are applied
intrabar from the scheduled entry.  The rolling loss window is then replayed
on the resulting close outcomes.  This module is diagnostic and never writes
strategy, shadow, or live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402
from analysis.strategy_factory.risk_contract import apply_risk_sizing  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_structural_stop_search_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
MAX_STOP_BPS = 650.0
STRUCTURAL_SPECS = (
    ("low20_prev", 0.0),
    ("low20_prev", 0.25),
    ("low20_prev", 0.50),
    ("low20_prev", 1.00),
    ("low50_prev", 0.0),
    ("low50_prev", 0.25),
    ("low50_prev", 0.50),
    ("low50_prev", 1.00),
    ("low48_prev", 0.0),
    ("low48_prev", 0.25),
    ("low48_prev", 0.50),
    ("low48_prev", 1.00),
    ("low96_prev", 0.0),
    ("low96_prev", 0.25),
    ("low96_prev", 0.50),
    ("low96_prev", 1.00),
    ("atr14", 0.5),
    ("atr14", 1.0),
    ("atr14", 1.5),
    ("atr14", 2.0),
)


def _structural_stop(row: dict, frame: pd.DataFrame, anchor: str, buffer: float) -> float | None:
    signal_index = int(row["signal_index"])
    entry = float(row["entry_price"])
    if signal_index < 0 or signal_index >= len(frame) or not np.isfinite(entry) or entry <= 0:
        return None
    try:
        atr = float(frame.iloc[signal_index].get("atr14", np.nan))
    except (TypeError, ValueError):
        atr = float("nan")
    if not np.isfinite(atr) or atr <= 0:
        return None
    if anchor == "atr14":
        raw_stop = entry - float(buffer) * atr
    else:
        level = float(frame.iloc[signal_index].get(anchor, np.nan))
        if not np.isfinite(level) or level <= 0:
            return None
        raw_stop = level - float(buffer) * atr
    if not np.isfinite(raw_stop) or raw_stop <= 0 or raw_stop >= entry:
        return None
    distance_bps = (entry - raw_stop) / entry * 10000.0
    effective_bps = min(float(distance_bps), MAX_STOP_BPS)
    return float(entry * (1.0 - effective_bps / 10000.0))


def _apply_stop(row: dict, frame: pd.DataFrame, anchor: str, buffer: float, *, stress: bool) -> dict:
    updated = dict(row)
    stop_price = _structural_stop(row, frame, anchor, buffer)
    if stop_price is None:
        updated["initial_stop_price"] = None
        updated["structural_stop_valid"] = False
        return updated
    updated["initial_stop_price"] = stop_price
    updated["structural_stop_price"] = stop_price
    updated["structural_stop_valid"] = True
    entry_index = int(row["entry_index"])
    deadline = int(row["exit_index"])
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    entry = float(row["entry_price"])
    for current in range(entry_index, deadline + 1):
        if lows[current] > stop_price:
            continue
        bar_open = float(opens[current])
        exit_price = bar_open if bar_open <= stop_price else stop_price
        gross = (exit_price / entry - 1.0) * 10000.0
        fees = float(row.get("fees_bps", 0.0))
        slip = float(row.get("slippage_bps", 0.0))
        stress_bps = float(row.get("stress_bps", 0.0)) if stress else 0.0
        updated.update(
            {
                "exit_index": int(current),
                "exit_time": pd.Timestamp(frame.index[current]).isoformat(),
                "exit_price": float(exit_price),
                "bars_held": int(current - entry_index + 1),
                "gross_return_bps": float(gross),
                "net_return_bps": float(gross - fees - slip - stress_bps),
                "stress_bps": stress_bps,
                "exit_reason": "STRUCTURAL_STOP",
            }
        )
        return updated
    return updated


def _stats(rows: list[dict], end: pd.Timestamp) -> dict:
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    ordered = sorted(recent, key=lambda row: str(row["signal_time"]))
    chunks = np.array_split(ordered, 6)
    nets = [float(_summary(list(chunk))["net_return_bps"]) for chunk in chunks if len(chunk)]
    return {
        "full": _summary(rows),
        "recent_120d": _summary(recent),
        "holdout_219d": _summary(holdout),
        "walk_forward_recent_120d": {"window_nets": nets, "positive_windows": int(sum(value > 0 for value in nets)), "windows": len(nets), "status": "PASS" if sum(value > 0 for value in nets) >= 5 else "FAIL"},
        "structural_stop_count": int(sum(row.get("exit_reason") == "STRUCTURAL_STOP" for row in rows)),
        "invalid_stop_count": int(sum(not bool(row.get("structural_stop_valid")) for row in rows)),
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict:
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    results = []
    for anchor, buffer in STRUCTURAL_SPECS:
        stopped = [_apply_stop(row, frames[str(row["symbol"])], anchor, buffer, stress=False) for row in base]
        stress_stopped = [_apply_stop(row, frames[str(row["symbol"])], anchor, buffer, stress=True) for row in stress]
        accepted, diagnostics = apply_window(stopped, OVERLAY)
        stress_accepted, stress_diagnostics = apply_window(stress_stopped, OVERLAY)
        stats = _stats(accepted, end)
        stats["stress"] = _summary(stress_accepted)
        risk_rows, risk_metrics, risk_gates = apply_risk_sizing(accepted, leverage=10.0, risk_budget_pct=0.05, max_stop_pct=MAX_STOP_BPS / 10000.0)
        results.append(
            {
                "name": f"{anchor}_buffer{buffer:g}atr",
                "spec": {"anchor": anchor, "buffer_atr": buffer, "max_stop_bps": MAX_STOP_BPS},
                "stats": stats,
                "risk_metrics": risk_metrics,
                "risk_gates": risk_gates,
                "diagnostics": {"skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"], "stress_skipped_trades": stress_diagnostics["skipped_trades"]},
            }
        )
    results.sort(key=lambda item: (item["stats"]["walk_forward_recent_120d"]["positive_windows"], item["stats"]["recent_120d"]["net_return_bps"], item["stats"]["full"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_structural_stop_search_v1",
        "report": "LONG_50K_STRUCTURAL_STOP_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {"stop_context": "closed signal candle only", "stop_effective": "entry bar onward", "gap_fill": "adverse bar open", "max_stop_bps": MAX_STOP_BPS, "overlay": OVERLAY.__dict__, "risk_profile": {"leverage": 10.0, "risk_budget_pct": 0.05}, "selection": "predeclared structural grid; requires full controls"},
        "results": results,
        "interpretation": "Structural stop outcomes and wallet metrics are diagnostic only; no candidate or runtime state is created.",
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
        print(item["name"], round(item["stats"]["full"]["net_return_bps"], 2), round(item["stats"]["full"]["loss_bps_abs"], 2), round(item["stats"]["recent_120d"]["net_return_bps"], 2), item["stats"]["walk_forward_recent_120d"], "stops", item["stats"]["structural_stop_count"], "risk", item["risk_gates"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
