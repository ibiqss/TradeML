# -*- coding: utf-8 -*-
"""Research-only causal thesis-failure exit search for the frozen 50k alpha."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events, _period, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_thesis_failure_exit_search_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
# Predeclared first-pass grid.  The full cartesian product is intentionally not
# run here: each candidate requires a causal replay of every trade in both base
# and stress scenarios.  These values cover the plausible separation points
# identified by the autopsy; only survivors should be promoted to a full-control
# validation run.
ARM_AGES = (12, 18, 24)
RETURN_MAXES = (-100.0, -200.0, -300.0)
STALE_MINS = (8, 12)
MFE_MAXES = (200.0, 500.0, 1000.0)
FLOW_MAXES: tuple[float | None, ...] = (None, 0.0)
FLOW_LOOKBACKS = (4, 8)


def _exit_row(row: dict, frame: pd.DataFrame, rule: dict, *, stress: bool) -> dict:
    updated = dict(row)
    entry_index = int(row["entry_index"])
    deadline = int(row["exit_index"])
    entry = float(row["entry_price"])
    if deadline <= entry_index or not math.isfinite(entry) or entry <= 0:
        return updated
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    flow = pd.to_numeric(frame.get("flow_delta"), errors="coerce").to_numpy(dtype=float) if "flow_delta" in frame else np.full(len(frame), np.nan)
    peak_mfe = 0.0
    stale = 0
    for current in range(entry_index, deadline + 1):
        favorable = (high[current] / entry - 1.0) * 10000.0
        if favorable > peak_mfe:
            peak_mfe = favorable
            stale = 0
        else:
            stale += 1
        age = current - entry_index + 1
        if age < int(rule["arm_age"]) or current >= len(frame) - 1:
            continue
        current_return = (close[current] / entry - 1.0) * 10000.0
        if current_return > float(rule["return_max"]) or peak_mfe > float(rule["mfe_max"]) or stale < int(rule["stale_min"]):
            continue
        lookback = int(rule["flow_lookback"])
        flow_slice = flow[max(entry_index, current - lookback + 1) : current + 1]
        flow_mean = float(np.nanmean(flow_slice)) if np.isfinite(flow_slice).any() else math.nan
        flow_max = rule["flow_max"]
        if flow_max is not None and (not math.isfinite(flow_mean) or flow_mean > float(flow_max)):
            continue
        next_index = current + 1
        exit_price = float(opens[next_index])
        gross = (exit_price / entry - 1.0) * 10000.0
        fees = float(row.get("fees_bps", 0.0))
        slippage = float(row.get("slippage_bps", 0.0))
        stress_bps = float(row.get("stress_bps", 0.0)) if stress else 0.0
        updated.update(
            {
                "exit_index": int(next_index),
                "exit_time": pd.Timestamp(frame.index[next_index]).isoformat(),
                "exit_price": exit_price,
                "bars_held": int(next_index - entry_index + 1),
                "gross_return_bps": float(gross),
                "net_return_bps": float(gross - fees - slippage - stress_bps),
                "stress_bps": stress_bps,
                "exit_reason": "THESIS_FAILURE_NEXT_OPEN",
                "thesis_failure_rule": dict(rule),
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
        "thesis_failure_exit_count": int(sum(row.get("exit_reason") == "THESIS_FAILURE_NEXT_OPEN" for row in rows)),
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict:
    base, stress = _build_events(combo_path, EXTENSION_MIX)
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base.sort(key=lambda row: str(row["signal_time"]))
    stress.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    rules = [
        {"arm_age": age, "return_max": ret, "stale_min": stale, "mfe_max": mfe, "flow_max": flow, "flow_lookback": lookback}
        for age, ret, stale, mfe, flow, lookback in itertools.product(ARM_AGES, RETURN_MAXES, STALE_MINS, MFE_MAXES, FLOW_MAXES, FLOW_LOOKBACKS)
    ]
    results = []
    for rule in rules:
        stopped = [_exit_row(row, frames[str(row["symbol"])], rule, stress=False) for row in base]
        stress_stopped = [_exit_row(row, frames[str(row["symbol"])], rule, stress=True) for row in stress]
        accepted, diagnostics = apply_window(stopped, OVERLAY)
        stress_accepted, stress_diagnostics = apply_window(stress_stopped, OVERLAY)
        stats = _stats(accepted, end)
        stats["stress"] = _summary(stress_accepted)
        results.append(
            {
                "name": "__".join(f"{key}{value:g}" if isinstance(value, (int, float)) else f"{key}{value if value is not None else 'none'}" for key, value in rule.items()),
                "rule": rule,
                "stats": stats,
                "diagnostics": {"input_trades": len(stopped), "accepted_trades": len(accepted), "skipped_trades": diagnostics["skipped_trades"], "trigger_count": diagnostics["trigger_count"], "stress_skipped_trades": stress_diagnostics["skipped_trades"]},
            }
        )
    results.sort(key=lambda item: (item["stats"]["walk_forward_recent_120d"]["positive_windows"], item["stats"]["recent_120d"]["net_return_bps"], item["stats"]["full"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_thesis_failure_exit_search_v1",
        "report": "LONG_50K_THESIS_FAILURE_EXIT_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {"decision": "closed candle only", "fill": "next bar open", "rolling_overlay": OVERLAY.__dict__, "rule_count": len(rules), "selection": "predeclared grid; requires full controls"},
        "results": results,
        "interpretation": "Causal thesis-failure exits are descriptive research only; no result creates a candidate or runtime configuration.",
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
        print(item["name"], round(item["stats"]["full"]["net_return_bps"], 2), round(item["stats"]["full"]["loss_bps_abs"], 2), round(item["stats"]["recent_120d"]["net_return_bps"], 2), item["stats"]["walk_forward_recent_120d"], "exits", item["stats"]["thesis_failure_exit_count"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
