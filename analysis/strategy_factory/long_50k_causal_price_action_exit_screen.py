# -*- coding: utf-8 -*-
"""Small pre-registered causal price-action exit screen for the frozen 69k LONG.

The screen is deliberately narrow.  It uses only state through the current
closed candle and is intended to answer whether a *combined* structural
failure is more useful than a PnL/stale-only exit.  It is evidence, not a
promotion path.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT, _build_events, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_recovery_failure_research import _set_exit, _state_at, _summary_for, _prepare_frame  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_causal_price_action_exit_screen_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
REFERENCE_REPORT = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"


POLICIES: tuple[dict[str, Any], ...] = (
    {"name": "baseline_69k"},
    {
        "name": "combined_failure_age12",
        "min_age": 12,
        "stale_min": 6,
        "flow_max": 0.0,
        "peer_max": 0.0,
        "require_structural_break": False,
        "confirm_bars": 1,
    },
    {
        "name": "combined_failure_age18_structural",
        "min_age": 18,
        "stale_min": 8,
        "flow_max": 0.0,
        "peer_max": 0.0,
        "require_structural_break": True,
        "confirm_bars": 1,
    },
    {
        "name": "combined_failure_age12_structural",
        "min_age": 12,
        "stale_min": 6,
        "flow_max": 0.0,
        "peer_max": 0.0,
        "require_structural_break": True,
        "confirm_bars": 1,
    },
    {
        "name": "combined_failure_age12_two_close_bars",
        "min_age": 12,
        "stale_min": 6,
        "flow_max": 0.0,
        "peer_max": 0.0,
        "require_structural_break": True,
        "confirm_bars": 2,
    },
    {
        "name": "early_exhaustion_age12_structural",
        "min_age": 12,
        "stale_min": 6,
        "flow_max": 0.0,
        "peer_max": 0.0,
        "require_structural_break": True,
        "require_prior_mfe": 100.0,
        "confirm_bars": 1,
    },
)


def _finite(frame: dict[str, Any], name: str, index: int) -> float | None:
    values = frame.get(name)
    if values is None or index < 0 or index >= len(values):
        return None
    try:
        value = float(values[index])
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _prepare_context_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Use the shared state arrays and retain context columns needed by gates."""

    prepared = _prepare_frame(frame)
    for name in ("peer_basket_return_24", "range_position48", "low48_prev", "close_location"):
        if name in frame.columns:
            prepared[name] = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    return prepared


def _state_ok(row: dict[str, Any], frame: dict[str, Any], current: int, policy: dict[str, Any]) -> bool:
    state = _state_at(frame, row, current)
    close_ret = float(state.get("close_ret_bps", np.nan))
    stale = float(state.get("bars_since_high", np.nan))
    flow = _finite(frame, "flow_delta", current)
    peer = _finite(frame, "peer_basket_return_24", current)
    close_loc = _finite(frame, "close_location", current)
    range_pos = _finite(frame, "range_position48", current)
    prior_low = _finite(frame, "low48_prev", current)
    close = _finite(frame, "close", current)
    if not (math.isfinite(close_ret) and math.isfinite(stale) and flow is not None and peer is not None):
        return False
    if close_ret >= 0.0 or stale < float(policy["stale_min"]):
        return False
    if flow > float(policy["flow_max"]) or peer > float(policy["peer_max"]):
        return False
    if float(policy.get("require_prior_mfe", 0.0)) > 0.0 and float(state.get("mfe_bps", np.nan)) < float(policy["require_prior_mfe"]):
        return False
    if policy.get("require_structural_break"):
        structural = (
            close_loc is not None and close_loc <= 0.45
            and range_pos is not None and range_pos <= 0.45
            and prior_low is not None and close is not None and close < prior_low
        )
        if not structural:
            return False
    return True


def _apply_policy(row: dict[str, Any], frame: dict[str, Any], policy: dict[str, Any], *, stress: bool) -> dict[str, Any]:
    if policy["name"] == "baseline_69k":
        return dict(row)
    updated = dict(row)
    entry = int(row["entry_index"])
    deadline = int(row["exit_index"])
    min_age = int(policy["min_age"])
    confirm = int(policy.get("confirm_bars", 1))
    for current in range(entry + min_age - 1, deadline + 1):
        if not _state_ok(row, frame, current, policy):
            continue
        if confirm >= 2:
            previous = current - 1
            if previous < entry or not _state_ok(row, frame, previous, policy):
                continue
        return _set_exit(row, frame, current + 1, f"CAUSAL_PA_FAILURE_{policy['name']}", stress=stress)
    return updated


def _comparison(base: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    b = {(str(r["symbol"]), int(r["signal_index"])): r for r in base}
    c = {(str(r["symbol"]), int(r["signal_index"])): r for r in candidate}
    saved = sacrificed = 0.0
    saved_count = sacrificed_count = 0
    for key in set(b) & set(c):
        br = float(b[key].get("net_return_bps", 0.0))
        cr = float(c[key].get("net_return_bps", 0.0))
        if br < 0.0 and cr > br:
            saved += cr - br
            saved_count += 1
        if br > 0.0 and cr < br:
            sacrificed += br - cr
            sacrificed_count += 1
    return {
        "matched_trades": len(set(b) & set(c)),
        "loss_saved_bps": float(saved),
        "loss_saved_count": int(saved_count),
        "winner_sacrificed_bps": float(sacrificed),
        "winner_sacrificed_count": int(sacrificed_count),
        "loss_saved_to_winner_sacrificed": float(saved / sacrificed) if sacrificed > 0.0 else None,
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    base, base_diag = apply_window(raw_base, OVERLAY)
    stress_base, stress_diag = apply_window(raw_stress, OVERLAY)
    base.sort(key=lambda r: str(r["signal_time"]))
    raw_frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prepare_context_frame(frame) for symbol, frame in raw_frames.items()}
    times = [pd.Timestamp(row["signal_time"]) for row in base]
    boundaries = {"tune_start": times[max(1, int(len(times) * 0.60))], "lock_start": times[max(2, int(len(times) * 0.80))], "recent_start": max(times) - pd.Timedelta(days=120)}
    results: list[dict[str, Any]] = []
    for policy in POLICIES:
        if policy["name"] == "baseline_69k":
            candidate, candidate_stress = base, stress_base
        else:
            changed = [_apply_policy(row, frames[str(row["symbol"])], policy, stress=False) for row in raw_base]
            changed_stress = [_apply_policy(row, frames[str(row["symbol"])], policy, stress=True) for row in raw_stress]
            candidate, _ = apply_window(changed, OVERLAY)
            candidate_stress, _ = apply_window(changed_stress, OVERLAY)
        summary = _summary_for(candidate, boundaries)
        summary["stress"] = _summary(candidate_stress)
        results.append({
            "name": policy["name"],
            "policy": policy,
            "summary": summary,
            "comparison_vs_69k": _comparison(base, candidate),
            "exit_count": int(sum(str(r.get("exit_reason", "")).startswith("CAUSAL_PA_FAILURE_") for r in candidate)),
        })
    report: dict[str, Any] = {
        "schema_version": "long_50k_causal_price_action_exit_screen_v1",
        "report": "LONG_50K_CAUSAL_PRICE_ACTION_EXIT_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"reference_report": REFERENCE_REPORT, "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "overlay": OVERLAY.__dict__},
        "contract": {"entry_unchanged": True, "closed_candle_only": True, "next_open_fill": True, "overlay_recomputed": True, "rules_preregistered": True, "path_labels_not_used": True, "split": "60% train / 20% tune / 20% untouched lockbox"},
        "reference_baseline": {"base": _summary(base), "stress": _summary(stress_base), "raw_input": len(raw_base), "accepted": len(base), "skipped": base_diag["skipped_trades"], "stress_skipped": stress_diag["skipped_trades"]},
        "results": results,
        "interpretation": "A combined price-action/context failure may be considered only if tune, lockbox and stress improve while loss saved materially exceeds winner sacrificed. This screen never creates a candidate or shadow bundle.",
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
    for result in report["results"]:
        summary = result["summary"]
        comparison = result["comparison_vs_69k"]
        print(result["name"], "full", round(summary["full"]["net_return_bps"], 2), "tune", round(summary["tune"]["net_return_bps"], 2), "lock", round(summary["lockbox"]["net_return_bps"], 2), "stress", round(summary["stress"]["net_return_bps"], 2), "saved", round(comparison["loss_saved_bps"], 2), "sacrificed", round(comparison["winner_sacrificed_bps"], 2), "exits", result["exit_count"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
