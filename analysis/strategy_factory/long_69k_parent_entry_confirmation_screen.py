# -*- coding: utf-8 -*-
"""Pre-registered N+4 entry-confirmation screen for the canonical 69k LONG.

The frozen parent fills at N+5 open.  This screen asks a narrow upstream
question: should the parent be permitted only when the last available N+4
closed bar still shows actual buy-flow continuation?  It never looks at the
post-entry path to grant permission.

Crucially, the permission mask is applied *before* non-overlap/event creation
and before the causal loss scheduler.  A rejected setup therefore does not
incorrectly consume later eligible signals.  This is a research screen only;
no result can create a candidate, shadow bundle or live configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_probe import _policy  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


VERSION = "long_69k_parent_entry_confirmation_screen_v1"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_entry_confirmation_screen_20260831.json"
FROZEN_WINDOW = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
EXPECTED_BASELINE_TRADES = 250
EXPECTED_BASELINE_BPS = 69255.74988684748
DECISION_OFFSET = 4  # N+4 closed bar; fill stays at N+5 open.


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row.get("net_return_bps", 0.0) or 0.0) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "avg_return_bps": float(values.mean()) if len(values) else None,
        "winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "loser_bps": float(losers.sum()) if len(losers) else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "loss_rate_pct": float(100.0 * len(losers) / len(values)) if len(values) else None,
    }


def _periods(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"]), int(row["signal_index"])))
    n = len(ordered)
    return {"train": ordered[: int(n * 0.60)], "tune": ordered[int(n * 0.60) : int(n * 0.80)], "lockbox": ordered[int(n * 0.80) :], "full": ordered}


def _stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {name: _summary(part) for name, part in _periods(rows).items()}


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _value(frame: pd.DataFrame, column: str, index: int) -> float | None:
    if column not in frame.columns or index < 0 or index >= len(frame):
        return None
    return _finite(frame.iloc[index][column])


def _permit_current_positive_flow(frame: pd.DataFrame, index: int) -> bool:
    flow = _value(frame, "flow_delta", index + DECISION_OFFSET)
    return flow is not None and flow >= 0.0


def _permit_two_bar_positive_flow(frame: pd.DataFrame, index: int) -> bool:
    first = _value(frame, "flow_delta", index + DECISION_OFFSET - 1)
    second = _value(frame, "flow_delta", index + DECISION_OFFSET)
    return first is not None and second is not None and first >= 0.0 and second >= 0.0


def _permit_flow_and_price_acceptance(frame: pd.DataFrame, index: int) -> bool:
    if not _permit_two_bar_positive_flow(frame, index):
        return False
    prior_close = _value(frame, "close", index + DECISION_OFFSET - 1)
    close = _value(frame, "close", index + DECISION_OFFSET)
    return prior_close is not None and close is not None and close > prior_close


PERMISSION_RULES: dict[str, Callable[[pd.DataFrame, int], bool]] = {
    "baseline_no_extra_confirmation": lambda _frame, _index: True,
    "n4_current_flow_nonnegative": _permit_current_positive_flow,
    "n3_n4_flow_nonnegative": _permit_two_bar_positive_flow,
    "n3_n4_flow_nonnegative_price_acceptance": _permit_flow_and_price_acceptance,
}


def _root_masks_and_frames() -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_DEFAULT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    masks = _choice_masks(frames, source)
    arrays = _arrays(frames)
    for gate in combo["results"][0].get("gates", []):
        _apply(masks, arrays, gate)
    return frames, masks


def _run_rule(
    frames: dict[str, pd.DataFrame],
    root_masks: dict[str, np.ndarray],
    rule_name: str,
    permission: Callable[[pd.DataFrame, int], bool],
    decision_contract: str,
) -> dict[str, Any]:
    masks: dict[str, np.ndarray] = {}
    raw_counts: dict[str, int] = {}
    permitted_counts: dict[str, int] = {}
    for symbol in SYMBOLS:
        base = root_masks[symbol].copy()
        raw_counts[symbol] = int(base.sum())
        allowed = np.zeros(len(base), dtype=bool)
        for index in np.flatnonzero(base):
            allowed[int(index)] = permission(frames[symbol], int(index))
        masks[symbol] = base & allowed
        permitted_counts[symbol] = int(masks[symbol].sum())
    extensions = _extension_mix(EXTENSION_MIX)
    base_raw, stress_raw = _policy(frames, masks, extensions)
    base, base_scheduler = apply_window(base_raw, FROZEN_WINDOW)
    stress, stress_scheduler = apply_window(stress_raw, FROZEN_WINDOW)
    return {
        "name": rule_name,
        "decision_contract": decision_contract,
        "raw_signal_counts": raw_counts,
        "permitted_signal_counts": permitted_counts,
        "base": _stats(base),
        "stress": _stats(stress),
        "scheduler": {
            "base_input_events": int(len(base_raw)), "base_accepted_events": int(len(base)), "base_skipped_by_loss_window": int(base_scheduler["skipped_trades"]),
            "stress_input_events": int(len(stress_raw)), "stress_accepted_events": int(len(stress)), "stress_skipped_by_loss_window": int(stress_scheduler["skipped_trades"]),
        },
        "diagnostic": {
            "base_events": base,
            "stress_events": stress,
        },
    }


def _compact(result: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    output = {key: value for key, value in result.items() if key != "diagnostic"}
    full = output["base"]["full"]
    output["delta_vs_baseline_bps"] = (
        float(full["net_return_bps"] - baseline["base"]["full"]["net_return_bps"])
        if baseline is not None else 0.0
    )
    output["decision"] = "SCREEN_ONLY"
    return output


def screen_from_rules(
    rules: dict[str, Callable[[pd.DataFrame, int], bool]],
    *,
    hypothesis: str,
    screen_name: str,
    decision_contract: str = "permission reads through closed N+4; permitted setup fills at the pre-existing N+5 open",
    information_boundary: str = "N+4 closed data only; no MFE, MAE, later price or terminal outcome enters permission",
) -> dict[str, Any]:
    frames, masks = _root_masks_and_frames()
    raw = [_run_rule(frames, masks, name, permission, decision_contract) for name, permission in rules.items()]
    baseline = raw[0]
    baseline_summary = baseline["base"]["full"]
    if baseline_summary["trade_count"] != EXPECTED_BASELINE_TRADES or abs(float(baseline_summary["net_return_bps"]) - EXPECTED_BASELINE_BPS) > 1e-5:
        raise RuntimeError("entry-confirmation baseline no longer reproduces the canonical 69k parent")
    return {
        "schema_version": VERSION,
        "report": screen_name,
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "hypothesis": hypothesis,
        "pre_registered_rules": list(rules),
        "baseline_reference": baseline_summary,
        "results": [_compact(item, baseline) for item in raw],
        "methodology": {
            "mask_application": "before non-overlap and scheduler; rejected setups do not consume later candidate signals",
            "information_boundary": information_boundary,
            "decision_contract": decision_contract,
            "selection": "none; fixed sign-based rules only",
            "next_gate": "Only a robust base/stress/train/tune/lockbox result may proceed to shifted/random and independent-engine validation."
        },
        "decision": {"status": "SCREEN_COMPLETE_NOT_A_CANDIDATE"},
    }


def build_report() -> dict[str, Any]:
    return screen_from_rules(
        PERMISSION_RULES,
        hypothesis="Observed positive taker/large-flow continuation at N+4 is a permission signal, not merely a descriptive post-entry label.",
        screen_name="LONG_69K_PARENT_ENTRY_CONFIRMATION_SCREEN",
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
