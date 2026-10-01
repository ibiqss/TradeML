# -*- coding: utf-8 -*-
"""Research-only composition of causal loss gates and horizon extensions.

Entry gates are imported from the chronological 70/30 lockbox screen.  The
extension menu is fixed before this run and is evaluated only from the closed
48th-bar context.  Tune is used for display ranking; the lockbox remains
untouched by selection.  No strategy, shadow or live artifact is written.
"""

from __future__ import annotations

import argparse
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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import DEV_ENTRY_GATE, _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402
from analysis.strategy_factory.long_50k_continuation_grid import _delta_stats, _period, _split_bounds  # noqa: E402


GATE_REPORT_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_lockbox_search_expanded_730d_20260829.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_gate_extension_full_composition_730d_20260829.json"

SOL_ORIGINAL = {"scope": "SOL", "name": "sol_oi_shock_h96", "horizon": 96, "conditions": [{"scope": "SOL", "feature": "oi6", "operator": "ge", "threshold": 0.0010801461861917883}, {"scope": "SOL", "feature": "shock", "operator": "ge", "threshold": 0.7290683712425301}]}
SOL_GUARDED = {"scope": "SOL", "name": "sol_oi_shock_close_ge_neg100_h96", "horizon": 96, "conditions": [*SOL_ORIGINAL["conditions"], {"scope": "SOL", "feature": "close_ret_bps", "operator": "ge", "threshold": -100.0}]}
ETH_NONE = None
ETH_FLOW = {"scope": "ETH", "name": "eth_mae_neg339_flow_ge_0_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "flow", "operator": "ge", "threshold": 0.0}]}
ETH_RECOVERY = {"scope": "ETH", "name": "eth_mae_neg339_recovery_ge_neg100_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "close_ret_bps", "operator": "ge", "threshold": -100.0}]}
BTC_ORIGINAL = {"scope": "BTC", "name": "btc_shock_h96", "horizon": 96, "conditions": [{"scope": "BTC", "feature": "shock", "operator": "ge", "threshold": 0.912894314738893}]}
BTC_GUARDED = {"scope": "BTC", "name": "btc_shock_close_ge_neg100_h96", "horizon": 96, "conditions": [*BTC_ORIGINAL["conditions"], {"scope": "BTC", "feature": "close_ret_bps", "operator": "ge", "threshold": -100.0}]}

EXTENSION_MENU = [
    ("orig_none_orig", {"SOL": SOL_ORIGINAL, "BTC": BTC_ORIGINAL}),
    ("guard_flow_guard", {"SOL": SOL_GUARDED, "ETH": ETH_FLOW, "BTC": BTC_GUARDED}),
    ("guard_recovery_guard", {"SOL": SOL_GUARDED, "ETH": ETH_RECOVERY, "BTC": BTC_GUARDED}),
    ("guard_none_guard", {"SOL": SOL_GUARDED, "BTC": BTC_GUARDED}),
    ("orig_flow_orig", {"SOL": SOL_ORIGINAL, "ETH": ETH_FLOW, "BTC": BTC_ORIGINAL}),
    ("guard_flow_orig", {"SOL": SOL_GUARDED, "ETH": ETH_FLOW, "BTC": BTC_ORIGINAL}),
]


def _gate_list(gate_report: dict[str, Any], limit: int) -> list[tuple[int, list[dict[str, Any]]]]:
    options: list[tuple[int, list[dict[str, Any]], float]] = [(0, [DEV_ENTRY_GATE], float("inf"))]
    for item in gate_report.get("results", []):
        if float(item.get("lockbox_delta_net_bps", 0.0)) < 0:
            continue
        gates = item.get("gates") or []
        if gates:
            options.append((int(item.get("rank", 0)), list(gates), float(item.get("lockbox_delta_net_bps", 0.0))))
    options.sort(key=lambda value: (-value[2], value[0]))
    seen: set[str] = set()
    result: list[tuple[int, list[dict[str, Any]]]] = []
    for rank, gates, _ in options:
        key = canonical_hash(gates)
        if key in seen:
            continue
        seen.add(key)
        result.append((rank, gates))
        if len(result) >= max(1, int(limit)):
            break
    return result


def _run(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], extensions: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alts = _stress_alternatives(frames, base)
    stress_base = [stress_alts[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alts]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    return _multiscope_rows(base, alternatives, contexts, extensions), _multiscope_rows(stress_base, stress_alts, contexts, extensions)


def run(*, gate_report_path: Path = GATE_REPORT_DEFAULT, save_path: Path = SAVE_DEFAULT, gate_limit: int = 8, extension_limit: int = 6) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    gate_report = json.loads(gate_report_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original_rows, _ = _run(frames, base_masks, {})
    original_rows.sort(key=lambda row: str(row["signal_time"]))
    bounds = _split_bounds(original_rows)
    choices = _gate_list(gate_report, gate_limit)
    results: list[dict[str, Any]] = []
    for gate_rank, gates in choices:
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        for gate in gates:
            _apply(masks, arrays, gate)
        for extension_name, extensions in EXTENSION_MENU[: max(1, int(extension_limit))]:
            rows, stress_rows = _run(frames, masks, extensions)
            rows.sort(key=lambda row: str(row["signal_time"]))
            stress_rows.sort(key=lambda row: str(row["signal_time"]))
            splits = _delta_stats(rows, original_rows, bounds)
            results.append({
                "gate_rank": gate_rank,
                "entry_gates": gates,
                "extension_name": extension_name,
                "extensions": extensions,
                "full": _summary(rows),
                "recent_120d": _summary(_period(rows, max(pd.Timestamp(row["signal_time"]) for row in original_rows), 120)),
                "holdout_219d": _summary(_period(rows, max(pd.Timestamp(row["signal_time"]) for row in original_rows), 219)),
                "stress": _summary(stress_rows),
                "splits": splits,
                "recent_window_nets": [float(_summary(chunk)["net_return_bps"]) for chunk in np.array_split(np.asarray(_period(rows, max(pd.Timestamp(row["signal_time"]) for row in original_rows), 120), dtype=object), 6) if len(chunk)],
            })
    results.sort(key=lambda item: (float(item["splits"]["tune"]["delta_net_bps"]), float(item["splits"]["train"]["delta_net_bps"])), reverse=True)
    report = {
        "schema_version": "long_50k_gate_extension_full_composition_v1",
        "report": "LONG_50K_GATE_EXTENSION_FULL_COMPOSITION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "gate_report": str(gate_report_path.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash"), "gate_report_hash": gate_report.get("report_hash")},
        "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "extension_decision": "closed bar 48", "selection": "gate shortlist from prior 70/30 screen; extension menu fixed; tune ranking only"},
        "baseline": _summary(original_rows),
        "gate_count": len(choices),
        "extension_menu": [name for name, _ in EXTENSION_MENU[: max(1, int(extension_limit))]],
        "results": results,
        "interpretation": "Composition screen only. Full/holdout/stress values are evidence; no result is shadow/live approval until complete controls, rolling WF and independent parity pass.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "baseline": report["baseline"], "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-report", default=str(GATE_REPORT_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--gate-limit", type=int, default=8)
    parser.add_argument("--extension-limit", type=int, default=6)
    args = parser.parse_args()
    report = run(gate_report_path=Path(args.gate_report), save_path=Path(args.save), gate_limit=max(1, int(args.gate_limit)), extension_limit=max(1, int(args.extension_limit)))
    for item in report["results"][:30]:
        print("gate", item["gate_rank"], item["extension_name"], "full", round(item["full"]["net_return_bps"], 1), "recent", round(item["recent_120d"]["net_return_bps"], 1), "hold", round(item["holdout_219d"]["net_return_bps"], 1), "train", round(item["splits"]["train"]["delta_net_bps"], 1), "tune", round(item["splits"]["tune"]["delta_net_bps"], 1), "lock", round(item["splits"]["lockbox"]["delta_net_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
