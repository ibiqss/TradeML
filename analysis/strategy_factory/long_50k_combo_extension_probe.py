# -*- coding: utf-8 -*-
"""Research-only composition of the fixed 55k loss gate with path extensions."""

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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_gate_extension_full_composition import (  # noqa: E402
    BTC_GUARDED, BTC_ORIGINAL, ETH_FLOW, ETH_RECOVERY, SOL_GUARDED, SOL_ORIGINAL,
)
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import DEV_ENTRY_GATE, _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402


COMBO_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_extension_probe_730d_20260829.json"


EXTENSIONS = {
    "guard_flow_guard": {"SOL": {"scope": "SOL", "horizon": 96, "conditions": [*SOL_GUARDED["conditions"]]}, "ETH": {"scope": "ETH", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "flow", "operator": "ge", "threshold": 0.0}]}, "BTC": {"scope": "BTC", "horizon": 96, "conditions": [*BTC_GUARDED["conditions"]]}},
    "guard_recovery_guard": {"SOL": {"scope": "SOL", "horizon": 96, "conditions": [*SOL_GUARDED["conditions"]]}, "ETH": {"scope": "ETH", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "close_ret_bps", "operator": "ge", "threshold": -100.0}]}, "BTC": {"scope": "BTC", "horizon": 96, "conditions": [*BTC_GUARDED["conditions"]]}},
    "guard_none_guard": {"SOL": {"scope": "SOL", "horizon": 96, "conditions": [*SOL_GUARDED["conditions"]]}, "BTC": {"scope": "BTC", "horizon": 96, "conditions": [*BTC_GUARDED["conditions"]]}},
    "orig_flow_orig": {"SOL": {"scope": "SOL", "horizon": 96, "conditions": [*SOL_ORIGINAL["conditions"]]}, "ETH": {"scope": "ETH", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "flow", "operator": "ge", "threshold": 0.0}]}, "BTC": {"scope": "BTC", "horizon": 96, "conditions": [*BTC_ORIGINAL["conditions"]]}},
}


def _policy(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], extensions: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    return _multiscope_rows(base, alternatives, contexts, extensions), _multiscope_rows(stress_base, stress_alt, contexts, extensions)


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    return [row for row in rows if end - pd.Timedelta(days=days) <= pd.Timestamp(row["signal_time"]) <= end]


def _wf(rows: list[dict[str, Any]]) -> list[float]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    return [float(_summary(list(chunk))["net_return_bps"]) for chunk in np.array_split(np.asarray(ordered, dtype=object), 6) if len(chunk)]


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, extension_limit: int = 4, policy_limit: int = 2, only_extension: str | None = None) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(combo_path.read_text(encoding="utf-8"))
    combo_gates = combo["results"][0]["gates"]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    root_masks = _choice_masks(frames, source)
    policies: list[tuple[str, list[dict[str, Any]], dict[str, dict[str, Any]]]] = []
    for gate_name, add_dev in (("combo_only", False), ("dev_plus_combo", True))[: max(1, int(policy_limit))]:
        masks = {s: root_masks[s].copy() for s in SYMBOLS}
        if add_dev:
            _apply(masks, arrays, DEV_ENTRY_GATE)
        for gate in combo_gates:
            _apply(masks, arrays, gate)
        extension_items = list(EXTENSIONS.items())
        if only_extension:
            extension_items = [(only_extension, EXTENSIONS[only_extension])] if only_extension in EXTENSIONS else []
        for ext_name, extensions in extension_items[: max(1, int(extension_limit))]:
            policies.append((f"{gate_name}__{ext_name}", masks, extensions))
    results: list[dict[str, Any]] = []
    for name, masks, extensions in policies:
        rows, stress = _policy(frames, masks, extensions)
        rows.sort(key=lambda row: str(row["signal_time"]))
        stress.sort(key=lambda row: str(row["signal_time"]))
        end = max(pd.Timestamp(row["signal_time"]) for row in rows)
        recent = _period(rows, end, 120)
        hold = _period(rows, end, 219)
        wf = _wf(recent)
        results.append({"name": name, "full": _summary(rows), "recent_120d": _summary(recent), "holdout_219d": _summary(hold), "stress": _summary(stress), "recent_wf": {"window_nets": wf, "positive_windows": int(sum(v > 0 for v in wf)), "windows": len(wf)}})
    results.sort(key=lambda item: (float(item["full"]["net_return_bps"]), float(item["recent_120d"]["net_return_bps"])), reverse=True)
    report = {"schema_version": "long_50k_combo_extension_probe_v1", "report": "LONG_50K_COMBO_EXTENSION_PROBE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "combo_hash": combo.get("report_hash")}, "contract": {"entry_latency_bars": 4, "base_horizon_bars": 48, "extension_decision": "closed bar 48", "selection": "fixed top-1 combo; fixed extension menu"}, "results": results, "interpretation": "Composition screen only. A high full-sample value is not a pass without fresh chronological and independent controls."}
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "results": results})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--extension-limit", type=int, default=4)
    parser.add_argument("--policy-limit", type=int, default=2)
    parser.add_argument("--only-extension", default=None)
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save), extension_limit=max(1, int(args.extension_limit)), policy_limit=max(1, int(args.policy_limit)), only_extension=args.only_extension)
    for item in report["results"]:
        print(item["name"], "n", item["full"]["trade_count"], "full", round(item["full"]["net_return_bps"], 1), "recent", round(item["recent_120d"]["net_return_bps"], 1), "hold", round(item["holdout_219d"]["net_return_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1), "wf", f"{item['recent_wf']['positive_windows']}/{item['recent_wf']['windows']}")
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
