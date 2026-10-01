# -*- coding: utf-8 -*-
"""Research-only probe for recent-WF regime loss gates.

The starting policy is the previously validated top gate/extension composition.
Only a small, predeclared set of signal-time loss gates is tested.  Each gate
is an exclusion and is evaluated by exact candle replay; the recent window and
its six sub-windows are reported separately so a higher full sample cannot
hide a recent regime failure.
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
from analysis.strategy_factory.long_50k_composed_candidate_validation import _period_local, _window_nets  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402
from analysis.strategy_factory.long_50k_continuation_grid import _walk_forward  # noqa: E402


COMPOSITION_DEFAULT = ROOT / "analysis/reports/long_50k_gate_extension_full_composition_730d_20260829.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_recent_regime_filter_probe_730d_20260829.json"

FILTERS: list[dict[str, Any]] = [
    {"name": "none", "scope": "ALL", "mode": "and", "conditions": []},
    {"name": "signal_return12_le_003", "scope": "ALL", "mode": "and", "conditions": [{"feature": "signal_return12", "operator": "le", "threshold": 0.00299970813212092}]},
    {"name": "signal_range_le_0925", "scope": "ALL", "mode": "and", "conditions": [{"feature": "signal_range", "operator": "le", "threshold": 0.9246379342737909}]},
    {"name": "signal_flow_z_le_1214", "scope": "ALL", "mode": "and", "conditions": [{"feature": "signal_flow_z", "operator": "le", "threshold": 1.2144053155491639}]},
    {"name": "signal_flow_le_013", "scope": "ALL", "mode": "and", "conditions": [{"feature": "signal_flow", "operator": "le", "threshold": 0.13008840624724693}]},
    {"name": "signal_funding_z_ge_neg0528", "scope": "ALL", "mode": "and", "conditions": [{"feature": "signal_funding_z", "operator": "ge", "threshold": -0.5282643881567063}]},
    # Predeclared trend-continuation vetoes.  These are deliberately narrow
    # and symbol-specific: the current family is a long mean-reversion entry,
    # so a deeply negative closed-candle slope is a plausible ``trend still
    # running`` context.  They are probes only; thresholds are fixed before
    # this run and are not selected from the recent WF windows.
    {"name": "SOL_slope_le_neg008", "scope": "SOL", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.008}]},
    {"name": "ETH_slope_le_neg008", "scope": "ETH", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.008}]},
    {"name": "BTC_slope_le_neg005", "scope": "BTC", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.005}]},
    {"name": "SOL_slope_le_neg008_shock_ge1", "scope": "SOL", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.008}, {"feature": "signal_shock", "operator": "ge", "threshold": 1.0}]},
    {"name": "ETH_slope_le_neg008_shock_ge1", "scope": "ETH", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.008}, {"feature": "signal_shock", "operator": "ge", "threshold": 1.0}]},
    {"name": "SOL_slope_le_neg005_flow_le0", "scope": "SOL", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.005}, {"feature": "signal_flow", "operator": "le", "threshold": 0.0}]},
    {"name": "ETH_slope_le_neg005_flow_le0", "scope": "ETH", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.005}, {"feature": "signal_flow", "operator": "le", "threshold": 0.0}]},
    {"name": "SOL_slope_le_neg005_oi6_le0", "scope": "SOL", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.005}, {"feature": "signal_oi6", "operator": "le", "threshold": 0.0}]},
    {"name": "ETH_slope_le_neg005_oi6_le0", "scope": "ETH", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.005}, {"feature": "signal_oi6", "operator": "le", "threshold": 0.0}]},
    {"name": "ALL_slope_le_neg008", "scope": "ALL", "mode": "and", "conditions": [{"feature": "signal_slope", "operator": "le", "threshold": -0.008}]},
]


def _run_policy(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], extensions: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    return _multiscope_rows(base, alternatives, contexts, extensions), _multiscope_rows(stress_base, stress_alt, contexts, extensions)


def run(*, composition_path: Path = COMPOSITION_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    composition = json.loads(composition_path.read_text(encoding="utf-8"))
    selected = composition["results"][0]
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    for gate in selected.get("entry_gates", []):
        _apply(base_masks, arrays, gate)
    results: list[dict[str, Any]] = []
    for filt in FILTERS:
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        if filt["conditions"]:
            _apply(masks, arrays, filt)
        rows, stress_rows = _run_policy(frames, masks, selected.get("extensions", {}))
        rows.sort(key=lambda row: str(row["signal_time"]))
        stress_rows.sort(key=lambda row: str(row["signal_time"]))
        end = max(pd.Timestamp(row["signal_time"]) for row in rows)
        recent = _period_local(rows, end, 120)
        hold = _period_local(rows, end, 219)
        results.append({"filter": filt, "full": _summary(rows), "recent_120d": _summary(recent), "holdout_219d": _summary(hold), "stress": _summary(stress_rows), "recent_wf": {"window_nets": _window_nets(recent), "result": _walk_forward(recent, windows=6)}})
    results.sort(key=lambda item: (float(item["recent_120d"]["net_return_bps"]), float(item["full"]["net_return_bps"])), reverse=True)
    report = {"schema_version": "long_50k_recent_regime_filter_probe_v1", "report": "LONG_50K_RECENT_REGIME_FILTER_PROBE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "composition_report": str(composition_path.relative_to(ROOT)).replace("\\", "/"), "composition_report_hash": composition.get("report_hash"), "source_report_hash": source.get("report_hash")}, "contract": {"base_policy": "top gate/extension composition", "filters": "predeclared signal-time exclusions", "selection": "display only; no lockbox-based promotion"}, "results": results, "interpretation": "A recent WF improvement is useful only if full/holdout/stress and loss/winner tradeoffs remain acceptable. This probe does not create a strategy candidate or shadow bundle."}
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition", default=str(COMPOSITION_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(composition_path=Path(args.composition), save_path=Path(args.save))
    for item in report["results"]:
        print(item["filter"]["name"], "full", round(item["full"]["net_return_bps"], 1), "recent", round(item["recent_120d"]["net_return_bps"], 1), "hold", round(item["holdout_219d"]["net_return_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1), "wf", item["recent_wf"]["result"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
