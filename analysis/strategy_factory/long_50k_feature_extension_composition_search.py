# -*- coding: utf-8 -*-
"""Compose corrected causal bar-48 continuation features across symbols.

The feature probe discovered these thresholds from the first 60% of canonical
events.  This module only combines that fixed, train-observed shortlist across
SOL/ETH/BTC and reports chronological tune/lockbox and stress results.  It is
research-only and never creates a strategy candidate or runtime artifact.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_continuation_grid import _delta_stats, _period, _split_bounds  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import (  # noqa: E402
    BTC_SHOCK_EXTENSION,
    DEV_ENTRY_GATE,
    SOL_EXTENSION,
    _arrays,
    _multiscope_rows,
)
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_feature_extension_composition_search_730d_20260829.json"


def _rule(name: str, symbol: str, feature: str, operator: str, threshold: float, horizon: int) -> tuple[str, dict[str, Any]]:
    return name, {
        "scope": symbol,
        "name": name,
        "horizon": int(horizon),
        "conditions": [{"scope": symbol, "feature": feature, "operator": operator, "threshold": float(threshold)}],
    }


SOL_RULES = [
    _rule("sol_none", "SOL", "close_ret_bps", "ge", 1.0e99, HORIZON_BARS),
    ("sol_oi_shock_h96", SOL_EXTENSION),
    _rule("sol_close_le_67_h60", "SOL", "close_ret_bps", "le", 67.544, 60),
    _rule("sol_close_le_neg62_h60", "SOL", "close_ret_bps", "le", -62.40, 60),
    _rule("sol_slope_le_neg001_h60", "SOL", "slope", "le", -0.01, 60),
]
ETH_RULES = [
    _rule("eth_none", "ETH", "close_ret_bps", "ge", 1.0e99, HORIZON_BARS),
    _rule("eth_close_le_neg14_h60", "ETH", "close_ret_bps", "le", -14.646, 60),
    _rule("eth_close_le_neg140_h72", "ETH", "close_ret_bps", "le", -140.432, 72),
    _rule("eth_mae_le_neg339_h72", "ETH", "mae_bps", "le", -339.717, 72),
    # Deep adverse excursion alone is too permissive: some ETH trades were
    # still falling at the checkpoint.  These paired rules require a causal
    # recovery/flow sign at bar 48 before allowing the longer hold.
    ("eth_mae_neg339_recovery_ge_neg200_h72", {"scope": "ETH", "name": "eth_mae_neg339_recovery_ge_neg200_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "close_ret_bps", "operator": "ge", "threshold": -200.0}]}),
    ("eth_mae_neg339_recovery_ge_neg100_h72", {"scope": "ETH", "name": "eth_mae_neg339_recovery_ge_neg100_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "close_ret_bps", "operator": "ge", "threshold": -100.0}]}),
    ("eth_mae_neg339_recovery_ge_0_h72", {"scope": "ETH", "name": "eth_mae_neg339_recovery_ge_0_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "close_ret_bps", "operator": "ge", "threshold": 0.0}]}),
    ("eth_mae_neg339_flow_ge_0_h72", {"scope": "ETH", "name": "eth_mae_neg339_flow_ge_0_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "flow", "operator": "ge", "threshold": 0.0}]}),
    ("eth_mae_neg339_slope_ge_0_h72", {"scope": "ETH", "name": "eth_mae_neg339_slope_ge_0_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "slope", "operator": "ge", "threshold": 0.0}]}),
    ("eth_mae_neg339_high_recent_h72", {"scope": "ETH", "name": "eth_mae_neg339_high_recent_h72", "horizon": 72, "conditions": [{"scope": "ETH", "feature": "mae_bps", "operator": "le", "threshold": -339.717}, {"scope": "ETH", "feature": "bars_since_high", "operator": "le", "threshold": 12.0}]}),
]
BTC_RULES = [
    _rule("btc_none", "BTC", "slope", "ge", 1.0e99, HORIZON_BARS),
    ("btc_shock_h96", BTC_SHOCK_EXTENSION),
    _rule("btc_slope_le_zero_h60", "BTC", "slope", "le", 0.0, 60),
    _rule("btc_slope_le_neg001_h60", "BTC", "slope", "le", -0.01, 60),
]


def _prepare(frames: dict[str, pd.DataFrame], masks: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[tuple[str, int, int], dict[str, Any]], dict[tuple[str, int], dict[str, float | None]], list[dict[str, Any]], dict[tuple[str, int, int], dict[str, Any]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    return base, alternatives, contexts, stress_base, stress_alt


def _run_prepared(base: list[dict[str, Any]], alternatives: dict[tuple[str, int, int], dict[str, Any]], contexts: dict[tuple[str, int], dict[str, float | None]], stress_base: list[dict[str, Any]], stress_alt: dict[tuple[str, int, int], dict[str, Any]], extensions: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = _multiscope_rows(base, alternatives, contexts, extensions)
    stress_rows = _multiscope_rows(stress_base, stress_alt, contexts, extensions)
    return base, rows, stress_rows


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original, _, _, _, _ = _prepare(frames, base_masks)
    bounds = _split_bounds(original)
    policies: list[dict[str, Any]] = []
    for entry_name, entry_gate in (("baseline", None), ("dev_oi_location", DEV_ENTRY_GATE)):
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        if entry_gate is not None:
            from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply
            _apply(masks, arrays, entry_gate)
        prepared = _prepare(frames, masks)
        for (sol_name, sol), (eth_name, eth), (btc_name, btc) in itertools.product(SOL_RULES, ETH_RULES, BTC_RULES):
            extensions: dict[str, dict[str, Any]] = {}
            if sol_name != "sol_none":
                extensions["SOL"] = sol
            if eth_name != "eth_none":
                extensions["ETH"] = eth
            if btc_name != "btc_none":
                extensions["BTC"] = btc
            gated_base, rows, stress_rows = _run_prepared(*prepared, extensions)
            policies.append({
                "entry_policy": entry_name,
                "entry_gate": entry_gate,
                "extension_name": "+".join((sol_name, eth_name, btc_name)),
                "extensions": extensions,
                "full": _summary(rows),
                "recent_120d": _summary(_period(rows, max(pd.Timestamp(r["signal_time"]) for r in original), 120)),
                "holdout_219d": _summary(_period(rows, max(pd.Timestamp(r["signal_time"]) for r in original), 219)),
                "stress": _summary(stress_rows),
                "splits": _delta_stats(rows, original, bounds),
                "gated_base_count": len(gated_base),
            })
    policies.sort(key=lambda item: (float(item["splits"]["lockbox"]["delta_net_bps"]), float(item["splits"]["tune"]["delta_net_bps"])), reverse=True)
    output = {
        "schema_version": "long_50k_feature_extension_composition_search_v1",
        "report": "LONG_50K_FEATURE_EXTENSION_COMPOSITION_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "feature_probe": "analysis/reports/long_50k_continuation_feature_probe_730d_20260829.json", "source_report_hash": source.get("report_hash")},
        "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "extension_checkpoint": "bar48 close", "selection": "fixed thresholds from first 60% feature probe; ranked only for display"},
        "baseline": _summary(original),
        "grid_count": len(policies),
        "results": policies,
        "interpretation": "Corrected path-feature composition screen. Lockbox and stress are evidence, not promotion; controls and independent engine parity remain required.",
    }
    output["report_hash"] = canonical_hash({"source": output["source"], "contract": output["contract"], "baseline": output["baseline"], "results": output["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    report = run()
    for item in report["results"][:30]:
        print(item["entry_policy"], item["extension_name"], "full", round(item["full"]["net_return_bps"], 1), "train", round(item["splits"]["train"]["delta_net_bps"], 1), "tune", round(item["splits"]["tune"]["delta_net_bps"], 1), "lock", round(item["splits"]["lockbox"]["delta_net_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1))
    print(f"Saved: {SAVE_DEFAULT}")


if __name__ == "__main__":
    main()
