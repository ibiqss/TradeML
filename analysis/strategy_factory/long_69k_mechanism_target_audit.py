# -*- coding: utf-8 -*-
"""Create the authoritative LONG-only 69k -> 100k research audit.

This is a read-only report builder.  It intentionally does not create a
candidate, shadow bundle, live configuration, or order.  The frozen 69k LONG
core is kept as the reference and every alternative is labelled as either an
independent mechanism or a sizing/context overlay.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash


DEFAULT_OUTPUT = ROOT / "analysis/reports/long_69k_mechanism_target_audit_20260830.json"


def _load(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    keys = (
        "trade_count", "trades", "net_return_bps", "profit_factor", "pf",
        "max_drawdown_bps", "max_dd_bps", "positive_trades", "negative_trades",
    )
    return {key: value[key] for key in keys if key in value}


def _best_independent(path: str, *, ranked_key: str = "ranked") -> dict[str, Any]:
    report = _load(path)
    rows = [row for row in report.get(ranked_key, []) if row.get("side") == "LONG"]
    if not rows:
        return {"report": path, "side_scope": report.get("side_scope", "LONG_ONLY"), "status": "NO_LONG_ROWS"}
    row = max(rows, key=lambda item: float(item.get("full", {}).get("net_return_bps", float("-inf"))))
    return {
        "report": path,
        "side_scope": report.get("side_scope", "LONG_ONLY"),
        "candidate_family": row.get("family"),
        "params": row.get("params"),
        "horizon_bars": row.get("horizon_bars"),
        "signal_count": row.get("signal_count"),
        "full": _metric(row.get("full")),
        "train": _metric(row.get("train")),
        "holdout": _metric(row.get("holdout")),
        "status": "INDEPENDENT_MECHANISM_SCREEN_ONLY",
        "controls": "not accepted unless the report's full control matrix passes",
    }


def _best_broad(path: str) -> dict[str, Any]:
    report = _load(path)
    rows = [row for row in report.get("results", []) if row.get("spec", {}).get("side", "LONG") == "LONG"]
    row = max(rows, key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps", float("-inf"))))
    pooled = row.get("pooled", {})
    return {
        "report": path,
        "side_scope": report.get("side_scope", "LONG_ONLY"),
        "mechanism_family": row.get("mechanism_research", {}).get("family"),
        "full": _metric(pooled.get("full")),
        "recent_120d": _metric(pooled.get("recent_120d")),
        "holdout": _metric(pooled.get("holdout")),
        "stress": _metric(pooled.get("stress")),
        "hard_failures": row.get("hard_failures", []),
        "status": "RESEARCH_MORE",
    }


def build() -> dict[str, Any]:
    core_path = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"
    core = _load(core_path)
    context = _load("analysis/reports/long_50k_context_union_validation_730d_20260830.json")
    union = context["results"]["union"]
    weighted = union["weights"]["2.0"]
    per_symbol_pool = _load("analysis/reports/long_per_symbol_mechanism_pool_730d_20260830.json")
    per_symbol_grid = _load("analysis/reports/long_per_symbol_grid_validation_730d_20260830.json")
    horizon_path = ROOT / "analysis/reports/long_50k_horizon_profit_maximization_730d_20260829.json"
    horizon = _load(str(horizon_path.relative_to(ROOT)).replace("\\\\", "/")) if horizon_path.exists() else None
    horizon_fixed = (horizon or {}).get("fixed_horizon_results") or []
    horizon_top = max(
        horizon_fixed,
        key=lambda item: float((item.get("full") or {}).get("net_return_bps", float("-inf"))),
        default=None,
    )
    context_searches = {}
    for symbol in ("SOL", "ETH", "BTC"):
        path = ROOT / f"analysis/reports/pure_long_context_target_search_730d_20260830_{symbol}_long_only.json"
        if path.exists():
            loaded = _load(str(path.relative_to(ROOT)).replace("\\", "/"))
            context_searches[symbol] = {
                "report": str(path.relative_to(ROOT)).replace("\\", "/"),
                "side_scope": "LONG_ONLY",
                "summary": loaded.get("summary", {}).get(symbol),
                "best": loaded.get("symbols", [{}])[0].get("best"),
            }
    audit: dict[str, Any] = {
        "schema_version": "long_69k_mechanism_target_audit_v1",
        "report": "LONG_69K_TO_100K_MECHANISM_TARGET_AUDIT",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "target": {
            "frozen_core_net_bps": 69255.74988684748,
            "target_net_bps": 100000.0,
            "target_is_not_a_gate": True,
        },
        "frozen_core": {
            "report": core_path,
            "side": "LONG",
            "trade_count": core.get("overall", {}).get("trade_count"),
            "net_return_bps": core.get("overall", {}).get("net_return_bps"),
            "profit_factor": core.get("overall", {}).get("profit_factor"),
            "max_drawdown_bps": core.get("overall", {}).get("max_drawdown_bps"),
            "status": "FROZEN_REFERENCE_UNCHANGED",
        },
        "independent_long_mechanisms": {
            "1h": _best_independent("analysis/reports/independent_mechanism_screen_1h_730d_20260830_long_only.json"),
            "5m": _best_independent("analysis/reports/independent_5m_mechanism_screen_730d_20260830_long_only_v2.json"),
            "broad_temporal": _best_broad("analysis/reports/long_broad_temporal_search_730d_20260830_long_only_mc500.json"),
        },
        "context_overlay_reference": {
            "report": "analysis/reports/long_50k_context_union_validation_730d_20260830.json",
            "side_scope": "LONG_ONLY",
            "raw_supported": {
                "trade_count": union.get("support_full"),
                "net_return_bps": union.get("raw_supported_only", {}).get("net_return_bps"),
                "profit_factor": union.get("raw_supported_only", {}).get("profit_factor"),
                "max_drawdown_bps": union.get("raw_supported_only", {}).get("max_drawdown_bps"),
                "controls": union.get("controls"),
            },
            "weighted_2x": {
                "full": _metric(weighted.get("summary", {}).get("full")),
                "recent_120d": _metric(weighted.get("summary", {}).get("recent_120d")),
                "lockbox": _metric(weighted.get("summary", {}).get("lockbox")),
                "stress": _metric(weighted.get("stress")),
                "classification": "SIZING_CONTEXT_OVERLAY_NOT_INDEPENDENT_ALPHA",
            },
        },
        "per_symbol_long_pool": {
            "report": "analysis/reports/long_per_symbol_mechanism_pool_730d_20260830.json",
            "side_scope": "LONG_ONLY",
            "full": per_symbol_pool["pooled"]["full"],
            "stress": per_symbol_pool["pooled"]["stress"],
            "recent_180d": per_symbol_pool["pooled"]["windows"]["180"]["summary"],
            "holdout_120d": per_symbol_pool["pooled"]["windows"]["120"]["summary"],
            "classification": "FULL_SAMPLE_OVER_100K_BUT_HOLDOUT_FAILS",
        },
        "per_symbol_long_grid_validation": {
            "report": "analysis/reports/long_per_symbol_grid_validation_730d_20260830.json",
            "side_scope": per_symbol_grid.get("side_scope", "LONG_ONLY"),
            "selection": per_symbol_grid.get("scope", {}).get("selection"),
            "lockbox_is_untouched": per_symbol_grid.get("scope", {}).get("lockbox_is_untouched"),
            "full_sample_over_100k_count": per_symbol_grid.get("full_sample_over_100k_count", 0),
            "top": (per_symbol_grid.get("ranked_top20") or [None])[0],
            "decision": per_symbol_grid.get("decision"),
            "classification": "NO_ROBUST_100K_PER_SYMBOL_COMBINATION",
        },
        "context_long_mechanism_screens": {
            "side_scope": "LONG_ONLY",
            "symbols": context_searches,
            "classification": "CONTEXT_RESEARCH_ONLY_NO_PROMOTION",
        },
        "horizon_policy_screen": {
            "report": str(horizon_path.relative_to(ROOT)).replace("\\\\", "/"),
            "side_scope": "LONG_ONLY",
            "reference": _metric((horizon or {}).get("frozen_reference", {}).get("summary")),
            "canonical_current_guarded": _metric((horizon or {}).get("canonical_current_guarded", {}).get("summary")),
            "top_full_policy": (
                {
                    "name": horizon_top.get("policy", {}).get("name"),
                    "full": _metric(horizon_top.get("full")),
                    "stress": _metric(horizon_top.get("stress")),
                }
                if horizon_top else None
            ),
            "classification": "NO_RAW_OVER_70K_FROM_HORIZON_SCREEN",
        },
        "decision": {
            "status": "RESEARCH_MORE",
            "independent_mechanism_over_69k": False,
            "100k_standalone_target_met": False,
            "weighted_overlay_near_target": True,
            "per_symbol_full_sample_over_100k": True,
            "per_symbol_robust_target_met": False,
            "per_symbol_grid_robust_target_met": bool(per_symbol_grid.get("full_sample_over_100k_count", 0)) and bool((per_symbol_grid.get("decision") or {}).get("status") == "SHADOW_READY"),
            "horizon_raw_over_70k": False,
            "weighted_overlay_is_not_promotion": True,
            "next_scope": "LONG_ONLY_NEW_MECHANISM_RESEARCH",
            "short_research": "EXCLUDED",
        },
    }
    body = dict(audit)
    body["report_hash"] = None
    audit["report_hash"] = canonical_hash(body)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = build()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "side_scope": report["side_scope"],
        "core_net_bps": report["frozen_core"]["net_return_bps"],
        "target_net_bps": report["target"]["target_net_bps"],
        "independent_mechanism_over_69k": report["decision"]["independent_mechanism_over_69k"],
        "weighted_overlay_full_bps": report["context_overlay_reference"]["weighted_2x"]["full"].get("net_return_bps"),
        "status": report["decision"]["status"],
        "saved": str(output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
