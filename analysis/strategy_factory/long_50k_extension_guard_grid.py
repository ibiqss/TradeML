# -*- coding: utf-8 -*-
"""Bounded recovery-guard grid for 50k LONG horizon extensions.

Every rule below is evaluated at the closed bar-48 checkpoint.  The grid is
kept deliberately small and interpretable: the original OI/shock extension
is compared with recovery, flow, slope and path-quality guards.  This is a
research artifact only; it never creates a candidate or runtime state.
"""

from __future__ import annotations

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
from analysis.strategy_factory.long_50k_continuation_grid import _delta_stats, _period, _split_bounds  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import (  # noqa: E402
    BTC_SHOCK_EXTENSION,
    DEV_ENTRY_GATE,
    SOL_EXTENSION,
    _arrays,
    _multiscope_rows,
)
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_extension_guard_grid_730d_20260829.json"


def _guard(name: str, base: dict[str, Any], extra: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    value = json.loads(json.dumps(base))
    value["name"] = name
    value["conditions"] = list(value.get("conditions", [])) + extra
    return name, value


def _cond(feature: str, operator: str, threshold: float, scope: str) -> dict[str, Any]:
    return {"scope": scope, "feature": feature, "operator": operator, "threshold": float(threshold)}


def _sol_rules() -> list[tuple[str, dict[str, Any] | None]]:
    return [
        ("none", None),
        ("oi_shock_h96", SOL_EXTENSION),
        _guard("oi_shock_close_ge_neg100_h96", SOL_EXTENSION, [_cond("close_ret_bps", "ge", -100.0, "SOL")]),
        _guard("oi_shock_close_ge_0_h96", SOL_EXTENSION, [_cond("close_ret_bps", "ge", 0.0, "SOL")]),
        _guard("oi_shock_flow_ge_0_h96", SOL_EXTENSION, [_cond("flow", "ge", 0.0, "SOL")]),
        _guard("oi_shock_slope_ge_neg005_h96", SOL_EXTENSION, [_cond("slope", "ge", -0.005, "SOL")]),
        _guard("oi_shock_mae_ge_neg300_h96", SOL_EXTENSION, [_cond("mae_bps", "ge", -300.0, "SOL")]),
        _guard("oi_shock_high_recent_h96", SOL_EXTENSION, [_cond("bars_since_high", "le", 12.0, "SOL")]),
        _guard("oi_shock_h72", SOL_EXTENSION, [],),
    ]


def _btc_rules() -> list[tuple[str, dict[str, Any] | None]]:
    return [
        ("none", None),
        ("shock_h96", BTC_SHOCK_EXTENSION),
        _guard("shock_close_ge_neg100_h96", BTC_SHOCK_EXTENSION, [_cond("close_ret_bps", "ge", -100.0, "BTC")]),
        _guard("shock_close_ge_0_h96", BTC_SHOCK_EXTENSION, [_cond("close_ret_bps", "ge", 0.0, "BTC")]),
        _guard("shock_flow_ge_0_h96", BTC_SHOCK_EXTENSION, [_cond("flow", "ge", 0.0, "BTC")]),
        _guard("shock_slope_ge_neg005_h96", BTC_SHOCK_EXTENSION, [_cond("slope", "ge", -0.005, "BTC")]),
        _guard("shock_mae_ge_neg300_h96", BTC_SHOCK_EXTENSION, [_cond("mae_bps", "ge", -300.0, "BTC")]),
        _guard("shock_high_recent_h96", BTC_SHOCK_EXTENSION, [_cond("bars_since_high", "le", 12.0, "BTC")]),
    ]


def _eth_rules() -> list[tuple[str, dict[str, Any] | None]]:
    return [
        ("none", None),
        ("mae_neg339_flow_ge_0_h72", {"scope": "ETH", "name": "eth_mae_neg339_flow_ge_0_h72", "horizon": 72, "conditions": [_cond("mae_bps", "le", -339.717, "ETH"), _cond("flow", "ge", 0.0, "ETH")]}),
        ("mae_neg339_recovery_ge_neg100_h72", {"scope": "ETH", "name": "eth_mae_neg339_recovery_ge_neg100_h72", "horizon": 72, "conditions": [_cond("mae_bps", "le", -339.717, "ETH"), _cond("close_ret_bps", "ge", -100.0, "ETH")]}),
        ("close_neg14_h60", {"scope": "ETH", "name": "eth_close_neg14_h60", "horizon": 60, "conditions": [_cond("close_ret_bps", "le", -14.646, "ETH")]}),
    ]


def _prepare(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[tuple[str, int, int], dict[str, Any]], dict[tuple[str, int], dict[str, float | None]], list[dict[str, Any]], dict[tuple[str, int, int], dict[str, Any]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    return base, alternatives, contexts, stress_base, stress_alt


def _run_prepared(prepared: tuple[Any, ...], extensions: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    base, alternatives, contexts, stress_base, stress_alt = prepared
    return base, _multiscope_rows(base, alternatives, contexts, extensions), _multiscope_rows(stress_base, stress_alt, contexts, extensions)


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original, _, _, _, _ = _prepare(frames, base_masks)
    bounds = _split_bounds(original)
    results: list[dict[str, Any]] = []
    for entry_name, entry_gate in (("baseline", None), ("dev_oi_location", DEV_ENTRY_GATE)):
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        if entry_gate is not None:
            _apply(masks, arrays, entry_gate)
        prepared = _prepare(frames, masks)
        for (sol_name, sol), (eth_name, eth), (btc_name, btc) in itertools.product(_sol_rules(), _eth_rules(), _btc_rules()):
            extensions: dict[str, dict[str, Any]] = {}
            if sol is not None:
                # The h72 neighbour is a fixed comparison to the original
                # SOL rule, not a new threshold search.
                if sol_name == "oi_shock_h72":
                    sol = json.loads(json.dumps(sol))
                    sol["name"] = "sol_oi_shock_h72"
                    sol["horizon"] = 72
                extensions["SOL"] = sol
            if eth is not None:
                extensions["ETH"] = eth
            if btc is not None:
                extensions["BTC"] = btc
            gated_base, rows, stress_rows = _run_prepared(prepared, extensions)
            end = max(pd.Timestamp(r["signal_time"]) for r in original)
            results.append({
                "entry_policy": entry_name,
                "entry_gate": entry_gate,
                "extension_name": f"{sol_name}+{eth_name}+{btc_name}",
                "extensions": extensions,
                "full": _summary(rows),
                "recent_120d": _summary(_period(rows, end, 120)),
                "holdout_219d": _summary(_period(rows, end, 219)),
                "stress": _summary(stress_rows),
                "splits": _delta_stats(rows, original, bounds),
                "gated_base_count": len(gated_base),
            })
    # Lockbox-first is the honest discovery ranking; full net is retained for
    # the 60–70k target comparison but never used alone for promotion.
    results.sort(key=lambda item: (float(item["splits"]["lockbox"]["delta_net_bps"]), float(item["splits"]["tune"]["delta_net_bps"]), float(item["full"]["net_return_bps"])), reverse=True)
    output = {
        "schema_version": "long_50k_extension_guard_grid_v1",
        "report": "LONG_50K_EXTENSION_GUARD_GRID",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "corrected_feature_probe": "analysis/reports/long_50k_continuation_feature_probe_730d_20260829.json", "source_report_hash": source.get("report_hash")},
        "contract": {"signal_candle": "closed", "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "extension_checkpoint": "bar48 close", "selection": "fixed guards; ranked by untouched lockbox delta"},
        "baseline": _summary(original),
        "grid_count": len(results),
        "results": results,
        "interpretation": "Guarded continuation is exploratory. A high full-sample net is not sufficient; risk, stress, WF and independent parity remain required.",
    }
    output["report_hash"] = canonical_hash({"source": output["source"], "contract": output["contract"], "baseline": output["baseline"], "results": output["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    report = run()
    for item in report["results"][:40]:
        split = item["splits"]
        print(item["entry_policy"], item["extension_name"], "full", round(item["full"]["net_return_bps"], 1), "loss", round(item["full"]["loss_bps_abs"], 1), "tune", round(split["tune"]["delta_net_bps"], 1), "lock", round(split["lockbox"]["delta_net_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1))
    print(f"Saved: {SAVE_DEFAULT}")


if __name__ == "__main__":
    main()
