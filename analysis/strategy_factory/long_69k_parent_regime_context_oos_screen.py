"""Exploratory, train-only context gates for the frozen LONG parent.

Thresholds are learned from the first chronological 60% of parent setup
signals and then applied unchanged to later periods.  This report is a screen,
not a candidate generator; no rule is promoted automatically.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_probe import _policy  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import WindowSpec, apply_window  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _summary  # noqa: E402

SAVE = ROOT / "analysis/reports/long_69k_parent_regime_context_oos_screen_20260831.json"
MIX = "SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"
WINDOW = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
FEATURES = ("return24", "peer_basket_return_24")

def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    s = _summary(rows)
    # ``long_50k_trade_autopsy._summary`` exposes the canonical keys
    # ``trade_count`` and ``net_return_bps``.  Reading the legacy aliases
    # silently turned every otherwise valid regime net into zero while PF
    # remained non-zero, making the report internally inconsistent.
    return {
        "trade_count": int(s.get("trade_count", len(rows))),
        "net_return_bps": float(s.get("net_return_bps", 0.0) or 0.0),
        "profit_factor": s.get("profit_factor"),
        "positive_trades": int(s.get("positive_trades", sum(float(r.get("net_return_bps", 0.0)) > 0 for r in rows))),
    }

def build() -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], list[dict[str, Any]]]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8")); combo = json.loads(COMBO_DEFAULT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    masks = _choice_masks(frames, source); arrays = _arrays(frames)
    for gate in combo["results"][0].get("gates", []): _apply(masks, arrays, gate)
    rows, _ = _policy(frames, masks, _extension_mix(MIX)); return frames, masks, sorted(rows, key=lambda r: str(r["signal_time"]))

def run() -> dict[str, Any]:
    frames, masks, baseline_raw = build()
    base, _ = apply_window(baseline_raw, WINDOW)
    ordered = sorted(baseline_raw, key=lambda r: str(r["signal_time"]))
    cut = int(len(ordered) * 0.60); train = ordered[:cut]
    result_rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        symbol_train = [r for r in train if str(r["symbol"]) == symbol]
        for feature in FEATURES:
            values = []
            for row in symbol_train:
                point = frames[symbol].iloc[int(row["signal_index"])]
                value = point.get(feature)
                if pd.notna(value): values.append(float(value))
            if len(values) < 8: continue
            for direction in ("high", "low"):
                for quantile in (0.70,):
                    threshold = float(np.quantile(values, quantile if direction == "high" else 1.0 - quantile))
                    candidate_masks = {s: masks[s].copy() for s in SYMBOLS}
                    allowed = np.zeros(len(candidate_masks[symbol]), dtype=bool)
                    for index in np.flatnonzero(candidate_masks[symbol]):
                        value = frames[symbol].iloc[int(index)].get(feature)
                        if pd.notna(value): allowed[int(index)] = float(value) >= threshold if direction == "high" else float(value) <= threshold
                    candidate_masks[symbol] &= allowed
                    raw, _ = _policy(frames, candidate_masks, _extension_mix(MIX)); accepted, _ = apply_window(raw, WINDOW)
                    parts = {name: stats(part) for name, part in (("full", accepted), ("train", [r for r in accepted if pd.Timestamp(r["signal_time"]) <= pd.Timestamp(train[-1]["signal_time"])]), ("lockbox", [r for r in accepted if pd.Timestamp(r["signal_time"]) > pd.Timestamp(train[-1]["signal_time"])]))}
                    result_rows.append({"symbol": symbol, "feature": feature, "direction": direction, "train_quantile": quantile, "threshold": threshold, "metrics": parts, "delta_full_bps": parts["full"]["net_return_bps"] - stats(base)["net_return_bps"]})
    result_rows.sort(key=lambda x: float(x["metrics"]["lockbox"]["net_return_bps"]), reverse=True)
    output = {"schema_version": "long_69k_parent_regime_context_oos_screen_v1", "report": "LONG_69K_PARENT_REGIME_CONTEXT_OOS_SCREEN", "research_only": True, "strategy_candidate_generation": False, "shadow_bundle_generation": False, "extension_mix": MIX, "baseline": stats(base), "train_fraction": 0.60, "results": result_rows, "interpretation": "Rows are exploratory train-calibrated screens. No rule is accepted without independent chronological validation and the full integrated contract."}
    output["report_hash"] = canonical_hash(output); return output

if __name__ == "__main__":
    output = run(); SAVE.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": output["baseline"], "top_lockbox": output["results"][:5], "report": str(SAVE)}, ensure_ascii=False))
