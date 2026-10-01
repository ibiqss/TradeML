# -*- coding: utf-8 -*-
"""Probe causal bar-48 continuation features for the 50k LONG family.

This deliberately small screen focuses on the corrected path features that
were previously unavailable because ``bars_since_high`` was always zero.
Thresholds are quantiles of the first 60% of canonical events; outputs are
diagnostic and never promote a strategy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_50k_dynamic_horizon_search import _dynamic_rows, _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_continuation_feature_probe_730d_20260829.json"
FEATURES = ("bars_since_high", "mfe_bps", "mae_bps", "close_ret_bps", "new_high_count", "oi6", "shock", "slope")
HORIZONS = (60, 72, 96, 120, 144)
QUANTILES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def _split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    n = len(ordered)
    return {"train": ordered[: int(n * 0.60)], "tune": ordered[int(n * 0.60): int(n * 0.80)], "lockbox": ordered[int(n * 0.80):]}


def _delta(rows: list[dict[str, Any]], base: list[dict[str, Any]]) -> float:
    return float(_summary(rows)["net_return_bps"] - _summary(base)["net_return_bps"])


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    masks = _choice_masks(frames, source)
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    splits = _split(base)
    context_rows = [row for row in base if (str(row["symbol"]), int(row["signal_index"])) in contexts]
    train_contexts = [contexts[(str(row["symbol"]), int(row["signal_index"]))] for row in context_rows if row in splits["train"]]
    candidates: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        symbol_train = [row for row in splits["train"] if str(row["symbol"]) == symbol]
        symbol_contexts = [contexts[(symbol, int(row["signal_index"]))] for row in symbol_train]
        for feature in FEATURES:
            values = np.asarray([float(ctx[feature]) for ctx in symbol_contexts if ctx.get(feature) is not None and np.isfinite(float(ctx[feature]))], dtype=float)
            if len(values) < 12:
                continue
            for quantile in QUANTILES:
                threshold = float(np.quantile(values, quantile))
                for operator in ("ge", "le"):
                    condition = [{"scope": symbol, "feature": feature, "operator": operator, "threshold": threshold}]
                    for horizon in HORIZONS:
                        rows = _multiscope_rows(base, alternatives, contexts, {symbol: {"scope": symbol, "horizon": horizon, "conditions": condition}})
                        stress = _multiscope_rows(stress_base, stress_alt, contexts, {symbol: {"scope": symbol, "horizon": horizon, "conditions": condition}})
                        by_split = {name: _delta([r for r in rows if r in splits[name]], splits[name]) for name in splits}
                        candidates.append({"symbol": symbol, "feature": feature, "operator": operator, "threshold": threshold, "quantile": quantile, "horizon": horizon, "train_delta_bps": by_split["train"], "tune_delta_bps": by_split["tune"], "lockbox_delta_bps": by_split["lockbox"], "stress_delta_bps": _delta(stress, stress_base)})
    candidates.sort(key=lambda item: (item["lockbox_delta_bps"], item["tune_delta_bps"], item["train_delta_bps"]), reverse=True)
    output = {"schema_version": "long_50k_continuation_feature_probe_v1", "report": "LONG_50K_CONTINUATION_FEATURE_PROBE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "baseline": _summary(base), "split_counts": {name: len(value) for name, value in splits.items()}, "results": candidates}
    output["report_hash"] = __import__("analysis.pipeline_contracts", fromlist=["canonical_hash"]).canonical_hash(output)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    report = run()
    for item in report["results"][:40]:
        print(item["symbol"], item["feature"], item["operator"], round(item["threshold"], 3), "h", item["horizon"], "train", round(item["train_delta_bps"], 1), "tune", round(item["tune_delta_bps"], 1), "lock", round(item["lockbox_delta_bps"], 1), "stress", round(item["stress_delta_bps"], 1))
    print(f"Saved: {SAVE_DEFAULT}")


if __name__ == "__main__":
    main()
