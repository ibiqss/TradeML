# -*- coding: utf-8 -*-
"""Random-control-first screen for LONG context sizing hypotheses.

The 69k core, signals and exits are immutable.  This is a diagnostic search
for a context label whose weighted return beats a same-count, within-symbol
random assignment.  It is not a promotion or shadow generator.
"""

from __future__ import annotations

import argparse
import itertools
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
from analysis.strategy_factory.alpha_features import build_cross_asset_frames  # noqa: E402
from analysis.strategy_factory.long_50k_broad_context_sizing_screen import (  # noqa: E402
    COMBO_DEFAULT,
    COMPOSITES,
    EXTENSION_MIX,
    FEATURES,
    OVERLAY,
    SYMBOLS,
    _build_events,
    _cell_support,
    _event_features,
    _fit_bounds,
    _key,
    _ts,
    _weighted_rows,
    _weighted_summary,
    _windows,
    apply_window,
)

SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_context_random_screen_730d_20260830.json"
# Escalation is an explicit LONG economic sensitivity audit.  The base 1.50
# and 1.75 runs are retained for continuity; 2.00–3.00 are only tested after
# development-only random screening and remain research-only.
WEIGHTS = (1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00)
SEED = 20260830


def _composite_support(rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, float | None]], bounds: dict[str, dict[str, np.ndarray]], definition: dict[str, Any]) -> dict[tuple[str, int], bool]:
    maps = [
        _cell_support(rows, features, bounds, left, right, left_bucket, right_bucket)
        for left, left_bucket, right, right_bucket in definition["conditions"]
    ]
    keys = {_key(row) for row in rows}
    if definition.get("mode") == "all":
        return {key: all(mapping.get(key, False) for mapping in maps) for key in keys}
    return {key: any(mapping.get(key, False) for mapping in maps) for key in keys}


def _hyper_random_p90(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float) -> dict[str, Any]:
    """Analytic same-count random-label p90, then small MC for the shortlisted rows."""
    total = float(sum(float(row.get("net_return_bps", 0.0)) for row in rows))
    real = total
    mean = total
    variance = 0.0
    per_symbol: dict[str, Any] = {}
    for symbol in SYMBOLS:
        values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows if str(row["symbol"]) == symbol], dtype=float)
        labels = np.asarray([bool(support.get(_key(row), False)) for row in rows if str(row["symbol"]) == symbol], dtype=bool)
        n = len(values)
        m = int(labels.sum())
        if n == 0 or m == 0 or m == n or weight == 1.0:
            symbol_mean = float(values.sum())
            symbol_var = 0.0
        else:
            symbol_mean = float(values.sum() + (weight - 1.0) * (m / n) * values.sum())
            centered = values - float(values.mean())
            selected_variance = (m * (n - m) / (n * (n - 1))) * float(np.sum(centered * centered))
            symbol_var = float((weight - 1.0) ** 2 * selected_variance)
        mean += symbol_mean - float(values.sum())
        variance += symbol_var
        per_symbol[symbol] = {"events": n, "supported": m, "random_mean_uplift_bps": symbol_mean - float(values.sum()), "random_std_uplift_bps": math.sqrt(symbol_var)}
    real = float(total + (weight - 1.0) * sum(float(row.get("net_return_bps", 0.0)) for row in rows if support.get(_key(row), False)))
    std = math.sqrt(max(0.0, variance))
    p90 = float(mean + 1.2815515655446004 * std)
    return {"real_net_bps": real, "random_mean_bps": float(mean), "random_std_bps": float(std), "random_p90_bps": p90, "real_excess_over_random_p90_bps": float(real - p90), "status": "PASS" if real > p90 else "FAIL", "per_symbol": per_symbol}


def _short_mc(rows: list[dict[str, Any]], support: dict[tuple[str, int], bool], weight: float, runs: int = 200) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + int(weight * 100))
    real = _hyper_random_p90(rows, support, weight)
    samples: list[float] = []
    for _ in range(runs):
        total = 0.0
        for symbol in SYMBOLS:
            group = [row for row in rows if str(row["symbol"]) == symbol]
            labels = np.asarray([bool(support.get(_key(row), False)) for row in group], dtype=bool)
            shuffled = rng.permutation(labels) if len(labels) else labels
            total += float(sum(float(row.get("net_return_bps", 0.0)) * (weight if bool(flag) else 1.0) for row, flag in zip(group, shuffled)))
        samples.append(total)
    p90 = float(np.quantile(samples, 0.90))
    return {"runs": runs, "random_p90_bps_mc": p90, "real_excess_over_random_p90_bps_mc": float(real["real_net_bps"] - p90), "status": "PASS" if real["real_net_bps"] > p90 else "FAIL"}


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, _ = _build_events(combo_path, EXTENSION_MIX)
    rows, _ = apply_window(raw_base, OVERLAY)
    rows.sort(key=lambda row: _ts(row["signal_time"]))
    frames = build_cross_asset_frames(SYMBOLS, timeframe="1h", data_dir="data/historical", micro_dir="data/microstructure", futures_dir="data/futures_context")
    features = _event_features(rows, frames)
    bounds = _fit_bounds(rows, features)
    baseline = _weighted_summary(_weighted_rows(rows, {_key(row): False for row in rows}, 1.0))
    baseline_windows = _windows([{**row, "context_weight": 1.0, "context_supported": False} for row in rows], rows)
    tune_start = sorted(_ts(row["signal_time"]) for row in rows)[max(1, int(len(rows) * 0.60))]
    lock_start = sorted(_ts(row["signal_time"]) for row in rows)[max(2, int(len(rows) * 0.80))]
    development_rows = [row for row in rows if _ts(row["signal_time"]) < lock_start]
    candidates: list[dict[str, Any]] = []
    names = list(FEATURES)
    definitions: list[tuple[str, dict[str, Any] | None, dict[str, Any]]] = []
    for left, right in itertools.combinations(names, 2):
        if FEATURES[left][1] == FEATURES[right][1]:
            continue
        for left_bucket in (1, 2, 3):
            for right_bucket in (1, 2, 3):
                definitions.append((f"{left}_q{left_bucket}_{right}_q{right_bucket}", None, {"left": left, "right": right, "left_bucket": left_bucket, "right_bucket": right_bucket}))
    for definition in COMPOSITES:
        definitions.append((definition["name"], definition, {"type": "composite", **definition}))
    for name, definition, condition in definitions:
        if definition is None:
            support = _cell_support(rows, features, bounds, condition["left"], condition["right"], condition["left_bucket"], condition["right_bucket"])
        else:
            support = _composite_support(rows, features, bounds, definition)
        train_supported = sum(bool(value) and _ts(row["signal_time"]) < tune_start for row, value in ((row, support.get(_key(row), False)) for row in rows))
        if train_supported < 12:
            continue
        for weight in WEIGHTS:
            weighted = _weighted_rows(rows, support, weight)
            windows = _windows(weighted, rows)
            random = _hyper_random_p90(rows, support, weight)
            development_random = _hyper_random_p90(development_rows, support, weight)
            candidates.append({
                "name": f"{name}_w{str(weight).replace('.', 'p')}",
                "condition": condition,
                "side": "LONG",
                "support_weight": float(weight),
                "train_support": int(train_supported),
                "supported_full": int(sum(bool(value) for value in support.values())),
                "summary": windows,
                "development_delta_bps": float(windows["train"]["net_return_bps"] + windows["tune"]["net_return_bps"] - baseline_windows["train"]["net_return_bps"] - baseline_windows["tune"]["net_return_bps"]),
                "lockbox_delta_bps": float(windows["lockbox"]["net_return_bps"] - baseline_windows["lockbox"]["net_return_bps"]),
                "recent_delta_bps": float(windows["recent_120d"]["net_return_bps"] - baseline_windows["recent_120d"]["net_return_bps"]),
                "random_control_analytic": random,
                "development_random_control": development_random,
            })
    # Candidate selection is development-only.  Full-sample random controls
    # remain diagnostic and are never used to choose a condition.
    candidates.sort(key=lambda row: (row["development_random_control"]["status"] == "PASS", row["development_delta_bps"], row["lockbox_delta_bps"]), reverse=True)
    shortlist = [row for row in candidates if row["development_random_control"]["status"] == "PASS"][:25]
    support_lookup: dict[str, dict[tuple[str, int], bool]] = {}
    for row in shortlist:
        condition = row["condition"]
        if condition.get("type") == "composite":
            support_lookup[row["name"]] = _composite_support(rows, features, bounds, condition)
        else:
            support_lookup[row["name"]] = _cell_support(rows, features, bounds, condition["left"], condition["right"], condition["left_bucket"], condition["right_bucket"])
        row["random_control_mc"] = _short_mc(rows, support_lookup[row["name"]], row["support_weight"])
    report = {
        "schema_version": "long_50k_context_random_screen_v1",
        "report": "LONG_50K_CONTEXT_RANDOM_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "reference_core": {"summary": baseline, "trade_count": len(rows)},
        "search": {"candidate_count": len(candidates), "weights": list(WEIGHTS), "random_control": "same-count within-symbol finite-population p90 with MC verification for shortlist", "selection_split": "train+tune only; lockbox unseen", "lockbox_used_for_selection": False},
        "top_development_random_pass": shortlist,
        "top_random_pass": shortlist,
        "top_development": sorted(candidates, key=lambda row: (row["development_delta_bps"], row["lockbox_delta_bps"]), reverse=True)[:50],
        "decision": {"status": "RESEARCH_MORE", "core_69k_untouched": True, "only_long": True, "no_candidate_or_live_write": True, "target_bps": 100000.0},
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    print("LONG context random screen", "candidates", report["search"]["candidate_count"], "random_pass", len(report["top_random_pass"]))
    for row in report["top_random_pass"][:15]:
        s = row["summary"]
        print(row["name"], "full", round(s["full"]["net_return_bps"], 2), "dev", round(row["development_delta_bps"], 2), "lock", round(row["lockbox_delta_bps"], 2), "dev_random_excess", round(row["development_random_control"]["real_excess_over_random_p90_bps"], 2), "full_random_excess", round(row["random_control_analytic"]["real_excess_over_random_p90_bps"], 2), "mc", row["random_control_mc"]["status"])
    print(f"Saved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
