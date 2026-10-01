# -*- coding: utf-8 -*-
"""Research-only sensitivity probe for the causal 50k LONG policy.

The guarded continuation policy has one shifted-timing control that beats its
canonical signal stream for SOL.  This probe does not promote that control to
an executable strategy; it replays small, predeclared signal-index shifts to
measure whether the apparent timing edge survives chronological splits.  A
shifted stream is therefore labelled a sensitivity result and still requires
an independently specified signal mechanism before use.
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
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_guarded_candidate_validation import BTC_EXTENSION, ETH_EXTENSION, SOL_EXTENSION  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import DEV_ENTRY_GATE, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402
from analysis.strategy_factory.research_experiment import _monte_carlo, _walk_forward  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_shifted_signal_probe_730d_20260829.json"
EXTENSIONS = {"SOL": SOL_EXTENSION, "ETH": ETH_EXTENSION, "BTC": BTC_EXTENSION}


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _shift_mask(mask: np.ndarray, shift: int) -> np.ndarray:
    """Move a boolean signal mask without wrapping across the data boundary."""

    result = np.zeros(len(mask), dtype=bool)
    indices = np.flatnonzero(mask) + int(shift)
    indices = indices[(indices >= 0) & (indices < len(mask))]
    result[indices] = True
    return result


def _window_nets(rows: list[dict[str, Any]], windows: int = 6) -> list[float]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    return [float(_summary(list(chunk))["net_return_bps"]) for chunk in np.array_split(np.asarray(ordered, dtype=object), int(windows)) if len(chunk)]


def _replay_policy(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    return _multiscope_rows(base, alternatives, contexts, EXTENSIONS), _multiscope_rows(stress_base, stress_alt, contexts, EXTENSIONS)


def _result(name: str, rows: list[dict[str, Any]], stress: list[dict[str, Any]], end: pd.Timestamp) -> dict[str, Any]:
    recent = _period(rows, end, 120)
    holdout = _period(rows, end, 219)
    return {
        "name": name,
        "full": _summary(rows),
        "recent_120d": _summary(recent),
        "holdout_219d": _summary(holdout),
        "stress": _summary(stress),
        "recent_wf": {"window_nets": _window_nets(recent), "result": _walk_forward(recent, windows=6)},
        "recent_mc": _monte_carlo(recent, runs=1000, seed=20260829),
    }


def run(*, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    arrays = {}
    from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays

    arrays = _arrays(frames)
    for symbol in SYMBOLS:
        _apply(base_masks, arrays, DEV_ENTRY_GATE)

    # One symbol at a time plus the only observed cross-symbol combination are
    # intentionally predeclared.  This is not an optimizer over arbitrary
    # shifts.
    configs: list[dict[str, int]] = [{"BTC": 0, "ETH": 0, "SOL": 0}]
    for symbol in SYMBOLS:
        for shift in (-2, -1, 1, 2):
            configs.append({"BTC": 0, "ETH": 0, "SOL": 0, symbol: shift})
    configs.append({"BTC": 0, "ETH": -1, "SOL": -1})
    configs.append({"BTC": -1, "ETH": 0, "SOL": -1})

    results: list[dict[str, Any]] = []
    for config in configs:
        masks = {symbol: _shift_mask(base_masks[symbol], config[symbol]) for symbol in SYMBOLS}
        rows, stress = _replay_policy(frames, masks)
        end = max(pd.Timestamp(row["signal_time"]) for row in rows)
        item = _result(";".join(f"{symbol}{config[symbol]:+d}" for symbol in SYMBOLS), rows, stress, end)
        item["shifts"] = config
        results.append(item)

    results.sort(key=lambda item: float(item["full"]["net_return_bps"]), reverse=True)
    report = {
        "schema_version": "long_50k_shifted_signal_probe_v1",
        "report": "LONG_50K_SHIFTED_SIGNAL_PROBE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "guarded_policy": "analysis/reports/long_50k_guarded_candidate_validation_730d_20260829.json", "source_report_hash": source.get("report_hash")},
        "contract": {"canonical_signal_shift": 0, "entry_latency_bars": 4, "base_horizon_bars": HORIZON_BARS, "selection": "predeclared shifts only; sensitivity, not executable mechanism"},
        "results": results,
        "interpretation": "A shifted stream beating canonical is evidence about timing sensitivity only. It is not a strategy candidate until the signal can be generated from information available at that earlier closed candle and passes full controls.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "results": report["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(save_path=Path(args.save))
    for item in report["results"]:
        print(item["name"], "full", round(item["full"]["net_return_bps"], 1), "recent", round(item["recent_120d"]["net_return_bps"], 1), "hold", round(item["holdout_219d"]["net_return_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1), "wf", item["recent_wf"]["result"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
