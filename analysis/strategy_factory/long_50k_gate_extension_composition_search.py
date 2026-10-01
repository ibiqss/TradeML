# -*- coding: utf-8 -*-
"""Chronological composition search for the frozen 50k LONG family.

This is a research-only bridge between the development-only loss-gate search
and the causal continuation extension.  Gate candidates are read from a
70/30 development/lockbox report, while continuation is decided only at the
closed bar-48 checkpoint.  The script never writes strategy candidates,
shadow bundles, live configs, or runtime state.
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
from analysis.strategy_factory.long_50k_continuation_grid import (  # noqa: E402
    _delta_stats,
    _period,
    _split_bounds,
)
from analysis.strategy_factory.long_50k_dynamic_horizon_search import (  # noqa: E402
    _make_events,
    _stress_alternatives,
    _summary,
)
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import (  # noqa: E402
    BTC_SHOCK_EXTENSION,
    DEV_ENTRY_GATE,
    SOL_EXTENSION,
    _arrays,
    _multiscope_rows,
)
from analysis.strategy_factory.long_50k_trade_autopsy import (  # noqa: E402
    SOURCE_REPORT,
    _choice_masks,
    _load_frames,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS,
    SYMBOLS,
)


GATE_REPORT_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_lockbox_search_expanded_730d_20260829.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_gate_extension_composition_search_730d_20260829.json"


def _apply_gate_list(
    base_masks: dict[str, np.ndarray],
    arrays: dict[str, dict[str, np.ndarray]],
    gates: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
    for gate in gates:
        _apply(masks, arrays, gate)
    return masks


def _run_policy(
    frames: dict[str, pd.DataFrame],
    masks: dict[str, np.ndarray],
    extensions: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    base_rows, alternatives, contexts = _make_events(frames, masks)
    stress_alts = _stress_alternatives(frames, base_rows)
    stress_base = [
        stress_alts[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)]
        for row in base_rows
        if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alts
    ]
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    rows = _multiscope_rows(base_rows, alternatives, contexts, extensions)
    stress_rows = _multiscope_rows(stress_base, stress_alts, contexts, extensions)
    return base_rows, rows, stress_rows


def _result(
    rank: int,
    gate_entry: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
    original_rows: list[dict[str, Any]],
    bounds: dict[str, tuple[pd.Timestamp | None, pd.Timestamp | None]],
) -> dict[str, Any]:
    end = max(pd.Timestamp(row["signal_time"]) for row in original_rows)
    splits = _delta_stats(rows, original_rows, bounds)
    return {
        "rank": int(rank),
        "entry_gates": gate_entry,
        "full": _summary(rows),
        "recent_120d": _summary(_period(rows, end, 120)),
        "holdout_219d": _summary(_period(rows, end, 219)),
        "stress": _summary(stress_rows),
        "splits": splits,
        "recent_120d_window_nets": [
            float(_summary(chunk)["net_return_bps"])
            for chunk in np.array_split(
                np.asarray(sorted(rows, key=lambda row: str(row["signal_time"])), dtype=object), 6
            )
            if len(chunk)
        ],
    }


def run(
    *,
    gate_report_path: Path = GATE_REPORT_DEFAULT,
    save_path: Path = SAVE_DEFAULT,
    limit: int = 15,
) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    gate_report = json.loads(gate_report_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    base_masks = _choice_masks(frames, source)
    original_rows, _, _ = _make_events(frames, base_masks)
    bounds = _split_bounds(original_rows)

    # The explicit dev gate is always retained as a benchmark.  Additional
    # gates are admitted only when their untouched 30% lockbox improvement is
    # non-negative in the supplied development report.
    candidates: list[tuple[int, list[dict[str, Any]], float]] = [(0, [DEV_ENTRY_GATE], 0.0)]
    for item in gate_report.get("results", []):
        lock_delta = float(item.get("lockbox_delta_net_bps", 0.0))
        if lock_delta < 0:
            continue
        gates = item.get("gates") or []
        if gates:
            candidates.append((int(item.get("rank", 0)), list(gates), lock_delta))
    # Keep the shortlist deterministic and bounded; no lockbox ranking is
    # performed after continuation is applied.
    seen: set[str] = set()
    shortlisted: list[tuple[int, list[dict[str, Any]], float]] = []
    for rank, gates, lock_delta in sorted(candidates, key=lambda value: (-value[2], value[0])):
        key = canonical_hash(gates)
        if key in seen:
            continue
        seen.add(key)
        shortlisted.append((rank, gates, lock_delta))
        if len(shortlisted) >= max(1, int(limit)):
            break

    results: list[dict[str, Any]] = []
    for rank, gates, lock_delta in shortlisted:
        masks = _apply_gate_list(base_masks, arrays, gates)
        gated_base, rows, stress_rows = _run_policy(
            frames,
            masks,
            {"SOL": SOL_EXTENSION, "BTC": BTC_SHOCK_EXTENSION},
        )
        item = _result(rank, gates, gated_base, rows, stress_rows, original_rows, bounds)
        item["source_lockbox_gate_delta_net_bps"] = lock_delta
        item["causal_extension"] = {"SOL": SOL_EXTENSION, "BTC": BTC_SHOCK_EXTENSION}
        results.append(item)
    results.sort(key=lambda item: float(item["splits"]["lockbox"]["delta_net_bps"]), reverse=True)

    output = {
        "schema_version": "long_50k_gate_extension_composition_search_v1",
        "report": "LONG_50K_GATE_EXTENSION_COMPOSITION_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "gate_report": str(gate_report_path.relative_to(ROOT)).replace("\\", "/"),
            "source_report_hash": source.get("report_hash"),
            "gate_report_hash": gate_report.get("report_hash"),
        },
        "contract": {
            "signal_candle": "closed",
            "entry_latency_bars": 4,
            "base_horizon_bars": HORIZON_BARS,
            "extension_checkpoint": "bar48 close",
            "extension": "SOL h96 + BTC h96 shock",
            "selection": "entry gates selected in supplied development report; extension thresholds fixed from prior train research",
        },
        "baseline": _summary(original_rows),
        "shortlist_size": len(shortlisted),
        "results": results,
        "interpretation": "Chronological composition screen only. Results require dedicated controls, independent engine parity and fresh unseen data before shadow use.",
    }
    output["report_hash"] = canonical_hash({"source": output["source"], "contract": output["contract"], "baseline": output["baseline"], "results": output["results"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-report", default=str(GATE_REPORT_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()
    report = run(gate_report_path=Path(args.gate_report), save_path=Path(args.save), limit=max(1, int(args.limit)))
    for item in report["results"]:
        full = item["full"]
        lock = item["splits"]["lockbox"]
        print(
            "rank=", item["rank"],
            "full=", round(full["net_return_bps"], 2),
            "recent=", round(item["recent_120d"]["net_return_bps"], 2),
            "holdout=", round(item["holdout_219d"]["net_return_bps"], 2),
            "lock_delta=", round(lock["delta_net_bps"], 2),
            "stress=", round(item["stress"]["net_return_bps"], 2),
        )
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
