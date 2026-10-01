# -*- coding: utf-8 -*-
"""Chronological lockbox for 50k causal loss-gate combinations.

Thresholds and combinations are discovered using only the first 70% of the
executed trade chronology.  They are then replayed from the full signal masks,
and the final 30% is reported as an untouched lockbox.  This is still research
evidence (the base family itself was previously selected), but it prevents
the gate screen from using the later period to choose its thresholds.
"""

from __future__ import annotations

import argparse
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
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply, _replay  # noqa: E402
from analysis.strategy_factory.long_50k_loss_separator_deep_search import _make_single_and_pair_candidates  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS, _feature_arrays  # noqa: E402


CSV_DEFAULT = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_lockbox_search_730d_20260828.json"


def _row_exclusion(data: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    scope = str(candidate["scope"])
    selected_scope = data["symbol"].eq(scope) if scope != "ALL" else pd.Series(True, index=data.index)
    masks: list[pd.Series] = []
    for condition in candidate["conditions"]:
        values = pd.to_numeric(data[condition["feature"]], errors="coerce")
        masks.append((values >= float(condition["threshold"])) if condition["operator"] == "ge" else (values <= float(condition["threshold"])))
    excluded = masks[0]
    for mask in masks[1:]:
        excluded = excluded & mask if str(candidate["mode"]) == "and" else excluded | mask
    return selected_scope & excluded.fillna(False)


def _combo_train_summary(train: pd.DataFrame, combo: list[dict[str, Any]]) -> dict[str, Any]:
    excluded = pd.Series(False, index=train.index)
    for candidate in combo:
        excluded |= _row_exclusion(train, candidate)
    values = pd.to_numeric(train.loc[excluded, "net_return_bps"], errors="coerce").dropna()
    loss = values[values < 0]
    winner = values[values > 0]
    return {"selected_count": int(len(values)), "selected_net_bps": float(values.sum()) if len(values) else 0.0, "loss_saved_bps": float(-loss.sum()) if len(loss) else 0.0, "winner_cost_bps": float(winner.sum()) if len(winner) else 0.0}


def _time_subset(rows: list[dict[str, Any]], cutoff: pd.Timestamp, newer: bool) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        ts = pd.Timestamp(row["signal_time"])
        if (ts > cutoff) == newer:
            result.append(row)
    return result


def run(*, csv_path: Path = CSV_DEFAULT, save_path: Path = SAVE_DEFAULT, shortlist: int = 12, top: int = 12) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    data = pd.read_csv(csv_path, parse_dates=["signal_time"]).sort_values("signal_time").reset_index(drop=True)
    split_index = int(len(data) * 0.70) - 1
    cutoff = pd.Timestamp(data.loc[split_index, "signal_time"])
    train = data.iloc[: split_index + 1].copy()
    lockbox = data.iloc[split_index + 1 :].copy()
    discovered = _make_single_and_pair_candidates(train, max_candidates=max(40, int(shortlist) * 4))
    # A mechanistic pocket identified in the first diagnostic pass is kept in
    # the lockbox even when its development loss is not among the largest. It
    # tests whether the OI-expansion/upper-location thesis survives a forward
    # period rather than allowing the row-level loss ranking to crowd it out.
    stable_oi_gate = {
        "scope": "ALL",
        "mode": "and",
        "conditions": [
            {"feature": "signal_oi24", "operator": "ge", "threshold": 0.015206055703053495, "quantile": 0.70},
            {"feature": "signal_loc", "operator": "ge", "threshold": 0.6612886007229974, "quantile": 0.70},
        ],
        "diagnostic": {"name": "stable_oi24_loc_from_development"},
    }
    discovered = [stable_oi_gate] + [item for item in discovered if item.get("conditions") != stable_oi_gate["conditions"]]
    discovered = discovered[: max(2, int(shortlist))]
    combos: list[list[dict[str, Any]]] = []
    for size in (1, 2, 3):
        for indices in itertools.combinations(range(len(discovered)), size):
            combo = [discovered[index] for index in indices]
            summary = _combo_train_summary(train, combo)
            if summary["selected_count"] >= 8 and summary["selected_net_bps"] < 0:
                combos.append(combo)
    combos.sort(key=lambda combo: _combo_train_summary(train, combo)["selected_net_bps"])
    combos = combos[: max(1, int(top))]

    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    masks = _choice_masks(frames, source)
    arrays = {}
    for symbol in SYMBOLS:
        arrays[symbol] = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        arrays[symbol]["return6"] = close.pct_change(6).to_numpy(dtype=float)
        arrays[symbol]["return12"] = close.pct_change(12).to_numpy(dtype=float)
    base_rows = _replay(frames, masks, "base")
    base_train = _time_subset(base_rows, cutoff, newer=False)
    base_lockbox = _time_subset(base_rows, cutoff, newer=True)
    results: list[dict[str, Any]] = []
    for rank, combo in enumerate(combos, start=1):
        gated_masks = {symbol: masks[symbol].copy() for symbol in SYMBOLS}
        for candidate in combo:
            _apply(gated_masks, arrays, candidate)
        rows = _replay(frames, gated_masks, "base")
        stress = _replay(frames, gated_masks, "stress")
        train_rows = _time_subset(rows, cutoff, newer=False)
        lock_rows = _time_subset(rows, cutoff, newer=True)
        results.append({
            "rank": rank,
            "gates": combo,
            "discovery_train": _combo_train_summary(train, combo),
            "exact": {"full": _summary(rows), "development": _summary(train_rows), "lockbox": _summary(lock_rows), "stress": _summary(stress)},
            "lockbox_delta_net_bps": float(_summary(lock_rows)["net_return_bps"] - _summary(base_lockbox)["net_return_bps"]),
            "lockbox_delta_loss_bps": float(_summary(lock_rows)["loss_bps_abs"] - _summary(base_lockbox)["loss_bps_abs"]),
        })
    report = {
        "schema_version": "long_50k_loss_gate_lockbox_search_v1",
        "report": "LONG_50K_LOSS_GATE_LOCKBOX_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "split": {"method": "trade chronology", "development_count": len(train), "lockbox_count": len(lockbox), "cutoff": cutoff.isoformat(), "development_fraction": 0.70},
        "baseline": {"full": _summary(base_rows), "development": _summary(base_train), "lockbox": _summary(base_lockbox)},
        "search": {"discovered_count": len(discovered), "combo_count": len(combos), "shortlist": int(shortlist), "top": int(top), "controls": "NOT_RUN"},
        "results": results,
        "interpretation": "Gate thresholds are selected only from development rows. Lockbox is reported separately; no result is shadow/live approval.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "split": report["split"], "baseline": report["baseline"], "results": results})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--shortlist", type=int, default=12)
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()
    report = run(csv_path=Path(args.csv), save_path=Path(args.save), shortlist=max(2, int(args.shortlist)), top=max(1, int(args.top)))
    print("BASE", report["baseline"])
    for item in report["results"]:
        print(item["rank"], "dev_net=", round(item["exact"]["development"]["net_return_bps"], 2), "lock_net=", round(item["exact"]["lockbox"]["net_return_bps"], 2), "lock_loss=", round(item["exact"]["lockbox"]["loss_bps_abs"], 2), "lock_delta=", round(item["lockbox_delta_net_bps"], 2), "full=", round(item["exact"]["full"]["net_return_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
