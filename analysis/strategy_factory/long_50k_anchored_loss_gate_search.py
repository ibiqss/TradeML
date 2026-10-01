# -*- coding: utf-8 -*-
"""Anchored, causal loss-gate search for the 50k LONG family.

The first half of the chronology discovers gates, the next 20 percent is used
only for a tuning shortlist, and the final 30 percent is an untouched lockbox.
Both signal and actual-entry candle context are considered.  This is a
research artifact only: exact replay and the normal validation suite are still
required before any operational use.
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
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _replay  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_gate_search import (  # noqa: E402
    SYMBOLS,
    _apply_candidate,
    _build_arrays,
    _make_candidates,
    _row_level_eval,
)


CSV_DEFAULT = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_anchored_loss_gate_search_730d_20260828.json"
VERSION = "long_50k_anchored_loss_gate_search_v1"


def _slice(rows: list[dict[str, Any]], start: pd.Timestamp, end: pd.Timestamp | None = None) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        ts = pd.Timestamp(row["signal_time"])
        if ts >= start and (end is None or ts < end):
            out.append(row)
    return out


def _row_stats(data: pd.DataFrame, candidate: dict[str, Any], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    return _row_level_eval(data, candidate, start, end)


def run(*, csv_path: Path = CSV_DEFAULT, save_path: Path = SAVE_DEFAULT, max_candidates: int = 240, exact_top: int = 20) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    data = pd.read_csv(csv_path, parse_dates=["signal_time"]).sort_values("signal_time").reset_index(drop=True)
    data["net_return_bps"] = pd.to_numeric(data["net_return_bps"], errors="coerce")
    data = data.dropna(subset=["net_return_bps", "signal_time", "symbol"]).reset_index(drop=True)
    n = len(data)
    train_end = max(1, int(n * 0.50))
    tune_end = max(train_end + 1, int(n * 0.70))
    train = data.iloc[:train_end].copy()
    tune = data.iloc[train_end:tune_end].copy()
    lock = data.iloc[tune_end:].copy()
    train_start = pd.Timestamp(data["signal_time"].min())
    tune_start = pd.Timestamp(tune["signal_time"].min())
    tune_end_ts = pd.Timestamp(tune["signal_time"].max()) + pd.Timedelta(microseconds=1)
    lock_start = pd.Timestamp(lock["signal_time"].min())
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    arrays = _build_arrays(frames)
    baseline_rows = _replay(frames, base_masks, "base")
    candidates = _make_candidates(train, max_candidates=max(8, int(max_candidates)))
    screened: list[dict[str, Any]] = []
    for candidate in candidates:
        tune_eval = _row_stats(data, candidate, tune_start, tune_end_ts)
        lock_eval = _row_stats(data, candidate, lock_start, pd.Timestamp.max.tz_localize("UTC"))
        item = {"candidate": candidate, "tune": tune_eval, "lockbox": lock_eval}
        item["tune_rank_score"] = float(tune_eval["delta_net_bps"])
        item["lockbox_delta_net_bps"] = float(lock_eval["delta_net_bps"])
        item["lockbox_delta_loss_bps"] = float(lock_eval["delta_loss_bps"])
        screened.append(item)
    # Parameter selection is based only on the intermediate tuning interval.
    shortlisted = sorted(screened, key=lambda x: (-x["tune_rank_score"], -x["tune"]["delta_loss_bps"]))[: max(1, int(exact_top))]
    exact: list[dict[str, Any]] = []
    baseline_tune = _summary(_slice(baseline_rows, tune_start, tune_end_ts))
    baseline_lock = _summary(_slice(baseline_rows, lock_start))
    for item in shortlisted:
        candidate = item["candidate"]
        gated = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        _apply_candidate(gated, arrays, candidate)
        gated_rows = _replay(frames, gated, "base")
        gate_tune = _summary(_slice(gated_rows, tune_start, tune_end_ts))
        gate_lock = _summary(_slice(gated_rows, lock_start))
        exact.append({
            "candidate": candidate,
            "tune": {"baseline": baseline_tune, "gated": gate_tune, "delta_net_bps": float(gate_tune["net_return_bps"] - baseline_tune["net_return_bps"]), "delta_loss_bps": float(gate_tune["loss_bps_abs"] - baseline_tune["loss_bps_abs"])},
            "lockbox": {"baseline": baseline_lock, "gated": gate_lock, "delta_net_bps": float(gate_lock["net_return_bps"] - baseline_lock["net_return_bps"]), "delta_loss_bps": float(gate_lock["loss_bps_abs"] - baseline_lock["loss_bps_abs"])},
        })
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_ANCHORED_LOSS_GATE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "contract": {"feature_scope": "signal and entry candle only", "entry_offset_from_signal": 5, "replay": "closed-candle next-open fixed_48"},
        "split": {"method": "50% train / 20% tuning / 30% untouched lockbox", "train_count": len(train), "tune_count": len(tune), "lockbox_count": len(lock), "train_start": train_start.isoformat(), "tune_start": tune_start.isoformat(), "tune_end": tune_end_ts.isoformat(), "lockbox_start": lock_start.isoformat()},
        "baseline": {"all": _summary(baseline_rows), "tune": baseline_tune, "lockbox": baseline_lock},
        "screen": {"candidate_count": len(candidates), "shortlist_count": len(shortlisted), "selection": "train-only pocket discovery, tune-only ranking", "candidates": screened},
        "exact_replay": exact,
        "interpretation": "The lockbox is not used to choose parameters. Positive exact lockbox evidence is necessary but not sufficient; run full controls before accepting a gate.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "split": report["split"], "baseline": report["baseline"], "exact_replay": report["exact_replay"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--max-candidates", type=int, default=240)
    parser.add_argument("--exact-top", type=int, default=20)
    args = parser.parse_args()
    report = run(csv_path=Path(args.csv), save_path=Path(args.save), max_candidates=max(8, args.max_candidates), exact_top=max(1, args.exact_top))
    print("BASE", report["baseline"])
    print("EXACT")
    for item in report["exact_replay"]:
        c = item["candidate"]
        print(c["scope"], c["mode"], [(x["feature"], x["operator"], round(float(x["threshold"]), 6)) for x in c["conditions"]], "tune=", round(item["tune"]["delta_net_bps"], 2), "lock=", round(item["lockbox"]["delta_net_bps"], 2), "lock_loss=", round(item["lockbox"]["delta_loss_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
