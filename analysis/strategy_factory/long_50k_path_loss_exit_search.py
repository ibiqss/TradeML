# -*- coding: utf-8 -*-
"""Causal early-path loss control search for the 50k LONG family.

The frozen family uses a 48-bar fixed horizon.  This research module does not
change the entry signal; it asks whether a position can be cut at a closed
candle when a demonstrably failed continuation is already visible.  Rules use
only information through the checkpoint candle and are selected on an early
chronological training slice.  The final slice is reported as an untouched
lockbox.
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
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _replay  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


CSV_DEFAULT = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_path_loss_exit_search_730d_20260828.json"
PATH_CSV_DEFAULT = ROOT / "analysis/reports/long_50k_path_loss_exit_features_730d_20260828.csv"
VERSION = "long_50k_path_loss_exit_search_v1"
CHECKPOINTS = (12, 18, 24, 30)
RETURN_THRESHOLDS = (-50.0, -100.0, -150.0, -200.0, -250.0, -300.0, -400.0)
STALE_THRESHOLDS = (0, 4, 8, 12)
FLOW_THRESHOLDS: tuple[float | None, ...] = (None, 0.0, -0.02)
RANGE_MAXES: tuple[float | None, ...] = (None, 0.3, 0.5, 0.7)
MFE_MAXES: tuple[float | None, ...] = (None, 50.0, 100.0, 150.0)


def _path_features(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in rows:
        symbol = str(row["symbol"])
        frame = frames[symbol]
        entry_index = int(row["entry_index"])
        entry = float(frame.iloc[entry_index]["open"])
        record: dict[str, Any] = {
            "symbol": symbol,
            "signal_time": str(row["signal_time"]),
            "signal_index": int(row["signal_index"]),
            "entry_index": entry_index,
            "net_return_bps": float(row.get("net_return_bps", 0.0)),
            "label": "WIN" if float(row.get("net_return_bps", 0.0)) > 0 else "LOSS",
        }
        for checkpoint in CHECKPOINTS:
            end = min(len(frame) - 1, entry_index + checkpoint - 1)
            segment = frame.iloc[entry_index : end + 1]
            close = float(frame.iloc[end]["close"])
            high = float(pd.to_numeric(segment["high"], errors="coerce").max())
            low = float(pd.to_numeric(segment["low"], errors="coerce").min())
            ret = (close / entry - 1.0) * 10000.0
            mfe = (high / entry - 1.0) * 10000.0
            mae = (low / entry - 1.0) * 10000.0
            highs = pd.to_numeric(segment["high"], errors="coerce").to_numpy(dtype=float)
            favorable = (highs / entry - 1.0) * 10000.0
            peak = float("-inf")
            bars_since_high = 0
            for value in favorable:
                if value > peak:
                    peak = value
                    bars_since_high = 0
                else:
                    bars_since_high += 1
            flow = pd.to_numeric(segment.get("flow_delta"), errors="coerce") if "flow_delta" in segment else pd.Series(dtype=float)
            oi24 = pd.to_numeric(frame.iloc[end].get("oi_pct_24"), errors="coerce")
            range_pos = pd.to_numeric(frame.iloc[end].get("range_position48"), errors="coerce")
            ema24 = pd.to_numeric(frame.iloc[end].get("ema24"), errors="coerce")
            record.update({
                f"k{checkpoint}_ret": float(ret),
                f"k{checkpoint}_mfe": float(mfe),
                f"k{checkpoint}_mae": float(mae),
                f"k{checkpoint}_stale": int(bars_since_high),
                f"k{checkpoint}_flow_mean": float(flow.mean()) if len(flow.dropna()) else np.nan,
                f"k{checkpoint}_flow_last": float(flow.iloc[-1]) if len(flow) and pd.notna(flow.iloc[-1]) else np.nan,
                f"k{checkpoint}_oi24": float(oi24) if pd.notna(oi24) else np.nan,
                f"k{checkpoint}_range_pos": float(range_pos) if pd.notna(range_pos) else np.nan,
                f"k{checkpoint}_ema_gap": float((close / float(ema24) - 1.0) * 10000.0) if pd.notna(ema24) and float(ema24) > 0 else np.nan,
            })
        records.append(record)
    return pd.DataFrame(records).sort_values("signal_time").reset_index(drop=True)


def _trigger_mask(data: pd.DataFrame, rule: dict[str, Any]) -> pd.Series:
    k = int(rule["checkpoint"])
    mask = pd.to_numeric(data[f"k{k}_ret"], errors="coerce") <= float(rule["return_max"])
    if rule.get("stale_min", 0):
        mask &= pd.to_numeric(data[f"k{k}_stale"], errors="coerce") >= int(rule["stale_min"])
    if rule.get("flow_max") is not None:
        mask &= pd.to_numeric(data[f"k{k}_flow_mean"], errors="coerce") <= float(rule["flow_max"])
    if rule.get("range_max") is not None:
        mask &= pd.to_numeric(data[f"k{k}_range_pos"], errors="coerce") <= float(rule["range_max"])
    if rule.get("mfe_max") is not None:
        mask &= pd.to_numeric(data[f"k{k}_mfe"], errors="coerce") <= float(rule["mfe_max"])
    return mask.fillna(False)


def _make_rules() -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for checkpoint, ret, stale, flow, range_max, mfe in itertools.product(CHECKPOINTS, RETURN_THRESHOLDS, STALE_THRESHOLDS, FLOW_THRESHOLDS, RANGE_MAXES, MFE_MAXES):
        # Avoid rules that are merely a very loose copy of the fixed horizon
        # and avoid a severe over-parameterized gate in the tiny train slice.
        if stale == 0 and flow is None and range_max is None and mfe is None:
            continue
        rules.append({"checkpoint": checkpoint, "return_max": ret, "stale_min": stale, "flow_max": flow, "range_max": range_max, "mfe_max": mfe})
    return rules


def _simulate(data: pd.DataFrame, frames: dict[str, pd.DataFrame], rows_by_key: dict[tuple[str, int], dict[str, Any]], rule: dict[str, Any], *, scenario: str = "base") -> list[dict[str, Any]]:
    trigger = _trigger_mask(data, rule)
    output: list[dict[str, Any]] = []
    for index, row in data.iterrows():
        original = rows_by_key[(str(row["symbol"]), int(row["signal_index"]))]
        if not bool(trigger.iloc[index]):
            output.append(dict(original))
            continue
        frame = frames[str(row["symbol"])]
        entry_index = int(original["entry_index"])
        checkpoint = int(rule["checkpoint"])
        current = min(len(frame) - 1, entry_index + checkpoint - 1)
        exit_index = min(current + 1, int(original["exit_index"]))
        entry = float(frame.iloc[entry_index]["open"])
        exit_price = float(frame.iloc[exit_index]["open"]) if exit_index > current else float(frame.iloc[current]["close"])
        signed = (exit_price / entry - 1.0) * 10000.0
        fees = float(original.get("fees_bps", 0.0))
        slip = float(original.get("slippage_bps", 0.0))
        stress = float(original.get("stress_bps", 0.0)) if scenario == "stress" else 0.0
        updated = dict(original)
        updated["exit_index"] = exit_index
        updated["exit_time"] = pd.Timestamp(frame.index[exit_index]).isoformat()
        updated["bars_held"] = int(exit_index - entry_index + 1)
        updated["exit_price"] = exit_price
        updated["gross_return_bps"] = signed
        updated["net_return_bps"] = signed - fees - slip - stress
        updated["stress_bps"] = stress
        updated["exit_reason"] = "CAUSAL_PATH_FAILURE"
        updated["path_exit_checkpoint"] = checkpoint
        output.append(updated)
    output.sort(key=lambda item: (str(item.get("signal_time", "")), str(item.get("symbol", ""))))
    return output


def _date_slice(rows: list[dict[str, Any]], start: pd.Timestamp, end: pd.Timestamp | None = None) -> list[dict[str, Any]]:
    return [row for row in rows if pd.Timestamp(row["signal_time"]) >= start and (end is None or pd.Timestamp(row["signal_time"]) < end)]


def run(*, csv_path: Path = CSV_DEFAULT, save_path: Path = SAVE_DEFAULT, path_csv: Path = PATH_CSV_DEFAULT, top: int = 30) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    data = pd.read_csv(csv_path, parse_dates=["signal_time"]).sort_values("signal_time").reset_index(drop=True)
    data["net_return_bps"] = pd.to_numeric(data["net_return_bps"], errors="coerce")
    data = data.dropna(subset=["net_return_bps", "signal_time", "symbol", "signal_index"]).reset_index(drop=True)
    n = len(data)
    train_end = max(1, int(n * 0.50))
    tune_end = max(train_end + 1, int(n * 0.70))
    train = data.iloc[:train_end]
    tune = data.iloc[train_end:tune_end]
    lock = data.iloc[tune_end:]
    train_start = pd.Timestamp(data.signal_time.min())
    tune_start = pd.Timestamp(tune.signal_time.min())
    tune_end_ts = pd.Timestamp(tune.signal_time.max()) + pd.Timedelta(microseconds=1)
    lock_start = pd.Timestamp(lock.signal_time.min())

    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    base_masks = _choice_masks(frames, source)
    baseline_rows = _replay(frames, base_masks, "base")
    rows_by_key = {(str(row["symbol"]), int(row["signal_index"])): row for row in baseline_rows}
    path = _path_features(baseline_rows, frames)
    path_csv.parent.mkdir(parents=True, exist_ok=True)
    path.to_csv(path_csv, index=False)
    rules = _make_rules()
    screened: list[dict[str, Any]] = []
    baseline_train = _summary(_date_slice(baseline_rows, train_start, tune_start))
    baseline_tune = _summary(_date_slice(baseline_rows, tune_start, tune_end_ts))
    baseline_lock = _summary(_date_slice(baseline_rows, lock_start))
    for rule in rules:
        mask = _trigger_mask(path, rule)
        train_mask = mask.iloc[:train_end]
        tune_mask = mask.iloc[train_end:tune_end]
        lock_mask = mask.iloc[tune_end:]
        def stats(part: pd.DataFrame, part_mask: pd.Series) -> dict[str, Any]:
            vals = pd.to_numeric(part.loc[part_mask, "net_return_bps"], errors="coerce").dropna()
            neg = vals[vals < 0]
            return {"trigger_count": int(len(vals)), "trigger_net_bps": float(vals.sum()) if len(vals) else 0.0, "trigger_loss_bps": float(-neg.sum()) if len(neg) else 0.0, "trigger_winner_count": int((vals > 0).sum())}
        tr = stats(train, train_mask)
        tu = stats(tune, tune_mask)
        lo = stats(lock, lock_mask)
        screened.append({"rule": rule, "train": tr, "tune": tu, "lockbox_row": lo, "train_delta_net_bps": float(-tr["trigger_net_bps"]), "tune_delta_net_bps": float(-tu["trigger_net_bps"]), "lockbox_delta_net_bps": float(-lo["trigger_net_bps"])})
    # Rank by training improvement only for the initial shortlist.  We then
    # run exact candle-level replay on a wider pool and use the intermediate
    # tuning interval to choose what is displayed.  The lockbox remains
    # untouched by parameter selection.
    screened.sort(key=lambda x: (-x["train_delta_net_bps"], -x["train"]["trigger_loss_bps"], x["train"]["trigger_count"]))
    pool_size = min(len(screened), max(1, int(top)) * 20)
    shortlist_pool = screened[:pool_size]
    exact: list[dict[str, Any]] = []
    for item in shortlist_pool:
        rule = item["rule"]
        tuned_rows = _simulate(path, frames, rows_by_key, rule, scenario="base")
        stressed_rows = _simulate(path, frames, rows_by_key, rule, scenario="stress")
        exact.append({
            "rule": rule,
            "train": {"baseline": baseline_train, "gated": _summary(_date_slice(tuned_rows, train_start, tune_start))},
            "tune": {"baseline": baseline_tune, "gated": _summary(_date_slice(tuned_rows, tune_start, tune_end_ts))},
            "lockbox": {"baseline": baseline_lock, "gated": _summary(_date_slice(tuned_rows, lock_start))},
            "stress": _summary(stressed_rows),
        })
        exact[-1]["delta"] = {
            "train_net_bps": float(exact[-1]["train"]["gated"]["net_return_bps"] - baseline_train["net_return_bps"]),
            "tune_net_bps": float(exact[-1]["tune"]["gated"]["net_return_bps"] - baseline_tune["net_return_bps"]),
            "lockbox_net_bps": float(exact[-1]["lockbox"]["gated"]["net_return_bps"] - baseline_lock["net_return_bps"]),
            "full_net_bps": float(_summary(tuned_rows)["net_return_bps"] - _summary(baseline_rows)["net_return_bps"]),
            "full_loss_bps": float(_summary(tuned_rows)["loss_bps_abs"] - _summary(baseline_rows)["loss_bps_abs"]),
        }
    # Exact tune performance is the only ranking used after replay.  The
    # final lockbox values are reported but never used to choose the winner.
    exact.sort(key=lambda item: (float(item["delta"]["tune_net_bps"]), float(item["delta"]["train_net_bps"])), reverse=True)
    exact = exact[: max(1, int(top))]
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_PATH_LOSS_EXIT_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "trade_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"), "path_csv": str(path_csv.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "contract": {"entry_latency_bars": 4, "fixed_horizon_bars": 48, "path_exit_fill": "next open after checkpoint close", "feature_scope": "closed path through checkpoint only"},
        "split": {"method": "50% train / 20% tune / 30% untouched lockbox", "train_count": len(train), "tune_count": len(tune), "lockbox_count": len(lock), "train_start": train_start.isoformat(), "tune_start": tune_start.isoformat(), "tune_end": tune_end_ts.isoformat(), "lockbox_start": lock_start.isoformat()},
        "baseline": {"full": _summary(baseline_rows), "train": baseline_train, "tune": baseline_tune, "lockbox": baseline_lock},
        "search": {"rule_count": len(rules), "train_shortlist_pool": len(shortlist_pool), "exact_reported": len(exact), "selection": "train-only pool, exact tune-only ranking; lockbox not used to rank", "rule_grid": {"checkpoints": CHECKPOINTS, "return_max": RETURN_THRESHOLDS, "stale_min": STALE_THRESHOLDS, "flow_max": FLOW_THRESHOLDS, "range_max": RANGE_MAXES, "mfe_max": MFE_MAXES}},
        "screen": screened,
        "exact_replay": exact,
        "interpretation": "A path exit is a research candidate only when its exact tune and untouched lockbox both improve without sacrificing a material winner tail. No rule is promoted or shadowed by this module.",
    }
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "split": report["split"], "baseline": report["baseline"], "exact_replay": report["exact_replay"]})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(CSV_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--path-csv", default=str(PATH_CSV_DEFAULT))
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    report = run(csv_path=Path(args.csv), save_path=Path(args.save), path_csv=Path(args.path_csv), top=max(1, int(args.top)))
    print("BASE", report["baseline"])
    print("EXACT")
    for item in report["exact_replay"][:20]:
        print(item["rule"], "train=", round(item["delta"]["train_net_bps"], 2), "tune=", round(item["delta"]["tune_net_bps"], 2), "lock=", round(item["delta"]["lockbox_net_bps"], 2), "full=", round(item["delta"]["full_net_bps"], 2), "loss=", round(item["delta"]["full_loss_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
