# -*- coding: utf-8 -*-
"""Chronological validation of independent per-symbol LONG mechanisms.

The source discovery produced a small shortlist for each coin.  This module
replays those rows, ranks only on the first 80% of the common 730-day window,
and reports the untouched final 20% lockbox.  It is explicitly LONG-only and
research-only: no candidate, bundle, live config, or order is produced.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.pure_long_target_search import (  # noqa: E402
    _monte_carlo,
    _stress_trades,
    _summarize_trades,
    _walk_forward,
    frame_for,
    run_non_overlap_backtest,
    signal_for_candidate,
)


SOURCE = ROOT / "analysis/reports/pure_long_target_search_20260830_long_only.json"
DEFAULT_OUTPUT = ROOT / "analysis/reports/long_per_symbol_grid_validation_730d_20260830.json"
SYMBOLS = ("BTC", "ETH", "SOL")


def _bounds(frames: dict[str, pd.DataFrame], scope_days: int = 730) -> dict[str, pd.Timestamp]:
    end = min(pd.Timestamp(frame.index.max()) for frame in frames.values()).tz_localize("UTC")
    start = end - pd.Timedelta(days=scope_days)
    span = end - start
    return {"start": start, "train_end": start + span * 0.60, "tune_end": start + span * 0.80, "lock_start": start + span * 0.80, "end": end}


def _at(trades: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
    if trades.empty:
        return trades
    t = pd.to_datetime(trades["entry_time"], utc=True)
    mask = pd.Series(True, index=trades.index)
    if start is not None:
        mask &= t >= start
    if end is not None:
        mask &= t < end
    return trades.loc[mask].copy()


def _periods(trades: pd.DataFrame, b: dict[str, pd.Timestamp]) -> dict[str, pd.DataFrame]:
    recent_start = b["end"] - pd.Timedelta(days=120)
    return {
        "full": _at(trades, b["start"], b["end"] + pd.Timedelta(seconds=1)),
        "train": _at(trades, b["start"], b["train_end"]),
        "tune": _at(trades, b["train_end"], b["tune_end"]),
        "lockbox": _at(trades, b["lock_start"], b["end"] + pd.Timedelta(seconds=1)),
        "recent_120d": _at(trades, recent_start, b["end"] + pd.Timedelta(seconds=1)),
    }


def _metrics(trades: pd.DataFrame, b: dict[str, pd.Timestamp]) -> dict[str, Any]:
    periods = _periods(trades, b)
    return {name: _summarize_trades(value) for name, value in periods.items()}


def _unique_shortlist(src: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in src["symbols"]:
        seen: set[tuple[Any, ...]] = set()
        values: list[dict[str, Any]] = []
        for candidate in row.get("screened_top", []):
            key = (candidate.get("motif"), candidate.get("filter"), candidate.get("delay_bars"), candidate.get("exit_bars"))
            if key in seen:
                continue
            seen.add(key)
            values.append(candidate)
        out[row["symbol"]] = values
    return out


def build(source: Path = SOURCE, top_per_symbol: int = 8) -> dict[str, Any]:
    src = json.loads(source.read_text(encoding="utf-8"))
    shortlist = _unique_shortlist(src)
    shortlist = {symbol: rows[: max(1, int(top_per_symbol))] for symbol, rows in shortlist.items()}
    frames = {symbol: frame_for(symbol) for symbol in SYMBOLS}
    bounds = _bounds(frames)
    components: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in SYMBOLS}
    for symbol in SYMBOLS:
        for candidate in shortlist[symbol]:
            frame = frames[symbol]
            signal = signal_for_candidate(frame, candidate)
            trades = run_non_overlap_backtest(frame, signal, int(candidate["exit_bars"]), exit_model=str(candidate.get("exit_model", "fixed")))
            metrics = _metrics(trades, bounds)
            components[symbol].append({
                "key": {
                    "motif": candidate["motif"],
                    "filter": candidate["filter"],
                    "delay_bars": candidate["delay_bars"],
                    "exit_bars": candidate["exit_bars"],
                    "exit_model": candidate.get("exit_model", "fixed"),
                },
                "mechanism": candidate["mechanism"],
                "source_score": candidate.get("score"),
                "metrics": metrics,
                "trades": trades,
            })

    combinations: list[dict[str, Any]] = []
    for combo in itertools.product(*(components[symbol] for symbol in SYMBOLS)):
        pooled = pd.concat([item["trades"] for item in combo], ignore_index=True).sort_values("entry_time").reset_index(drop=True)
        metrics = _metrics(pooled, bounds)
        # ``pure_long_target_search`` expresses the wallet-normalized bps as
        # ``total_pnl`` with a 10,000-unit reference wallet (1 bps == 1 unit).
        train_tune = metrics["train"].get("total_pnl", 0.0) + metrics["tune"].get("total_pnl", 0.0)
        combinations.append({
            "selection_score_train_plus_tune_bps": float(train_tune),
            "components": {SYMBOLS[i]: combo[i]["key"] for i in range(len(SYMBOLS))},
            "full": metrics["full"],
            "train": metrics["train"],
            "tune": metrics["tune"],
            "lockbox": metrics["lockbox"],
            "recent_120d": metrics["recent_120d"],
            "stress": _summarize_trades(_stress_trades(_periods(pooled, bounds)["full"])),
            "trades": pooled,
        })

    # All selection happens before reading lockbox metrics.  Keep the shortlist
    # small enough for a report while retaining any full-sample >69k row.
    ranked = sorted(combinations, key=lambda row: row["selection_score_train_plus_tune_bps"], reverse=True)
    top = ranked[:20]
    for row in top:
        pooled = row.pop("trades")
        row["controls"] = {
            "walk_forward_lockbox": _walk_forward(_periods(pooled, bounds)["lockbox"]),
            "monte_carlo_lockbox": _monte_carlo(_periods(pooled, bounds)["lockbox"]),
        }
    full_over_target = [row for row in ranked if float(row["full"].get("total_pnl", 0.0)) >= 100000.0]
    return {
        "schema_version": "long_per_symbol_grid_validation_v1",
        "report": "LONG_PER_SYMBOL_GRID_VALIDATION",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {"report": str(source.relative_to(ROOT)).replace("\\", "/"), "shortlist_counts": {s: len(components[s]) for s in SYMBOLS}, "top_per_symbol": int(top_per_symbol)},
        "scope": {"timeframe": "1h", "scope_days": 730, "bounds": {k: v.isoformat() for k, v in bounds.items()}, "selection": "train_plus_tune_only", "lockbox_is_untouched": True},
        "component_summaries": {s: [{k: v[k] for k in ("key", "mechanism", "source_score", "metrics")} for v in components[s]] for s in SYMBOLS},
        "ranked_top20": top,
        "full_sample_over_100k_count": len(full_over_target),
        "decision": {
            "status": "RESEARCH_MORE",
            "standalone_target_robust": False,
            "reason": "Per-symbol pool may exceed 100k on full history, but final lockbox, stress and control results remain binding; no promotion is performed.",
            "short_scope": "EXCLUDED",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--top-per-symbol", type=int, default=8)
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = build(Path(args.source), top_per_symbol=max(1, int(args.top_per_symbol)))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    best = report["ranked_top20"][0] if report["ranked_top20"] else {}
    print(json.dumps({
        "side_scope": report["side_scope"],
        "combinations": report["source"]["shortlist_counts"],
        "full_sample_over_100k_count": report["full_sample_over_100k_count"],
        "top": {k: best.get(k) for k in ("selection_score_train_plus_tune_bps", "full", "lockbox", "recent_120d", "stress")},
        "status": report["decision"]["status"],
        "saved": str(output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
