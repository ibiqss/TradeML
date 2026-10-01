# -*- coding: utf-8 -*-
"""Reproduce the best per-symbol LONG mechanisms as one research pool.

The source search selected each coin independently.  This module only
replays those exact candidates and reports whether their pooled result survives
the recent/holdout/stress checks.  It never writes a strategy candidate,
shadow bundle, live config, or order.
"""

from __future__ import annotations

import argparse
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
DEFAULT_OUTPUT = ROOT / "analysis/reports/long_per_symbol_mechanism_pool_730d_20260830.json"


def _window(trades: pd.DataFrame, days: int) -> pd.DataFrame:
    if trades.empty:
        return trades
    end = pd.to_datetime(trades["entry_time"], utc=True).max()
    return trades[pd.to_datetime(trades["entry_time"], utc=True) >= end - pd.Timedelta(days=days)].copy()


def _window_report(trades: pd.DataFrame, days: int) -> dict[str, Any]:
    subset = _window(trades, days)
    return {
        "summary": _summarize_trades(subset),
        "stress": _summarize_trades(_stress_trades(subset)),
        "walk_forward": _walk_forward(subset),
        "monte_carlo": _monte_carlo(subset),
    }


def build(source: Path = SOURCE) -> dict[str, Any]:
    src = json.loads(source.read_text(encoding="utf-8"))
    selected: dict[str, dict[str, Any]] = {row["symbol"]: row["best"] for row in src["symbols"]}
    rows: list[pd.DataFrame] = []
    replay: dict[str, Any] = {}
    for symbol in ("BTC", "ETH", "SOL"):
        candidate = selected[symbol]
        frame = frame_for(symbol)
        signal = signal_for_candidate(frame, candidate)
        trades = run_non_overlap_backtest(
            frame,
            signal,
            int(candidate["exit_bars"]),
            exit_model=str(candidate.get("exit_model", "fixed")),
        )
        trades = trades.copy()
        trades["symbol"] = symbol
        trades["candidate"] = candidate["motif"]
        rows.append(trades)
        replay[symbol] = {
            "motif": candidate["motif"],
            "filter": candidate["filter"],
            "delay_bars": candidate["delay_bars"],
            "exit_bars": candidate["exit_bars"],
            "exit_model": candidate.get("exit_model", "fixed"),
            "mechanism": candidate["mechanism"],
            "source_decision": candidate.get("decision"),
            "summary": _summarize_trades(trades),
            "stress": _summarize_trades(_stress_trades(trades)),
        }

    pooled = pd.concat(rows, ignore_index=True).sort_values("entry_time").reset_index(drop=True)
    report: dict[str, Any] = {
        "schema_version": "long_per_symbol_mechanism_pool_v1",
        "report": "LONG_PER_SYMBOL_MECHANISM_POOL",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {
            "report": str(source.relative_to(ROOT)).replace("\\", "/"),
            "selection": "source report's independent per-symbol best rows; no new parameter fit",
        },
        "execution_contract": {
            "side": "LONG",
            "entry_exit": "exact source candidate replay",
            "pooling": "one notional unit per symbol; simultaneous symbols are retained",
            "raw_alpha_unlevered": True,
            "base_and_stress_separate": True,
        },
        "components": replay,
        "pooled": {
            "full": _summarize_trades(pooled),
            "stress": _summarize_trades(_stress_trades(pooled)),
            "windows": {str(days): _window_report(pooled, days) for days in (730, 365, 180, 120)},
        },
        "decision": {
            "status": "RESEARCH_MORE",
            "reason": "Per-symbol discovery is exploratory; pooled controls, symbol concentration and source gates remain binding.",
            "target_100k_bps_met": False,
            "short_scope": "EXCLUDED",
            "no_promotion": True,
        },
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = build(Path(args.source))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "side_scope": report["side_scope"],
        "full": report["pooled"]["full"],
        "stress": report["pooled"]["stress"],
        "recent_180d": report["pooled"]["windows"]["180"]["summary"],
        "holdout_120d": report["pooled"]["windows"]["120"]["summary"],
        "status": report["decision"]["status"],
        "saved": str(output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
