# -*- coding: utf-8 -*-
"""Replay prior motif families with the canonical motif backtest.

This is a bridge audit, not a validation pass. It re-runs previously studied
signals through the motif-native execution contract:

- signal N -> entry N+1 open,
- fixed-time exit,
- no trailing,
- no partial close,
- non-overlapping positions.

Research-only. No strategy candidates, approved strategies, or live configs.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.forced_flow_mine_lab import build_mine_frames, mine_specs  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest  # noqa: E402
from analysis.strategy_factory.new_mine_edge_search import build_frames  # noqa: E402
from analysis.strategy_factory.relative_failure_event_zone_lab import (  # noqa: E402
    ZONE_WINDOW_BARS,
    _prep as prep_relative_zone,
    generate_zone_release_signal,
    zone_specs,
)
from analysis.strategy_factory.relative_failure_gauntlet import specs as relative_specs  # noqa: E402
from analysis.strategy_factory.relative_failure_timing_repair import (  # noqa: E402
    _prep as prep_timing_repair,
    variants as timing_repair_variants,
)
from analysis.strategy_factory.sniper_timing_diagnostics import (  # noqa: E402
    build_asset_frame,
    variants as sniper_timing_variants,
)


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
SYMBOLS = ("SOL", "BTC", "ETH")


@dataclass(frozen=True)
class ReplaySpec:
    family: str
    name: str
    symbol: str
    side: str
    exit_bars: int
    source: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _summarize_recent(trades: pd.DataFrame, start: pd.Timestamp, initial_capital: float = 10_000.0) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "mfe_mae_ratio": None,
        }
    sub = trades[pd.to_datetime(trades["signal_time"]) >= start].copy()
    if sub.empty:
        return {
            "trades": 0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "mfe_mae_ratio": None,
        }
    pnl = sub["pnl"].astype(float)
    wins = pnl[pnl > 0].sum()
    losses = pnl[pnl < 0].abs().sum()
    avg_mfe = float(sub["mfe_bps"].mean()) if "mfe_bps" in sub else None
    avg_mae = float(sub["mae_bps"].mean()) if "mae_bps" in sub else None
    return {
        "trades": int(len(sub)),
        "total_pnl": float(pnl.sum()),
        "total_pnl_pct": float(pnl.sum() / initial_capital * 100.0),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "win_rate": float((pnl > 0).mean()),
        "mfe_mae_ratio": float(avg_mfe / avg_mae) if avg_mfe is not None and avg_mae and avg_mae > 0 else None,
    }


def _decision(row: dict[str, Any]) -> tuple[str, list[str]]:
    failed = []
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    if recent["trades"] < 30:
        failed.append("recent_trades")
    if recent["total_pnl_pct"] <= 0:
        failed.append("recent_pnl")
    if recent["profit_factor"] is None or recent["profit_factor"] < 1.20:
        failed.append("recent_pf")
    if holdout["total_pnl_pct"] <= 0:
        failed.append("holdout_pnl")
    if recent["mfe_mae_ratio"] is None or recent["mfe_mae_ratio"] < 1.20:
        failed.append("mfe_mae")
    if not failed:
        return "MOTIF_REPLAY_PROMISING_NOT_VALIDATED", []
    if recent["total_pnl_pct"] > 0:
        return "MOTIF_REPLAY_RESEARCH_MORE", failed
    return "MOTIF_REPLAY_KILL", failed


def _run_spec(frame: pd.DataFrame, spec: ReplaySpec) -> dict[str, Any]:
    signal = spec.fn(frame).fillna(False).astype(bool)
    summary, trades = run_motif_backtest(
        frame,
        signal,
        default_side=spec.side,
        config=MotifBacktestConfig(
            initial_capital=10_000.0,
            position_fraction=1.0,
            max_bars=spec.exit_bars,
            fee_bps_per_side=5.0,
            slippage_bps_per_side=5.0,
            stop_atr_mult=None,
            take_profit_atr_mult=None,
            allow_compounding=False,
        ),
    )
    end = frame.index.max()
    row: dict[str, Any] = {
        "family": spec.family,
        "name": spec.name,
        "symbol": spec.symbol,
        "side": spec.side,
        "exit_bars": spec.exit_bars,
        "source": spec.source,
        "signal_count": int(signal.sum()),
        "full": summary,
        "recent_180d": _summarize_recent(trades, end - pd.Timedelta(days=RECENT_DAYS)),
        "recent_120d": _summarize_recent(trades, end - pd.Timedelta(days=HOLDOUT_DAYS)),
    }
    decision, failed = _decision(row)
    row["decision"] = decision
    row["failed_checks"] = failed
    return row


def _absorption_replay_specs() -> list[ReplaySpec]:
    specs: list[ReplaySpec] = []
    for symbol in SYMBOLS:
        for variant in sniper_timing_variants():
            specs.append(
                ReplaySpec(
                    family="sniper_timing",
                    name=variant.name,
                    symbol=symbol,
                    side=variant.side,
                    exit_bars=variant.exit_bars,
                    source="sniper_timing_diagnostics",
                    fn=variant.fn,
                )
            )
    return specs


def _relative_replay_specs() -> list[ReplaySpec]:
    specs: list[ReplaySpec] = []
    for spec in relative_specs():
        for delay, exit_bars in ((0, 16), (2, 16), (2, 24), (8, 32)):
            specs.append(
                ReplaySpec(
                    family="relative_failure_raw",
                    name=f"{spec.name}_delay{delay}_exit{exit_bars}",
                    symbol=spec.symbol,
                    side=spec.side,
                    exit_bars=exit_bars,
                    source="relative_failure_gauntlet",
                    fn=lambda f, spec=spec, delay=delay: spec.fn(f).shift(delay).fillna(False).astype(bool),
                )
            )
    return specs


def _timing_repair_replay_specs() -> list[ReplaySpec]:
    return [
        ReplaySpec(
            family="relative_failure_timing_repair",
            name=variant.name,
            symbol=variant.symbol,
            side=variant.side,
            exit_bars=variant.exit_bars,
            source="relative_failure_timing_repair",
            fn=variant.fn,
        )
        for variant in timing_repair_variants()
    ]


def _event_zone_replay_specs() -> list[ReplaySpec]:
    return [
        ReplaySpec(
            family="relative_failure_event_zone",
            name=spec.name,
            symbol=spec.symbol,
            side=spec.side,
            exit_bars=spec.exit_bars,
            source="relative_failure_event_zone_lab",
            fn=lambda f, spec=spec: generate_zone_release_signal(f, spec, window=ZONE_WINDOW_BARS),
        )
        for spec in zone_specs()
    ]


def _forced_flow_replay_specs() -> list[ReplaySpec]:
    return [
        ReplaySpec(
            family="forced_flow_mines",
            name=spec.name,
            symbol=spec.symbol,
            side=spec.side,
            exit_bars=spec.exit_bars,
            source="forced_flow_mine_lab",
            fn=spec.fn,
        )
        for spec in mine_specs()
    ]


def build_report() -> dict[str, Any]:
    new_frames = build_frames()
    timing_frames = {symbol: build_asset_frame(symbol) for symbol in SYMBOLS}
    mine_frames = build_mine_frames()
    zone_frames = {symbol: prep_relative_zone(new_frames[symbol]) for symbol in SYMBOLS}
    repair_frames = {symbol: prep_timing_repair(new_frames[symbol]) for symbol in SYMBOLS}

    rows: list[dict[str, Any]] = []
    for spec in _absorption_replay_specs():
        rows.append(_run_spec(timing_frames[spec.symbol], spec))
    for spec in _relative_replay_specs():
        rows.append(_run_spec(new_frames[spec.symbol], spec))
    for spec in _timing_repair_replay_specs():
        rows.append(_run_spec(repair_frames[spec.symbol], spec))
    for spec in _event_zone_replay_specs():
        rows.append(_run_spec(zone_frames[spec.symbol], spec))
    for spec in _forced_flow_replay_specs():
        rows.append(_run_spec(mine_frames[spec.symbol], spec))

    rows.sort(
        key=lambda row: (
            row["decision"] != "MOTIF_REPLAY_PROMISING_NOT_VALIDATED",
            -(row["recent_180d"].get("total_pnl_pct") or -10**9),
        )
    )
    return {
        "schema_version": "motif_backtest_replay_v1",
        "report": "SOL_BTC_ETH_1H_MOTIF_BACKTEST_REPLAY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "contract": "signal N -> entry N+1 open, fixed-time exit, no trailing, no partial, non-overlapping",
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "results": rows,
        "summary": {
            "promising_not_validated": [
                f"{row['symbol']}::{row['name']}"
                for row in rows
                if row["decision"] == "MOTIF_REPLAY_PROMISING_NOT_VALIDATED"
            ],
            "research_more": [
                f"{row['symbol']}::{row['name']}"
                for row in rows
                if row["decision"] == "MOTIF_REPLAY_RESEARCH_MORE"
            ],
            "killed": [
                f"{row['symbol']}::{row['name']}"
                for row in rows
                if row["decision"] == "MOTIF_REPLAY_KILL"
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay old motifs through the motif backtest bridge")
    parser.add_argument("--save", default="analysis/reports/motif_backtest_replay_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["results"][:20]:
        recent = row["recent_180d"]
        print(
            f"{row['symbol']} {row['family']} {row['name']}: {row['decision']} "
            f"trades={recent['trades']} pnl={recent['total_pnl_pct']} "
            f"PF={recent['profit_factor']} failed={','.join(row['failed_checks'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
