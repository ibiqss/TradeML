# -*- coding: utf-8 -*-
"""Spot/perp flow-divergence long search for SOL/BTC/ETH 1h.

Uses newly backfilled 180-day Binance Spot aggTrades against USD-M perpetual
aggTrades. Target remains +200% per coin, unlevered, non-compounding, and
single-position/non-overlap.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.spot_perp_flow_features import add_spot_perp_flow_context  # noqa: E402
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import context_frame  # noqa: E402
from analysis.strategy_factory.pure_long_target_search import (  # noqa: E402
    EXIT_MODELS,
    HOLDOUT_DAYS,
    RECENT_DAYS,
    TARGET_RETURN_PCT,
    _apply_delay,
    _fill_prices,
    _forward_net_bps,
    _monte_carlo,
    _period_trades,
    _stress_trades,
    _summarize_trades,
    _walk_forward,
    controls_for_signal,
    run_non_overlap_backtest,
)


SYMBOLS = ("SOL", "BTC", "ETH")
DELAY_GRID = (0, 1, 2, 3, 4, 6, 8)
EXIT_GRID = (8, 12, 16, 24, 32, 48)
TOP_BACKTEST = 24


@dataclass(frozen=True)
class SpotPerpLongMotif:
    name: str
    mechanism: str
    fn: Callable[[pd.DataFrame], pd.Series]


def motifs() -> tuple[SpotPerpLongMotif, ...]:
    return (
        SpotPerpLongMotif(
            "spot_buy_perp_sell_divergence_long",
            "Spot takers buy while perp takers sell; forced perp pressure lacks spot confirmation.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["spot_agg_delta_ratio"] >= 0.05)
            & (f["perp_agg_delta_ratio"] <= -0.05)
            & (f["spot_perp_delta_spread"] >= 0.10)
            & (f["close_location"] >= 0.45),
        ),
        SpotPerpLongMotif(
            "spot_flat_perp_panic_long",
            "Perp takers panic sell while spot flow refuses to follow.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["perp_agg_delta_ratio"] <= -0.10)
            & (f["spot_agg_delta_ratio"] >= -0.02)
            & (f["premium_z96"] <= 0.0)
            & (f["close_location"] >= 0.50),
        ),
        SpotPerpLongMotif(
            "spot_large_buy_perp_large_sell_long",
            "Large spot buyers oppose large perp sellers at a constructive close.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["spot_large_delta_ratio_10k"] >= 0.02)
            & (f["perp_large_delta_ratio_10k"] <= -0.02)
            & (f["close_location"] >= 0.50),
        ),
        SpotPerpLongMotif(
            "spot_flow_leads_lower_reclaim_long",
            "Three-hour spot accumulation leads while perp flow is weak and price reclaims a local low.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["spot_flow_3"] >= 0.10)
            & (f["perp_flow_3"] <= 0.0)
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close_location"] >= 0.55),
        ),
        SpotPerpLongMotif(
            "spot_accumulation_premium_discount_long",
            "Extreme spot-over-perp flow spread occurs while perp premium is discounted.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["spot_perp_delta_spread_z96"] >= 1.0)
            & (f["premium_z96"] <= -0.50)
            & (f["close_location"] >= 0.50),
        ),
        SpotPerpLongMotif(
            "spot_large_spread_extreme_long",
            "Large-trade spot flow dominates perp large flow at an extreme spread z-score.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["spot_perp_large_spread_z96"] >= 1.25)
            & (f["close_location"] >= 0.50)
            & (f["taker_buy_ratio"] >= 0.48),
        ),
        SpotPerpLongMotif(
            "spot_participation_lower_reclaim_long",
            "Spot participation is meaningful and positive during a lower sweep/reclaim.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["spot_perp_quote_volume_ratio"] >= 0.35)
            & (f["spot_agg_delta_ratio"] > 0.0)
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close_location"] >= 0.55),
        ),
        SpotPerpLongMotif(
            "spot_supports_basis_reclaim_long",
            "Spot-positive/perp-negative flow appears while mark-index basis begins recovering.",
            lambda f: f["spot_perp_flow_ready"]
            & (f["spot_perp_delta_spread"] >= 0.08)
            & (f["basis_z96"] <= -0.50)
            & (f["basis_delta4"] > 0.0)
            & (f["close_location"] >= 0.50),
        ),
    )


def frame_for(symbol: str) -> pd.DataFrame:
    return add_spot_perp_flow_context(context_frame(symbol), symbol)


def signal_for(frame: pd.DataFrame, motif_name: str, delay: int) -> pd.Series:
    motif = {item.name: item for item in motifs()}[motif_name]
    return _apply_delay(motif.fn(frame).fillna(False).astype(bool), delay)


def _profit_factor(values: pd.Series) -> float | None:
    wins = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    return wins / losses if losses > 0 else None


def _event_stats(values: pd.Series) -> dict[str, Any]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "events": int(len(clean)),
        "return_pct": float(clean.sum() / 100.0) if len(clean) else 0.0,
        "profit_factor": _profit_factor(clean) if len(clean) else None,
        "win_rate": float((clean > 0).mean()) if len(clean) else None,
        "avg_bps": float(clean.mean()) if len(clean) else None,
    }


def screen(frame: pd.DataFrame, symbol: str) -> list[dict[str, Any]]:
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    forward = {exit_bars: _forward_net_bps(frame, exit_bars) for exit_bars in EXIT_GRID}
    rows = []
    for motif in motifs():
        base = motif.fn(frame).fillna(False).astype(bool)
        for delay in DELAY_GRID:
            signal = _apply_delay(base, delay)
            for exit_bars in EXIT_GRID:
                pnl = forward[exit_bars].reindex(frame.index[signal]).dropna()
                recent = _event_stats(pnl[pnl.index >= recent_start])
                holdout = _event_stats(pnl[pnl.index >= holdout_start])
                if recent["events"] < 8 or recent["return_pct"] <= 0 or (recent["profit_factor"] or 0.0) < 1.05:
                    continue
                score = recent["return_pct"] * 100.0 + holdout["return_pct"] * 35.0 + ((recent["profit_factor"] or 0.0) - 1.0) * 100.0
                rows.append(
                    {
                        "symbol": symbol,
                        "motif": motif.name,
                        "mechanism": motif.mechanism,
                        "delay_bars": delay,
                        "exit_bars": exit_bars,
                        "event_screen": {"recent_180d": recent, "recent_120d": holdout},
                        "score": float(score),
                    }
                )
    rows.sort(key=lambda row: row["score"], reverse=True)
    selected = list(rows[:12])
    seen = set()
    for row in rows:
        if row["motif"] in seen:
            continue
        seen.add(row["motif"])
        selected.append(row)
    deduped = []
    keys = set()
    for row in selected:
        key = (row["motif"], row["delay_bars"], row["exit_bars"])
        if key in keys:
            continue
        keys.add(key)
        deduped.append(row)
    return deduped[:TOP_BACKTEST]


def evaluate(frame: pd.DataFrame, candidate: dict[str, Any], exit_model: str, heavy: bool = False) -> dict[str, Any]:
    signal = signal_for(frame, candidate["motif"], int(candidate["delay_bars"]))
    trades = run_non_overlap_backtest(frame, signal, int(candidate["exit_bars"]), exit_model=exit_model)
    recent = _period_trades(trades, RECENT_DAYS)
    holdout = _period_trades(trades, HOLDOUT_DAYS)
    stress = _period_trades(_stress_trades(trades), RECENT_DAYS)
    row = {
        **candidate,
        "candidate_type": "spot_perp_single_long",
        "exit_model": exit_model,
        "non_overlap": {
            "full": _summarize_trades(trades),
            "recent_180d": _summarize_trades(recent),
            "recent_120d": _summarize_trades(holdout),
            "stress_180d_extra_20bps": _summarize_trades(stress),
            "walk_forward_recent": _walk_forward(recent) if heavy else {"status": "NOT_RUN_FAST_SCAN"},
            "monte_carlo_recent": _monte_carlo(recent) if heavy else {"status": "NOT_RUN_FAST_SCAN"},
        },
        "controls": {"status": "NOT_RUN"},
    }
    row["decision"] = classify(row)
    return row


def classify(row: dict[str, Any]) -> str:
    recent = row["non_overlap"]["recent_180d"]
    holdout = row["non_overlap"]["recent_120d"]
    stress = row["non_overlap"]["stress_180d_extra_20bps"]
    wf = row["non_overlap"]["walk_forward_recent"]
    mc = row["non_overlap"]["monte_carlo_recent"]
    controls = row["controls"]
    if recent["trades"] < 50:
        return "KILL_SAMPLE_LT_50"
    if recent["return_pct"] >= TARGET_RETURN_PCT:
        if (
            (recent["profit_factor"] or 0.0) >= 1.20
            and holdout["return_pct"] > 0
            and stress["return_pct"] > 0
            and wf["status"] == "PASS"
            and mc["status"] == "PASS"
            and controls["status"] == "PASS"
        ):
            return "TARGET_200_VALIDATION_READY_RESEARCH_ONLY"
        return "TARGET_200_RESEARCH_MORE_GATES_FAIL"
    if recent["return_pct"] > 0 and (recent["profit_factor"] or 0.0) >= 1.20:
        return "WATCHLIST_BELOW_200"
    return "KILL_NO_LONG_EDGE"


def add_heavy(frame: pd.DataFrame, row: dict[str, Any]) -> dict[str, Any]:
    candidate = {
        key: row[key]
        for key in ("symbol", "motif", "mechanism", "delay_bars", "exit_bars", "event_screen", "score")
    }
    out = evaluate(frame, candidate, str(row["exit_model"]), heavy=True)
    signal = signal_for(frame, out["motif"], int(out["delay_bars"]))
    trades = run_non_overlap_backtest(frame, signal, int(out["exit_bars"]), exit_model=str(out["exit_model"]))
    out["controls"] = controls_for_signal(frame, signal, int(out["exit_bars"]), _period_trades(trades, RECENT_DAYS), exit_model=str(out["exit_model"]))
    out["decision"] = classify(out)
    return out


def scan_symbol(symbol: str) -> dict[str, Any]:
    frame = frame_for(symbol)
    screened = screen(frame, symbol)
    rows = [evaluate(frame, candidate, exit_model) for candidate in screened for exit_model in EXIT_MODELS]
    rows = [row for row in rows if row["non_overlap"]["recent_180d"]["trades"] >= 8]
    rows.sort(
        key=lambda row: (
            row["non_overlap"]["recent_180d"]["return_pct"],
            row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    controlled = [add_heavy(frame, row) for row in rows[:4]]
    evaluated = controlled + rows[4:30]
    evaluated.sort(
        key=lambda row: (
            row["decision"] == "TARGET_200_VALIDATION_READY_RESEARCH_ONLY",
            row["decision"] == "TARGET_200_RESEARCH_MORE_GATES_FAIL",
            row["non_overlap"]["recent_180d"]["return_pct"],
        ),
        reverse=True,
    )
    return {
        "symbol": symbol,
        "data": {
            "rows": int(len(frame)),
            "spot_perp_ready_rows": int(frame["spot_perp_flow_ready"].sum()),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
        },
        "screened": screened,
        "evaluated": evaluated,
        "best": evaluated[0] if evaluated else None,
        "target_200_status": "HIT" if any(row["decision"] == "TARGET_200_VALIDATION_READY_RESEARCH_ONLY" for row in evaluated) else "NOT_HIT",
    }


def build_report(symbols: tuple[str, ...]) -> dict[str, Any]:
    rows = [scan_symbol(symbol) for symbol in symbols]
    return {
        "schema_version": "pure_long_spot_perp_target_search_v1",
        "report": "PURE_SPOT_PERP_LONG_TARGET_SEARCH_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target": {
            "side": "LONG_ONLY",
            "return_pct_unlevered_non_overlap": TARGET_RETURN_PCT,
            "recent_days": RECENT_DAYS,
            "symbols": list(symbols),
        },
        "symbols": rows,
        "summary": {
            row["symbol"]: {
                "target_200_status": row["target_200_status"],
                "best_decision": row["best"]["decision"] if row["best"] else "NO_CANDIDATE",
                "best_motif": row["best"]["motif"] if row["best"] else None,
                "best_return_pct": row["best"]["non_overlap"]["recent_180d"]["return_pct"] if row["best"] else 0.0,
                "best_trades": row["best"]["non_overlap"]["recent_180d"]["trades"] if row["best"] else 0,
                "best_pf": row["best"]["non_overlap"]["recent_180d"]["profit_factor"] if row["best"] else None,
                "best_stress_pct": row["best"]["non_overlap"]["stress_180d_extra_20bps"]["return_pct"] if row["best"] else 0.0,
            }
            for row in rows
        },
        "direction_check": {
            "verdict": "CONTINUE_WITH_CONSTRAINTS",
            "is_this_still_the_right_direction": "Yes",
            "reason": "Spot/perp flow divergence is materially new information rather than another OHLCV threshold family.",
            "stop_condition": "If all three symbols remain below 50% or fail controls, stop this branch and require liquidation/order-book data.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument("--save", default="analysis/reports/pure_long_spot_perp_target_search_report.json")
    args = parser.parse_args()
    symbols = tuple(item.strip().upper() for item in args.symbols.split(",") if item.strip())
    report = build_report(symbols)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for symbol, row in report["summary"].items():
        print(
            f"{symbol}: {row['target_200_status']} {row['best_decision']} "
            f"ret180={row['best_return_pct']:.2f}% trades={row['best_trades']} "
            f"pf={row['best_pf']} stress={row['best_stress_pct']:.2f}%"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
