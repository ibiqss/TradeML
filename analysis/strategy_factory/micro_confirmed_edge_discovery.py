# -*- coding: utf-8 -*-
"""Microstructure-confirmed retest of prior SOLUSDT 1h near-miss motifs.

This is a frozen follow-up library. It does not loosen failed patterns; it asks
whether large aggTrade flow turns prior near-misses into defensible mechanisms.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import (
    MIN_EVENTS_PER_30D,
    MIN_MFE_MAE,
    MIN_EVENTS,
    NULL_RUNS,
    HORIZON,
    Candidate,
    _json_safe,
    _events,
    build_frame,
    evaluate,
)


def candidates() -> list[Candidate]:
    out: list[Candidate] = []

    def add(name, side, actor, pressure, signal, trigger, trade, fn):
        out.append(Candidate(name, side, actor, pressure, signal, trigger, trade, fn))

    add(
        "compression_breakdown_large_sell_acceptance_short",
        "SHORT",
        "compressed longs and passive buyers",
        "low-volatility range breaks down while 50k+ sell flow is accepted",
        "atr_rank_240, range_expansion, low20_prev, agg_large_sell_quote_50k, large_delta_ratio_50k",
        "atr_rank<0.35, close<prior 20h low, range_expansion>1.2, large sell above p95 or large delta negative",
        "SHORT because the compression release is confirmed by aggressive sell acceptance",
        lambda f: (f.atr_rank_240 < 0.35)
        & (f.close < f.low20_prev)
        & (f.range / f.range.rolling(20, min_periods=5).mean() > 1.2)
        & ((f.agg_large_sell_quote_50k > f.large_sell_p95_240) | (f.large_delta_ratio_50k < -0.02))
        & (f.close_location <= 0.45),
    )
    add(
        "compression_breakout_large_buy_acceptance_long",
        "LONG",
        "compressed shorts and passive sellers",
        "low-volatility range breaks up while 50k+ buy flow is accepted",
        "atr_rank_240, range_expansion, high20_prev, agg_large_buy_quote_50k, large_delta_ratio_50k",
        "atr_rank<0.35, close>prior 20h high, range_expansion>1.2, large buy above p95 or large delta positive",
        "LONG because the compression release is confirmed by aggressive buy acceptance",
        lambda f: (f.atr_rank_240 < 0.35)
        & (f.close > f.high20_prev)
        & (f.range / f.range.rolling(20, min_periods=5).mean() > 1.2)
        & ((f.agg_large_buy_quote_50k > f.large_buy_p95_240) | (f.large_delta_ratio_50k > 0.02))
        & (f.close_location >= 0.55),
    )
    add(
        "prev_day_low_reclaim_large_sell_absorption_long",
        "LONG",
        "prior-day low breakdown sellers",
        "large sell pressure sweeps previous-day low but cannot hold below it",
        "prev_low, agg_large_sell_quote_50k, close_location, large_delta_ratio_50k",
        "low<previous day low, close>previous day low, sell flow elevated, strong close",
        "LONG after trapped sellers fail at a daily liquidity level",
        lambda f: (f.low < f.prev_low)
        & (f.close > f.prev_low)
        & (f.close_location >= 0.60)
        & ((f.agg_large_sell_quote_50k > f.large_sell_p95_240) | (f.large_delta_ratio_50k < -0.02)),
    )
    add(
        "prev_day_high_reject_large_buy_absorption_short",
        "SHORT",
        "prior-day high breakout buyers",
        "large buy pressure sweeps previous-day high but cannot hold above it",
        "prev_high, agg_large_buy_quote_50k, close_location, large_delta_ratio_50k",
        "high>previous day high, close<previous day high, buy flow elevated, weak close",
        "SHORT after trapped buyers fail at a daily liquidity level",
        lambda f: (f.high > f.prev_high)
        & (f.close < f.prev_high)
        & (f.close_location <= 0.40)
        & ((f.agg_large_buy_quote_50k > f.large_buy_p95_240) | (f.large_delta_ratio_50k > 0.02)),
    )
    add(
        "us_continuation_up_large_buy_confirmed_long",
        "LONG",
        "US-session shorts",
        "US open accepts above Asia range with large-buy participation",
        "asia_high, hour, ema55/ema200, agg_large_buy_quote_50k",
        "16-19 UTC close>Asia high, ema55>ema200, large buy flow positive",
        "LONG only when session continuation is confirmed by large buyers",
        lambda f: (f.hour >= 16)
        & (f.hour <= 19)
        & (f.close > f.asia_high)
        & (f.ema55 > f.ema200)
        & ((f.agg_large_buy_quote_50k > f.large_buy_p95_240) | (f.large_delta_ratio_50k > 0.02)),
    )
    add(
        "us_continuation_down_large_sell_confirmed_short",
        "SHORT",
        "US-session longs",
        "US open accepts below Asia range with large-sell participation",
        "asia_low, hour, ema55/ema200, agg_large_sell_quote_50k",
        "16-19 UTC close<Asia low, ema55<ema200, large sell flow negative",
        "SHORT only when session continuation is confirmed by large sellers",
        lambda f: (f.hour >= 16)
        & (f.hour <= 19)
        & (f.close < f.asia_low)
        & (f.ema55 < f.ema200)
        & ((f.agg_large_sell_quote_50k > f.large_sell_p95_240) | (f.large_delta_ratio_50k < -0.02)),
    )
    return out


def _add_session_levels(frame):
    out = frame.copy()
    out["hour"] = out.index.hour
    out["date"] = out.index.date
    out["session"] = np.select([out["hour"] < 8, out["hour"] < 16], ["Asia", "Europe"], default="US")
    asia = out[out["session"] == "Asia"].groupby("date").agg(asia_high=("high", "max"), asia_low=("low", "min"))
    out = out.join(asia, on="date")
    prev = out.groupby("date").agg(prev_high=("high", "max"), prev_low=("low", "min")).shift(1)
    return out.join(prev, on="date")


def build_report() -> dict[str, Any]:
    frame = _add_session_levels(build_frame())
    candidate_list = candidates()
    results = [evaluate(frame, candidate) for candidate in candidate_list]
    by_name = {candidate.name: candidate for candidate in candidate_list}
    passed = [r["name"] for r in results if r["decision"] == "DEVAM"]
    near = [
        r["name"]
        for r in results
        if r["decision"] == "KILL"
        and r["events"] >= MIN_EVENTS
        and r["null"]["passed"]
        and r["mfe_mae"]["ratio"] is not None
        and r["mfe_mae"]["ratio"] >= MIN_MFE_MAE
    ]
    diagnostic_backtests = {
        name: _diagnostic_backtest(frame, by_name[name])
        for name in [*passed, *near]
        if name in by_name
    }
    return {
        "schema_version": "micro_confirmed_edge_discovery_v1",
        "report": "SOL_1H_MICRO_CONFIRMED_EDGE_DISCOVERY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "microstructure_ready_ratio": float(frame["agg_trade_count"].notna().mean()),
        },
        "gates": {
            "min_events": MIN_EVENTS,
            "min_events_per_30d": MIN_EVENTS_PER_30D,
            "null_runs": NULL_RUNS,
            "mfe_mae_min": MIN_MFE_MAE,
        },
        "results": results,
        "diagnostic_backtests": diagnostic_backtests,
        "summary": {
            "passed": passed,
            "killed": [r["name"] for r in results if r["decision"] == "KILL"],
            "near_misses": near,
        },
    }


def _diagnostic_backtest(frame, candidate: Candidate) -> dict[str, Any]:
    signal = candidate.fn(frame)
    events = _events(frame, signal)
    direction = 1 if candidate.side == "LONG" else -1
    rows: list[dict[str, Any]] = []
    for loc in frame.index.get_indexer(events):
        if loc < 0 or loc + HORIZON >= len(frame):
            continue
        entry = float(frame["open"].iloc[loc + 1])
        atr = float(frame["atr14"].iloc[loc])
        if not np.isfinite(entry) or not np.isfinite(atr) or atr <= 0:
            continue
        stop = entry - direction * 1.5 * atr
        target = entry + direction * 3.0 * atr
        exit_price = float(frame["close"].iloc[loc + HORIZON])
        reason = "MAX_TIME"
        for j in range(loc + 1, loc + HORIZON + 1):
            high = float(frame["high"].iloc[j])
            low = float(frame["low"].iloc[j])
            if candidate.side == "LONG":
                stop_hit = low <= stop
                target_hit = high >= target
                if stop_hit:
                    exit_price = stop
                    reason = "SL"
                    break
                if target_hit:
                    exit_price = target
                    reason = "TP"
                    break
            else:
                stop_hit = high >= stop
                target_hit = low <= target
                if stop_hit:
                    exit_price = stop
                    reason = "SL"
                    break
                if target_hit:
                    exit_price = target
                    reason = "TP"
                    break
        pnl_bps = ((exit_price - entry) / entry) * 10000.0 * direction - 20.0
        rows.append({"timestamp": frame.index[loc].isoformat(), "pnl_bps": pnl_bps, "reason": reason})
    if not rows:
        return {"trades": 0}
    pnl = np.array([row["pnl_bps"] for row in rows], dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    equity = np.cumsum(pnl)
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    reasons: dict[str, int] = {}
    for row in rows:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    return {
        "contract": "entry_next_open_sl_1p5atr_tp_3atr_max16_fee_slip_20bps_conservative_sl_first",
        "trades": int(len(rows)),
        "total_pnl_bps": float(pnl.sum()),
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else None,
        "win_rate": float((pnl > 0).mean()),
        "avg_pnl_bps": float(pnl.mean()),
        "max_drawdown_bps": float(dd.max()) if len(dd) else 0.0,
        "exit_reasons": reasons,
        "fixed_horizon_exits": _fixed_horizon_diagnostics(frame, events, candidate.side),
    }


def _fixed_horizon_diagnostics(frame, events, side: str) -> dict[str, Any]:
    direction = 1 if side == "LONG" else -1
    entry = frame["open"].shift(-1)
    out: dict[str, Any] = {}
    for horizon in (4, 8, 12, 16, 24):
        exit_price = frame["close"].shift(-horizon)
        pnl = (((exit_price - entry) / entry) * 10000.0 * direction - 20.0).reindex(events).dropna().to_numpy()
        if len(pnl) == 0:
            out[str(horizon)] = {"trades": 0}
            continue
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gross_win = float(wins.sum()) if len(wins) else 0.0
        gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
        equity = np.cumsum(pnl)
        dd = np.maximum.accumulate(equity) - equity
        out[str(horizon)] = {
            "trades": int(len(pnl)),
            "total_pnl_bps": float(pnl.sum()),
            "avg_pnl_bps": float(pnl.mean()),
            "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else None,
            "win_rate": float((pnl > 0).mean()),
            "max_drawdown_bps": float(dd.max()) if len(dd) else 0.0,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/micro_confirmed_edge_discovery_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | passed={len(report['summary']['passed'])} "
        f"killed={len(report['summary']['killed'])} near_misses={len(report['summary']['near_misses'])}"
    )
    for r in report["results"]:
        print(
            f"{r['name']}: {r['decision']} | events={r['events']} | "
            f"per30={r['cadence']['events_per_30d']:.2f} | real={r['null']['real_mean_bps']:.2f} "
            f"p90={r['null']['p90']:.2f} | mfe/mae={r['mfe_mae']['ratio']} | "
            f"failed={','.join(r['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
