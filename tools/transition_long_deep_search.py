# -*- coding: utf-8 -*-
"""Predeclared causal mechanism search for a dedicated TRANSITION LONG sleeve.

This is intentionally separate from the frozen Sideways LONG parent.  It
searches a small, explicit set of transition mechanisms and then validates a
coverage-preserving shortlist with the canonical replay.  It never creates a
candidate, shadow bundle, live config, or order.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.regime_mechanism_search import (  # noqa: E402
    Hypothesis,
    _coarse_one,
    _full_spec,
    _load_frames,
    _state_entry,
)
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
EXITS = (24, 48, 72, 96, 120)


def _hypotheses() -> list[Hypothesis]:
    """Return causal families; all thresholds are fixed before replay."""

    out: list[Hypothesis] = []

    for ret3 in (0.004, 0.008):
        params = {"return3_floor": ret3, "range_ratio_floor": 1.0, "close_location": 0.60}
        out.append(Hypothesis(
            "transition_impulse_followthrough_long", "LONG", "TRANSITION",
            "A positive transition impulse is accepted with expanding range and a strong close; enter only once per state.",
            params,
            lambda f, p=params: _state_entry(
                (f.close.pct_change(3) >= p["return3_floor"])
                & ((f.range / f.range20_mean) >= p["range_ratio_floor"])
                & (f.close_location >= p["close_location"])
                & (f.flow_delta >= 0.0)
                & (f.peer_basket_return_24 >= 0.0),
                cooldown_bars=24,
            ),
        ))

    for level in (24, 48):
        params = {"lookback": float(level), "close_location": 0.60, "return6_floor": 0.0}
        out.append(Hypothesis(
            "transition_breakout_retest_long", "LONG", "TRANSITION",
            "A prior upper-range break is retested and reclaimed on a closed candle with constructive flow.",
            params,
            lambda f, p=params: (
                (f.close.shift(1) > f["high"].shift(1).rolling(int(p["lookback"]), min_periods=int(p["lookback"])).max().shift(1))
                & (f.low <= f["high"].shift(1).rolling(int(p["lookback"]), min_periods=int(p["lookback"])).max().shift(1))
                & (f.close > f["high"].shift(1).rolling(int(p["lookback"]), min_periods=int(p["lookback"])).max().shift(1))
                & (f.close_location >= p["close_location"])
                & (f.close.pct_change(6) >= p["return6_floor"])
                & (f.flow_delta >= 0.0)
            ),
        ))

    for compression in (0.80, 0.95):
        params = {"compression_max": compression, "range_ratio_floor": 1.10, "close_location": 0.60}
        out.append(Hypothesis(
            "transition_compression_expansion_long", "LONG", "TRANSITION",
            "A compressed balance expands upward and closes above the prior 24h range with positive participation.",
            params,
            lambda f, p=params: (
                (f.compression_ratio96.shift(1) <= p["compression_max"])
                & (f.range / f.range20_mean >= p["range_ratio_floor"])
                & (f.close > f["high"].shift(1).rolling(24, min_periods=24).max().shift(1))
                & (f.close_location >= p["close_location"])
                & (f.flow_delta >= 0.0)
                & (f.taker_buy_ratio >= 0.50)
            ),
        ))

    for gap in (0.0, 0.002):
        params = {"ema_gap_floor": gap, "close_location": 0.58, "return12_floor": 0.0}
        out.append(Hypothesis(
            "transition_ema_reclaim_acceleration_long", "LONG", "TRANSITION",
            "EMA12 reclaims EMA24 while the medium trend accelerates and the candle holds its upper half.",
            params,
            lambda f, p=params: (
                (f.ema12 > f.ema24)
                & (f.ema12.shift(1) <= f.ema24.shift(1))
                & (f.ema24 > f.ema24.shift(3))
                & (f.ema12 / f.ema24 - 1.0 >= p["ema_gap_floor"])
                & (f.close > f.ema12)
                & (f.close_location >= p["close_location"])
                & (f.return24 >= p["return12_floor"])
                & (f.flow_delta >= 0.0)
            ),
        ))

    for rs in (0.0, 0.002):
        params = {"relative_strength_floor": rs, "peer_floor": 0.0, "atr_slope_floor": 0.0}
        out.append(Hypothesis(
            "transition_breadth_leader_expansion_long", "LONG", "TRANSITION",
            "A peer-supported leader expands while its relative strength and volatility participation improve.",
            params,
            lambda f, p=params: (
                (f.relative_strength_24 >= p["relative_strength_floor"])
                & (f.relative_strength_24 > f.relative_strength_24.shift(1))
                & (f.peer_basket_return_24 >= p["peer_floor"])
                & (f.atr_rank_240 > f.atr_rank_240.shift(6) + p["atr_slope_floor"])
                & (f.close > f.ema12)
                & (f.close_location >= 0.55)
                & (f.flow_delta >= 0.0)
            ),
        ))

    for flow in (0.0, 0.02):
        params = {"oi_rise_floor": 0.01, "flow_floor": flow, "return6_floor": 0.0}
        out.append(Hypothesis(
            "transition_oi_flow_reacceleration_long", "LONG", "TRANSITION",
            "Price re-accelerates with rising OI and positive taker flow, distinguishing sponsored continuation from a dead bounce.",
            params,
            lambda f, p=params: (
                (f.oi_pct_6 >= p["oi_rise_floor"])
                & (f.flow_delta >= p["flow_floor"])
                & (f.close > f.ema24)
                & (f.close.pct_change(6) >= p["return6_floor"])
                & (f.close_location >= 0.55)
            ),
        ))

    for loc in (0.55, 0.65):
        params = {"close_location": loc, "return6_floor": 0.0, "flow_floor": 0.0}
        out.append(Hypothesis(
            "transition_midrange_acceptance_long", "LONG", "TRANSITION",
            "Price crosses and accepts the prior 48h midpoint, then holds constructive flow and short-term momentum.",
            params,
            lambda f, p=params: (
                (f.close.shift(1) <= f.mid48_prev.shift(1))
                & (f.close > f.mid48_prev)
                & (f.close_location >= p["close_location"])
                & (f.close.pct_change(6) >= p["return6_floor"])
                & (f.flow_delta >= p["flow_floor"])
                & (f.peer_basket_return_24 >= 0.0)
            ),
        ))

    for body in (0.55, 0.70):
        params = {"body_floor": body, "rvol_floor": 1.0, "close_location": 0.65}
        out.append(Hypothesis(
            "transition_body_volume_acceptance_long", "LONG", "TRANSITION",
            "A wide positive body with abnormal volume is accepted above the local range rather than immediately faded.",
            params,
            lambda f, p=params: (
                (f.close > f.open)
                & ((f.close - f.open).abs() >= p["body_floor"] * f.range)
                & (f.rvol20 >= p["rvol_floor"])
                & (f.close_location >= p["close_location"])
                & (f.close > f.high20_prev)
                & (f.flow_delta >= 0.0)
                & (f.taker_buy_ratio >= 0.52)
            ),
        ))

    # Sequence mechanisms: the transition state is often a hand-off rather
    # than a single informative candle.  These definitions require a closed
    # predecessor and a closed confirmation candle, so they remain causal.
    def lower_sweep_then_break(f: pd.DataFrame) -> pd.Series:
        swept = (f.low.shift(1) < f.low48_prev.shift(1)) & (f.close.shift(1) > f.low48_prev.shift(1))
        return swept & (f.close > f.high.shift(1)) & (f.close_location >= 0.55) & (f.flow_delta >= 0.0)

    out.append(Hypothesis(
        "transition_lower_sweep_then_break_long", "LONG", "TRANSITION",
        "A lower-range failed auction is followed by a closed-candle break of the sweep bar high.",
        {"sweep_lookback": 48.0, "close_location": 0.55}, lower_sweep_then_break,
    ))

    def aggressive_sell_failure_reclaim(f: pd.DataFrame) -> pd.Series:
        attack = (f.agg_large_sell_quote_10k.shift(1) > f.sell_p90_10k_240.shift(1)) & (f.large_delta_ratio_10k.shift(1) <= -0.03)
        reclaim = (f.close > f.low48_prev) & (f.close > f.close.shift(1))
        return attack & reclaim & (f.close_location >= 0.60) & (f.flow_delta >= 0.0)

    out.append(Hypothesis(
        "transition_aggressive_sell_failure_long", "LONG", "TRANSITION",
        "Aggressive selling fails to extend below balance; the next closed candle reclaims with constructive flow.",
        {"sell_quantile": 0.90, "large_delta_max": -0.03, "close_location": 0.60}, aggressive_sell_failure_reclaim,
    ))

    def flush_reclaim_ema_break(f: pd.DataFrame) -> pd.Series:
        flush = (f.shock_ratio.shift(1) >= 1.20) & (f.low.shift(1) < f.low20_prev.shift(1)) & (f.close.shift(1) > f.low20_prev.shift(1))
        return flush & (f.close > f.ema12) & (f.close > f.high.shift(1)) & (f.flow_delta >= 0.0)

    out.append(Hypothesis(
        "transition_flush_reclaim_ema_break_long", "LONG", "TRANSITION",
        "A volatility flush is rejected, then price reclaims EMA12 and breaks the rejection candle high.",
        {"shock_ratio_min": 1.20, "close_location": 0.55}, flush_reclaim_ema_break,
    ))

    def negative_funding_squeeze(f: pd.DataFrame) -> pd.Series:
        crowd = (f.funding_z_48.shift(1) <= -0.50) & (f.return24.shift(1) <= -0.004)
        return crowd & (f.close > f.ema12) & (f.close_location >= 0.55) & (f.flow_delta >= 0.0)

    out.append(Hypothesis(
        "transition_negative_funding_squeeze_long", "LONG", "TRANSITION",
        "A crowded negative-funding downswing is reclaimed through EMA12 with positive participation.",
        {"funding_z_max": -0.50, "prior_return24_max": -0.004}, negative_funding_squeeze,
    ))

    def oi_flush_reclaim(f: pd.DataFrame) -> pd.Series:
        flush = (f.oi_pct_6.shift(1) <= -0.01) & (f.low.shift(1) < f.low48_prev.shift(1)) & (f.close.shift(1) > f.low48_prev.shift(1))
        return flush & (f.close > f.high.shift(1)) & (f.close_location >= 0.55) & (f.flow_delta >= 0.0)

    out.append(Hypothesis(
        "transition_oi_flush_reclaim_long", "LONG", "TRANSITION",
        "Open interest contracts during a lower sweep; the next bar confirms reclaim and follow-through.",
        {"oi_drop6_max": -0.01, "close_location": 0.55}, oi_flush_reclaim,
    ))

    def ema_two_close_reclaim(f: pd.DataFrame) -> pd.Series:
        failed = (f.high.shift(1) >= f.ema24.shift(1)) & (f.close.shift(1) < f.ema24.shift(1))
        return failed & (f.close > f.ema24) & (f.close > f.high.shift(1)) & (f.close_location >= 0.55) & (f.flow_delta >= 0.0)

    out.append(Hypothesis(
        "transition_ema_two_close_reclaim_long", "LONG", "TRANSITION",
        "EMA24 retest fails once, then two consecutive closes accept back above it with positive flow.",
        {"ema": 24.0, "close_location": 0.55}, ema_two_close_reclaim,
    ))

    def relative_lag_flip(f: pd.DataFrame) -> pd.Series:
        return (
            (f.relative_strength_24.shift(1) <= -0.003)
            & (f.relative_strength_24 >= 0.0)
            & (f.return24 >= 0.0)
            & (f.close > f.ema12)
            & (f.close_location >= 0.55)
            & (f.flow_delta >= 0.0)
        )

    out.append(Hypothesis(
        "transition_relative_lag_flip_long", "LONG", "TRANSITION",
        "A lagging coin flips to positive relative strength while recovering above EMA12 and retaining breadth support.",
        {"relative_strength_prev_max": -0.003, "relative_strength_now_min": 0.0}, relative_lag_flip,
    ))

    def breadth_acceptance_retest(f: pd.DataFrame) -> pd.Series:
        return (
            (f.peer_basket_return_24 >= 0.003)
            & (f.peer_basket_return_24 > f.peer_basket_return_24.shift(1))
            & (f.relative_strength_24 >= 0.0)
            & (f.close > f.high20_prev)
            & (f.close_location >= 0.60)
            & (f.flow_delta >= 0.0)
        )

    out.append(Hypothesis(
        "transition_breadth_acceptance_retest_long", "LONG", "TRANSITION",
        "The peer basket accelerates upward as the coin accepts above its local high with positive flow.",
        {"peer_return24_min": 0.003, "close_location": 0.60}, breadth_acceptance_retest,
    ))

    def large_buy_acceptance(f: pd.DataFrame) -> pd.Series:
        return (
            (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
            & (f.close > f.high20_prev)
            & (f.range / f.range20_mean >= 1.05)
            & (f.taker_buy_ratio >= 0.52)
            & (f.close_location >= 0.60)
            & (f.peer_basket_return_24 >= 0.0)
        )

    out.append(Hypothesis(
        "transition_large_buy_acceptance_long", "LONG", "TRANSITION",
        "Large buying is accepted above a local high with range expansion, not merely a one-candle wick.",
        {"large_buy_quantile": 0.95, "range_ratio_min": 1.05, "close_location": 0.60}, large_buy_acceptance,
    ))

    def atr_recovery_leader(f: pd.DataFrame) -> pd.Series:
        return (
            (f.atr_rank_240.shift(6) <= 0.65)
            & (f.atr_rank_240 > f.atr_rank_240.shift(6))
            & (f.relative_strength_24 > 0.0)
            & (f.peer_basket_return_24 >= 0.0)
            & (f.close > f.ema24)
            & (f.close_location >= 0.55)
            & (f.flow_delta >= 0.0)
        )

    out.append(Hypothesis(
        "transition_atr_recovery_leader_long", "LONG", "TRANSITION",
        "Volatility participation recovers from a subdued state while a relative leader holds above EMA24.",
        {"atr_rank_prev_max": 0.65, "close_location": 0.55}, atr_recovery_leader,
    ))

    return out


def _scope_frames(scope_days: int) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table
    return frames, scope_start, scope_end


def run(scope_days: int, save_path: str | Path) -> dict:
    frames, scope_start, scope_end = _scope_frames(scope_days)
    hypotheses = _hypotheses()
    exits = {f"fixed_{bars}": ExitSpec(f"fixed_{bars}", bars) for bars in EXITS}
    coarse: list[dict] = []
    holdout_days = max(1, int(round(scope_days * 0.30)))
    for hypothesis in hypotheses:
        for exit_spec in exits.values():
            coarse.append(_coarse_one(hypothesis, exit_spec, frames, scope_start, holdout_days=holdout_days))

    # Keep all coarse rows for audit.  Full replay is limited to a predeclared
    # coverage shortlist so a large result cannot be manufactured by looking at
    # one hand-picked symbol or a single horizon.
    full_shortlist = sorted(
        coarse,
        key=lambda row: (
            int(row.get("full", {}).get("trade_count", 0) or 0),
            float(row.get("coverage", {}).get("symbols_with_events", 0) or 0),
            str(row.get("exit", {}).get("name", "")),
        ),
        reverse=True,
    )[:20]
    by_id = {item.hypothesis_id: item for item in hypotheses}
    full_validation: list[dict] = []
    for item in full_shortlist:
        hypothesis = by_id[item["hypothesis_id"]]
        exit_spec = ExitSpec(**item["exit"])
        signals = {}
        for symbol, frame in frames.items():
            signals[symbol] = hypothesis.signal_fn(frame).fillna(False).astype(bool) & (frame.index >= scope_start)
        result = evaluate_experiment(
            frames,
            signals,
            _full_spec(hypothesis, exit_spec, SYMBOLS, frames, holdout_days=holdout_days),
        )
        result["mechanism_research"] = {
            "family": hypothesis.family,
            "mechanism": hypothesis.mechanism,
            "params": hypothesis.params,
            "regime": "TRANSITION",
            "selection": "predeclared coverage-first shortlist; no PnL selection",
        }
        full_validation.append(result)

    report = {
        "schema_version": "transition_long_deep_search_v1",
        "report": "TRANSITION_LONG_DEEP_MECHANISM_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "regime": "TRANSITION",
            "recent_days": 120,
            "holdout_days": holdout_days,
        },
        "mechanism_families": sorted({h.family for h in hypotheses}),
        "search_policy": {
            "family_count": len({h.family for h in hypotheses}),
            "coarse_rows": len(coarse),
            "full_shortlist_size": len(full_shortlist),
            "exit_grid": list(EXITS),
            "selection": "all coarse rows retained; full validation shortlist chosen by coverage and trade count only",
            "data_contract": "closed-candle 1h OHLCV + aggregate flow + historical OI/funding where available",
        },
        "coarse_all": coarse,
        "full_validation": full_validation,
        "interpretation": "Research-only. A high full-sample return is not a Transition alpha claim until recent, holdout, stress, timing, WF and MC all pass.",
    }
    save_report(report, save_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_long_deep_search_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(60, int(args.scope_days)), args.save)
    rows = report["full_validation"]
    rows.sort(key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e99), reverse=True)
    for result in rows[:20]:
        meta = result.get("mechanism_research", {})
        pooled = result.get("pooled", {})
        print(
            meta.get("family"),
            meta.get("params"),
            result.get("spec", {}).get("exit_spec", {}).get("name"),
            "status=", result.get("status"),
            "full=", pooled.get("full", {}).get("trade_count"), round(float(pooled.get("full", {}).get("net_return_bps") or 0.0), 1),
            "recent=", round(float(pooled.get("recent_120d", {}).get("net_return_bps") or 0.0), 1),
            "holdout=", round(float(pooled.get("holdout", {}).get("net_return_bps") or 0.0), 1),
            "stress=", round(float(pooled.get("stress", {}).get("net_return_bps") or 0.0), 1),
        )
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
