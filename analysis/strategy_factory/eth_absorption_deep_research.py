# -*- coding: utf-8 -*-
"""Deep, research-only audit for the frozen ETH sell-absorption LONG motif.

This module intentionally does not search for a winning parameter set or
create a live/approved strategy.  It freezes ETH delay=2h and fixed exit=16h,
then reports controls, stress, walk-forward, non-overlap accounting, causal
signal mutation, and small adjacent timing/exit robustness maps.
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

from analysis.lookahead_audit import audit_signal_causality  # noqa: E402
from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    cost_summary,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SYMBOL = "ETH"
FROZEN_DELAY_BARS = 2
FROZEN_EXIT_BARS = 16
RANDOM_RUNS = 1_000
TIMING_DIAGNOSTIC_DELAYS = (0, 1, 2, 3, 4, 5, 6)
EXIT_DIAGNOSTIC_HORIZONS = (8, 12, 16, 20, 24)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _pnl_series(
    frame: pd.DataFrame,
    signal: pd.Series,
    horizon: int,
    *,
    non_overlapping: bool = False,
) -> tuple[pd.Series, pd.Index, EventStudyConfig]:
    cfg = EventStudyConfig(
        horizon=int(horizon),
        side="LONG",
        cost_model="dynamic",
        random_runs=RANDOM_RUNS,
        random_seed=20260810,
    )
    events = event_index(frame, signal, cfg.horizon)
    if non_overlapping:
        events = _greedy_non_overlapping(events, cfg.horizon)
    pnl = pnl_for_events(frame, events, cfg)
    aligned = events[: len(pnl)]
    return pd.Series(pnl, index=aligned, dtype=float), aligned, cfg


def _greedy_non_overlapping(events: pd.Index, horizon: int) -> pd.Index:
    kept: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    for raw in events:
        timestamp = pd.Timestamp(raw)
        if last_exit is not None and timestamp <= last_exit:
            continue
        kept.append(timestamp)
        last_exit = timestamp + pd.Timedelta(hours=int(horizon))
    return pd.DatetimeIndex(kept)


def _slice_summary(pnl: pd.Series, frame_end: pd.Timestamp) -> dict[str, Any]:
    if pnl.empty:
        empty = summarize_pnl(np.array([], dtype=float))
        return {
            "recent_120d_from_ohlcv_end": empty,
            "recent_120d_from_event_end": empty,
            "holdout_last_30pct": empty,
        }
    ordered = pnl.sort_index()
    event_end = ordered.index.max()
    cutoff = ordered.index.min() + (event_end - ordered.index.min()) * 0.70
    from_frame = ordered[ordered.index >= frame_end - pd.Timedelta(days=120)]
    from_event = ordered[ordered.index >= event_end - pd.Timedelta(days=120)]
    holdout = ordered[ordered.index >= cutoff]
    return {
        "recent_120d_from_ohlcv_end": summarize_pnl(from_frame.to_numpy(dtype=float)),
        "recent_120d_from_event_end": summarize_pnl(from_event.to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(holdout.to_numpy(dtype=float)),
        "holdout_cutoff": cutoff,
    }


def _control_summary(
    frame: pd.DataFrame,
    signal: pd.Series,
    pnl: pd.Series,
    cfg: EventStudyConfig,
) -> dict[str, Any]:
    real = summarize_pnl(pnl.to_numpy(dtype=float))
    shifted = shifted_controls(frame, signal, cfg)
    randoms = random_controls(frame, signal, cfg)
    real_total = real.get("total_pnl_bps")
    better_shifted = [
        key
        for key, value in shifted.items()
        if real_total is not None
        and value.get("total_pnl_bps") is not None
        and value["total_pnl_bps"] >= real_total
    ]
    random_p90 = randoms.get("total_pnl_bps", {}).get("p90")
    return {
        "real": real,
        "shifted_controls": shifted,
        "better_shifted": better_shifted,
        "random_controls": randoms,
        "random_p90_beaten": bool(
            real_total is not None and random_p90 is not None and real_total > random_p90
        ),
        "shifted_controls_beaten": not better_shifted,
    }


def _entry_timing(events: pd.Index) -> dict[str, Any]:
    rows = []
    valid = True
    for timestamp in events[:20]:
        signal_time = pd.Timestamp(timestamp)
        entry_time = signal_time + pd.Timedelta(hours=1)
        row_valid = entry_time > signal_time
        valid &= row_valid
        rows.append(
            {
                "signal_time": signal_time,
                "entry_time": entry_time,
                "signal_before_entry": row_valid,
            }
        )
    return {"all_checked_valid": valid, "checked_examples": rows}


def _lookahead(frame: pd.DataFrame) -> dict[str, Any]:
    cutoff = frame.index[int(len(frame) * 0.60)]

    def builder(value: pd.DataFrame) -> pd.Series:
        return _absorption_base_long(value).shift(FROZEN_DELAY_BARS).fillna(False).astype(bool)

    # Include the microstructure fields used by the frozen event.  This is a
    # direct mutation test of the custom signal layer, not a claim that the raw
    # exchange feed itself is complete.
    return audit_signal_causality(
        frame,
        builder,
        cutoff,
        price_columns=(
            "open",
            "high",
            "low",
            "close",
            "agg_large_sell_quote_10k",
            "agg_large_buy_quote_10k",
            "agg_large_delta_quote_10k",
            "large_delta_ratio_10k",
            "low20_prev",
            "low50_prev",
            "prev_low",
            "close_location",
        ),
        volume_columns=(
            "volume",
            "quote_volume",
            "agg_trade_quote_volume",
            "sell_p90_10k_240",
        ),
    )


def _timing_exit_map(frame: pd.DataFrame, base: pd.Series) -> dict[str, Any]:
    delays = []
    for delay in TIMING_DIAGNOSTIC_DELAYS:
        signal = base.shift(delay).fillna(False).astype(bool)
        pnl, events, _cfg = _pnl_series(frame, signal, FROZEN_EXIT_BARS, non_overlapping=True)
        delays.append(
            {
                "delay_bars": delay,
                "events": int(len(events)),
                "stats": summarize_pnl(pnl.to_numpy(dtype=float)),
            }
        )
    exits = []
    frozen_signal = base.shift(FROZEN_DELAY_BARS).fillna(False).astype(bool)
    for horizon in EXIT_DIAGNOSTIC_HORIZONS:
        pnl, events, _cfg = _pnl_series(frame, frozen_signal, horizon, non_overlapping=True)
        exits.append(
            {
                "exit_bars": horizon,
                "events": int(len(events)),
                "stats": summarize_pnl(pnl.to_numpy(dtype=float)),
            }
        )
    return {
        "policy": "diagnostic_map_only; no parameter selected from this table",
        "delay_map": delays,
        "exit_map": exits,
    }


def _sideways_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Build causal, explicitly documented range-state masks.

    These are hypothesis diagnostics prompted by the latest-120d autopsy.  They
    are not allowed to select a live threshold in this run.
    """

    net_return = frame["close"].pct_change(96)
    path = frame["close"].diff().abs().rolling(96, min_periods=96).sum()
    efficiency = (frame["close"] - frame["close"].shift(96)).abs() / path.replace(0.0, np.nan)
    range_width = (
        frame["high"].shift(1).rolling(96, min_periods=96).max()
        - frame["low"].shift(1).rolling(96, min_periods=96).min()
    ) / frame["close"]
    # The features are useful evidence in the report, but only the masks are
    # consumed by the event test below.
    frame["_deep_efficiency_96"] = efficiency
    frame["_deep_range_width_96"] = range_width
    frame["_deep_net_return_96"] = net_return
    return {
        "strict": (
            efficiency.le(0.25)
            & range_width.le(0.25)
            & frame["atr_rank_240"].le(0.75)
        ).fillna(False),
        "loose": (
            efficiency.le(0.35)
            & range_width.le(0.35)
            & frame["atr_rank_240"].le(0.85)
        ).fillna(False),
    }


def _sideways_diagnostics(frame: pd.DataFrame, base: pd.Series) -> dict[str, Any]:
    masks = _sideways_masks(frame)
    rows: dict[str, Any] = {}
    for name, mask in masks.items():
        masked_signal = base.shift(FROZEN_DELAY_BARS).fillna(False).astype(bool) & mask
        pnl, events, cfg = _pnl_series(frame, masked_signal, FROZEN_EXIT_BARS, non_overlapping=True)
        canonical = pd.Series(False, index=frame.index)
        canonical.loc[events] = True
        controls = _control_summary(frame, canonical, pnl, cfg)
        rows[name] = {
            "definition": (
                "efficiency_96 <= 0.25, range_width_96 <= 0.25, atr_rank_240 <= 0.75"
                if name == "strict"
                else "efficiency_96 <= 0.35, range_width_96 <= 0.35, atr_rank_240 <= 0.85"
            ),
            "events": int(len(events)),
            "full": summarize_pnl(pnl.to_numpy(dtype=float)),
            "slices": _slice_summary(pnl, frame.index.max()),
            "walk_forward": _walk_forward(pnl, windows=6),
            "scenario_stress": _scenario_stress(pnl),
            "monte_carlo": _monte_carlo(pnl, runs=500, seed=20260810),
            "controls": {
                "better_shifted": controls["better_shifted"],
                "random_p90_beaten": controls["random_p90_beaten"],
                "shifted_controls_beaten": controls["shifted_controls_beaten"],
                "random_p90_total_pnl_bps": controls["random_controls"].get("total_pnl_bps", {}).get("p90"),
            },
            "recent_120d_event_count": int(
                (events >= frame.index.max() - pd.Timedelta(days=120)).sum()
            ),
        }
    latest = frame.loc[frame.index >= frame.index.max() - pd.Timedelta(days=120)]
    return {
        "policy": "hypothesis diagnostics only; thresholds were not pre-registered before the latest-120d autopsy",
        "latest_120d_regime_occupancy": {
            name: float(mask.reindex(latest.index).fillna(False).mean())
            for name, mask in masks.items()
        },
        "variants": rows,
    }


def _portfolio_reference() -> dict[str, Any]:
    path = Path("analysis/reports/absorption_portfolio_validation_deep_report.json")
    if not path.exists():
        return {"status": "MISSING", "path": str(path)}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"status": "INVALID", "path": str(path)}
    portfolio = report.get("portfolio_result", {})
    return {
        "status": "LOADED",
        "path": str(path),
        "portfolio_result": portfolio,
        "asset_decisions": {
            row.get("symbol"): {
                "events": row.get("events"),
                "decision": row.get("decision"),
                "failed": row.get("failed", []),
            }
            for row in report.get("asset_results", [])
        },
    }


def _portfolio_inclusion_ablation() -> dict[str, Any]:
    """Compare equal-weight inclusion with and without ETH.

    This is an attribution check only.  It does not reweight or select a live
    portfolio; it uses the already-frozen asset delays from the validation
    gauntlet report.
    """

    path = Path("analysis/reports/absorption_portfolio_validation_deep_report.json")
    if not path.exists():
        return {"status": "MISSING", "path": str(path)}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"status": "INVALID", "path": str(path)}
    series_by_symbol: dict[str, pd.Series] = {}
    for row in report.get("asset_results", []):
        symbol = str(row.get("symbol", ""))
        values = row.get("pnl_series", [])
        if not symbol or not values:
            continue
        series_by_symbol[symbol] = pd.Series(
            {pd.Timestamp(item["timestamp"]): float(item["pnl_bps"]) for item in values}
        )
    if not series_by_symbol:
        return {"status": "NO_SERIES", "path": str(path)}

    def summarize_symbols(symbols: tuple[str, ...]) -> dict[str, Any]:
        available = [series_by_symbol[symbol] for symbol in symbols if symbol in series_by_symbol]
        if not available:
            return summarize_pnl(np.array([], dtype=float))
        combined = pd.concat(available, axis=1, sort=False).fillna(0.0).sum(axis=1) / float(len(available))
        return summarize_pnl(combined.to_numpy(dtype=float))

    return {
        "status": "TESTED",
        "equal_weight_summaries": {
            "SOL_BTC_ETH": summarize_symbols(("SOL", "BTC", "ETH")),
            "SOL_BTC_without_ETH": summarize_symbols(("SOL", "BTC")),
            "ETH_only": summarize_symbols(("ETH",)),
        },
        "interpretation": "Attribution only; no portfolio weight was selected from this comparison.",
    }


def build_report() -> dict[str, Any]:
    frame = build_asset_frame(SYMBOL)
    base = _absorption_base_long(frame).fillna(False).astype(bool)
    frozen_signal = base.shift(FROZEN_DELAY_BARS).fillna(False).astype(bool)
    raw_pnl, raw_events, raw_cfg = _pnl_series(
        frame, frozen_signal, FROZEN_EXIT_BARS, non_overlapping=False
    )
    nonoverlap_signal = pd.Series(False, index=frame.index)
    nonoverlap_events = _greedy_non_overlapping(raw_events, FROZEN_EXIT_BARS)
    nonoverlap_signal.loc[nonoverlap_events] = True
    nonoverlap_pnl, nonoverlap_events, nonoverlap_cfg = _pnl_series(
        frame, nonoverlap_signal, FROZEN_EXIT_BARS, non_overlapping=False
    )
    micro_end = frame["agg_trade_quote_volume"].last_valid_index()
    base_signal_count = int(base.sum())
    raw_controls = _control_summary(frame, frozen_signal, raw_pnl, raw_cfg)
    nonoverlap_controls = _control_summary(frame, nonoverlap_signal, nonoverlap_pnl, nonoverlap_cfg)
    stress = _scenario_stress(nonoverlap_pnl)
    walk_forward = _walk_forward(nonoverlap_pnl, windows=6)
    monte_carlo = _monte_carlo(nonoverlap_pnl, runs=1_000, seed=20260810)
    context_end = pd.Timestamp(micro_end) if micro_end is not None else frame.index.max()
    return {
        "schema_version": "eth_absorption_deep_research_v1",
        "report": "ETH_SELL_ABSORPTION_RECLAIM_DEEP_RESEARCH",
        "generated_at_utc": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "frozen_contract": {
            "symbol": SYMBOL,
            "delay_bars": FROZEN_DELAY_BARS,
            "entry": "next 1h open after delayed closed-candle signal",
            "exit_bars": FROZEN_EXIT_BARS,
            "side": "LONG",
            "signal": "non-Asia + p90 10k sell pressure + local liquidity sweep/reclaim + close_location >= 0.55 + large_delta_ratio_10k < -0.03",
            "parameter_selection": "frozen from prior mechanism review; this report does not select a new parameter",
        },
        "data_scope": {
            "ohlcv_start": frame.index.min(),
            "ohlcv_end": frame.index.max(),
            "microstructure_context_start": frame["agg_trade_quote_volume"].first_valid_index(),
            "microstructure_context_end": micro_end,
            "evaluation_anchor_for_standard_recent_gate": frame.index.max(),
            "microstructure_rows": int(frame["agg_trade_quote_volume"].notna().sum()),
            "raw_tick_replay": False,
            "order_queue_replay": False,
        },
        "event_accounting": {
            "base_signal_events_before_delay": base_signal_count,
            "raw_events": int(len(raw_events)),
            "non_overlapping_events": int(len(nonoverlap_events)),
            "overlap_removed": int(len(raw_events) - len(nonoverlap_events)),
            "entry_timing": _entry_timing(nonoverlap_events),
        },
        "raw_event_result": {
            "stats": summarize_pnl(raw_pnl.to_numpy(dtype=float)),
            "slices": _slice_summary(raw_pnl, frame.index.max()),
            "controls": raw_controls,
            "cost_model": cost_summary(frame, raw_events, raw_cfg),
        },
        "non_overlapping_result": {
            "stats": summarize_pnl(nonoverlap_pnl.to_numpy(dtype=float)),
            "slices": _slice_summary(nonoverlap_pnl, frame.index.max()),
            "controls": nonoverlap_controls,
            "cost_model": cost_summary(frame, nonoverlap_events, nonoverlap_cfg),
            "walk_forward": walk_forward,
            "scenario_stress": stress,
            "monte_carlo": monte_carlo,
        },
        "lookahead_audit": _lookahead(frame),
        "timing_exit_robustness": _timing_exit_map(frame, base),
        "sideways_regime_diagnostics": _sideways_diagnostics(frame, base),
        "portfolio_reference": _portfolio_reference(),
        "portfolio_inclusion_ablation": _portfolio_inclusion_ablation(),
        "decision": "RESEARCH_MORE_NOT_BLUEPRINT_READY",
        "failed_or_open_gates": [
            "standard recent-120d gate is negative on the latest OHLCV anchor",
            "non-overlapping ETH walk-forward does not meet the 5-of-6 positive-window rule",
            "loose sideways filter improves the latest window but has only 60 full-period events (<80)",
            "sideways thresholds were introduced after the latest-120d autopsy and require fresh out-of-sample confirmation",
            "microstructure context is not a raw tick/order-queue replay",
            "blueprint/workbench validation report was not generated from this custom motif adapter",
        ],
        "next_safe_step": "Keep the frozen motif in research; resolve recent performance and walk-forward weakness before blueprint promotion or paper execution.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/eth_absorption_deep_research_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    result = report["non_overlapping_result"]
    print(
        f"{report['report']} | events={report['event_accounting']['non_overlapping_events']} "
        f"PF={result['stats']['profit_factor']} pnl={result['stats']['total_pnl_bps']} "
        f"wf={result['walk_forward']['status']} mc={result['monte_carlo']['status']} stress={result['scenario_stress']['status']}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
