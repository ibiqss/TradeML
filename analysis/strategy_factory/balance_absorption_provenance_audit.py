# -*- coding: utf-8 -*-
"""One-shot provenance/parity audit for the frozen balance absorption lab.

This audit intentionally does not search or tune.  It reconstructs the event
formula and accounting from the source frames, then compares those results to
the edge-life report.  A clean audit is a kill confirmation, not a strategy
pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.balance_absorption_edge_life_lab import (
    INDEPENDENCE_BARS,
    PRIMARY_FIXED_HORIZON,
    SYMBOLS,
    TIMEFRAME,
    _control_signal,
)
from analysis.strategy_factory.liquidity_reversal_edge_lab import prepare_frame
from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = ROOT / "analysis" / "reports" / "balance_absorption_edge_life_1h_730d_v1.json"


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _manual_frozen_setup(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Reconstruct the registered setup without calling its signal builder."""

    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    atr = pd.to_numeric(frame["atr_14"], errors="coerce")
    notional = pd.to_numeric(frame["agg_trade_quote_volume"], errors="coerce")
    large_delta = pd.to_numeric(frame["agg_large_delta_quote_10k"], errors="coerce")
    large_sell = pd.to_numeric(frame["agg_large_sell_quote_10k"], errors="coerce")

    direction = (close - close.shift(96)).abs()
    travel = close.diff().abs().rolling(96, min_periods=96).sum()
    efficiency = _safe_div(direction, travel).clip(0.0, 1.0)
    atr_rank = atr.rolling(240, min_periods=60).rank(pct=True)
    balance = efficiency.le(0.35) & atr_rank.le(0.65)
    prior_low = low.shift(1).rolling(20, min_periods=20).min()
    close_location = _safe_div(close - low, high - low)
    p90 = large_sell.rolling(240, min_periods=120).quantile(0.90).shift(1)
    delta_ratio = _safe_div(large_delta, notional).clip(-1.0, 1.0)
    ready = frame[[
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_large_delta_quote_50k",
        "agg_trade_quote_volume",
    ]].notna().all(axis=1)
    setup = (
        balance
        & ready
        & low.lt(prior_low)
        & close.gt(prior_low)
        & close_location.ge(0.55)
        & large_sell.gt(p90)
        & delta_ratio.lt(0.0)
    ).fillna(False).astype(bool)
    signal = setup.shift(2).fillna(False).astype(bool)
    return setup, signal, p90


def _same_timestamp_set(left: pd.Index, right: pd.Index) -> bool:
    return set(pd.DatetimeIndex(left)) == set(pd.DatetimeIndex(right))


def _close_enough(left: float | None, right: float | None, tolerance: float = 1e-8) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return bool(np.isclose(float(left), float(right), atol=tolerance, rtol=1e-10))


def _audit_symbol(
    symbol: str,
    frame: pd.DataFrame,
    report_asset: dict[str, Any],
    holdout_start: pd.Timestamp,
    full_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    # Reconstruct rolling context on the full pre-slice frame, then audit only
    # the common 730-day window.  Recomputing p90 after slicing would create a
    # false mismatch by removing the warm-up observations used by the report.
    source_frame = full_frame if full_frame is not None else frame
    full_setup, full_signal, full_p90 = _manual_frozen_setup(source_frame)
    setup = full_setup.reindex(frame.index).fillna(False)
    signal = full_signal.reindex(frame.index).fillna(False)
    manual_p90 = full_p90.reindex(frame.index)
    raw_events = event_index(frame, signal, INDEPENDENCE_BARS)
    independent_events = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
    existing_p90 = pd.to_numeric(frame["large_sell_p90_10k_240"], errors="coerce")
    p90_delta = (manual_p90 - existing_p90).abs().dropna()

    ledger = report_asset["event_ledger"]
    ledger_decisions = pd.DatetimeIndex(pd.to_datetime([row["decision_timestamp"] for row in ledger]))
    ledger_independent = pd.DatetimeIndex(pd.to_datetime([
        row["decision_timestamp"] for row in ledger if row["independent_48h_event"]
    ]))
    expected_entries = all(
        frame.index.get_loc(pd.Timestamp(row["entry_timestamp"]))
        == frame.index.get_loc(pd.Timestamp(row["decision_timestamp"])) + 1
        and _close_enough(
            float(frame.at[pd.Timestamp(row["entry_timestamp"]), "open"]),
            row["entry_price"],
        )
        for row in ledger
    )
    expected_setups = all(
        frame.index.get_loc(pd.Timestamp(row["setup_timestamp"]))
        == frame.index.get_loc(pd.Timestamp(row["decision_timestamp"])) - 2
        for row in ledger
    )
    gaps = np.diff(frame.index.get_indexer(independent_events)) if len(independent_events) > 1 else np.array([])
    dedup_gaps_pass = bool(len(gaps) == 0 or np.all(gaps > INDEPENDENCE_BARS))

    config = EventStudyConfig(
        horizon=PRIMARY_FIXED_HORIZON,
        side="LONG",
        fixed_cost_bps=20.0,
        cost_model="fixed20",
    )
    real_stats = summarize_pnl(pnl_for_events(frame, independent_events, config))
    independent_signal = _control_signal(frame, independent_events)
    shifted = shifted_controls(frame, independent_signal, config)
    report_real = report_asset["controls"]["real"]
    report_shifted = report_asset["controls"]["shifted_controls"]
    accounting_pass = all(
        _close_enough(real_stats.get(field), report_real.get(field))
        for field in ("total_pnl_bps", "avg_pnl_bps", "profit_factor", "win_rate", "max_drawdown_bps")
    )
    shifted_pass = all(
        all(
            _close_enough(shifted[key].get(field), report_shifted[key].get(field))
            for field in ("total_pnl_bps", "avg_pnl_bps", "profit_factor", "win_rate", "max_drawdown_bps")
        )
        for key in shifted
    )

    holdout_frame = frame.loc[frame.index >= holdout_start]
    holdout_events = independent_events[independent_events >= holdout_start]
    holdout_signal = _control_signal(holdout_frame, holdout_events)
    holdout_shifted = shifted_controls(holdout_frame, holdout_signal, config)
    report_holdout_shifted = report_asset["controls"]["holdout_last_30pct"]["shifted_controls"]
    holdout_shifted_pass = all(
        all(
            _close_enough(holdout_shifted[key].get(field), report_holdout_shifted[key].get(field))
            for field in ("total_pnl_bps", "avg_pnl_bps", "profit_factor", "win_rate", "max_drawdown_bps")
        )
        for key in holdout_shifted
    )

    regular_diffs = frame.index.to_series().diff().dropna()
    regular_1h = bool(regular_diffs.eq(pd.Timedelta(hours=1)).all())
    checks = {
        "causal_p90_reconstruction": bool(len(p90_delta) == 0 or float(p90_delta.max()) <= 1e-10),
        "frozen_setup_reconstruction": _same_timestamp_set(
            frame.index[setup],
            frame.index[signal.shift(-2).fillna(False).astype(bool)],
        ),
        "raw_event_set_matches_report": _same_timestamp_set(raw_events, ledger_decisions),
        "independent_event_set_matches_report": _same_timestamp_set(independent_events, ledger_independent),
        "exact_two_closed_bar_delay": expected_setups,
        "next_open_entry_alignment": expected_entries,
        "48h_first_event_wins_dedup": dedup_gaps_pass,
        "uniform_1h_timestamps": regular_1h,
        "real_accounting_matches_report": accounting_pass,
        "shifted_accounting_matches_report": shifted_pass,
        "holdout_shifted_accounting_matches_report": holdout_shifted_pass,
    }
    return {
        "symbol": symbol,
        "raw_events": int(len(raw_events)),
        "independent_events": int(len(independent_events)),
        "max_p90_reconstruction_delta": float(p90_delta.max()) if len(p90_delta) else 0.0,
        "independent_event_position_gaps": [int(value) for value in gaps],
        "checks": checks,
        "passed": all(checks.values()),
    }


def build_report(
    report_path: str | Path = DEFAULT_REPORT,
    *,
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
) -> dict[str, Any]:
    report_path = Path(report_path)
    previous = json.loads(report_path.read_text(encoding="utf-8"))
    frames = build_cross_asset_frames(
        SYMBOLS,
        timeframe=TIMEFRAME,
        data_dir=data_dir,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )
    prepared = {symbol: prepare_frame(frame) for symbol, frame in frames.items()}
    sliced, window = resolve_research_window(prepared, lookback_days=PRIMARY_LOOKBACK_DAYS)
    expected_holdout = pd.Timestamp(window["start"]) + (pd.Timestamp(window["end"]) - pd.Timestamp(window["start"])) * 0.70
    report_window = previous["universe"]["window"]
    window_check = (
        report_window["start"] == window["start"].isoformat()
        and report_window["end"] == window["end"].isoformat()
        and previous["universe"]["holdout_start"] == expected_holdout.isoformat()
    )
    assets: dict[str, Any] = {}
    for symbol in SYMBOLS:
        assets[symbol] = _audit_symbol(
            symbol,
            sliced[symbol],
            previous["assets"][symbol],
            expected_holdout,
            full_frame=prepared[symbol],
        )
    all_checks = {"common_window_and_holdout": window_check}
    all_checks.update({f"{symbol}_{name}": passed for symbol, result in assets.items() for name, passed in result["checks"].items()})
    passed = all(all_checks.values())
    prior_status = previous["summary"]["gate_status"]
    disposition = "AUDIT_PASS_KILL_CONFIRMED" if passed and prior_status == "KILL" else "AUDIT_REPAIR_REQUIRED"
    return {
        "schema_version": "balance_absorption_provenance_audit_v1",
        "report": "BALANCE_LOWER_SELL_ABSORPTION_PROVENANCE_AUDIT_1H",
        "research_only": True,
        "promotion_status": "NO_PROMOTION",
        "source_report": str(report_path.relative_to(ROOT)),
        "prior_gate_status": prior_status,
        "audit_scope": [
            "causal rolling p90",
            "exact two closed-candle delay",
            "next-open entry",
            "48h first-event-wins deduplication",
            "common 730-day window and 70/30 holdout",
            "real and shifted accounting parity",
        ],
        "assets": assets,
        "checks": all_checks,
        "passed": passed,
        "disposition": disposition,
        "hard_stop": "If passed, archive/kill the frozen mechanism; no threshold rescue, new feature, 5m timing search, shadow, or live promotion.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--save", default="analysis/reports/balance_absorption_provenance_audit_1h_730d_v1.json")
    args = parser.parse_args()
    result = build_report(args.report)
    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"{result['report']} | passed={result['passed']} disposition={result['disposition']}")
    for symbol, asset in result["assets"].items():
        print(f"{symbol}: passed={asset['passed']} raw={asset['raw_events']} independent={asset['independent_events']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
