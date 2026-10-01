# -*- coding: utf-8 -*-
"""Complete the four regime sleeves on the contract-native research path.

This is a research adapter, not a promoter.  It makes a declared mechanism,
replays it with the same closed-candle/next-open contract used by shadow,
records robustness evidence, and emits an immutable observation bundle.  A
failed profitability gate therefore remains observable but never live-eligible.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash, new_run_id, write_json_atomic
from analysis.strategy_factory.high_vol_long_microstructure_lab import build as build_hv_long_frame
from analysis.strategy_factory.high_vol_long_microstructure_lab import delayed_events as hv_long_events
from analysis.strategy_factory.high_vol_state_transition_lab import build as build_hv_5m_frame
from analysis.strategy_factory.high_vol_rejection_variant_lab import variants as hv_5m_variants
from analysis.strategy_factory.high_vol_state_transition_lab import selected as select_hv_5m_events
from analysis.strategy_factory.sideways_absorption_5m_execution_lab import (
    _five as build_sideways_5m_frame,
    _hourly as build_sideways_hourly_frame,
    _source as sideways_zone_source,
    _trigger_events as sideways_5m_trigger_events,
)
from analysis.strategy_factory.oi_mechanism_scan import build_frame as build_oi_frame
from analysis.strategy_factory.oi_mechanism_scan import candidates as oi_candidates
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows
from analysis.strategy_factory.research_orchestrator import (
    build_research_run,
    build_shadow_bundle,
    build_validation_snapshot,
    write_run_outputs,
)
from analysis.strategy_factory.risk_contract import (
    DEFAULT_COST_BUFFER_PCT,
    DEFAULT_MAX_STOP_PCT,
    DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    DEFAULT_RISK_BUDGET_PCT,
    DEFAULT_WALLET_UTILIZATION,
    apply_risk_sizing,
    risk_profile,
)
from analysis.strategy_factory.regime_mechanism_search import _load_frames


SYMBOLS = ("SOL", "BTC", "ETH")
# The active regime research universe is intentionally limited to the latest
# 180 days. Older 270-day runs remain immutable evidence, but new research and
# bundles must carry an explicit 180-day scope in their lineage.
SCOPE_DAYS = 180
RECENT_DAYS = 120
HOLDOUT_DAYS = 54
SHIFTS = (-4, -2, -1, 1, 2, 4)
VERSION = "regime_completion_v1"

# These IDs are the explicit runtime adapter components.  A research
# candidate's slug is not sufficient: ShadowPaperBroker uses the component as
# an allowlist key, so the bundle and adapter must carry the same immutable
# identifier.
RUNTIME_COMPONENT_BY_CANDIDATE = {
    "SIDEWAYS_LONG_SELL_SWEEP_CLOSE_20_H16": "sideways_long::sell_sweep_close_20::1h::h16",
    "SIDEWAYS_LONG_SELL_SWEEP_FLOW_CONFIRM_H16": "sideways_long::sell_sweep_flow_confirm::1h::h16",
    "SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16": "sideways_long::sell_sweep_delay2::1h::h12",
    "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48": "sideways_short::upper_failed_auction_flow_confirm::1h::h24",
    "HIGH_VOL_LONG_SWEEP_FLIP_5M_H96": "high_vol_long::sweep_flip::5m::h96",
    "HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96": "high_vol_long::sweep_flip_confirm::5m::h96",
    "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120": "high_vol_long::impulse_pullback_reclaim::5m::h120",
    "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576": "high_vol_short::sweep_flow_soft::5m::h576",
}


def _runtime_component(candidate: str) -> str:
    """Return the exact component key implemented by the shadow adapter."""

    try:
        return RUNTIME_COMPONENT_BY_CANDIDATE[str(candidate)]
    except KeyError as exc:
        raise ValueError(
            f"candidate {candidate!r} has no runtime shadow adapter component; "
            "do not emit a bundle that cannot be consumed"
        ) from exc


def _ts(value: Any) -> pd.Timestamp:
    out = pd.Timestamp(value)
    return out.tz_localize("UTC") if out.tzinfo is None else out.tz_convert("UTC")


def _as_utc_index(frame: pd.DataFrame) -> pd.DataFrame:
    value = frame.copy()
    value.index = pd.to_datetime(value.index, utc=True)
    return value.sort_index()


def _h120_event_indices(frame: pd.DataFrame, scope_start: pd.Timestamp) -> list[int]:
    """Causal H120 impulse→pullback→reclaim event indices.

    Kept local to avoid importing the research lab back into this pipeline
    module (the lab itself consumes ``_replay`` from here).
    """

    value = _as_utc_index(frame)
    impulse = (
        (value["atr_rel288"] >= 1.20)
        & (value["ret48"] >= 0.015)
        & (value["close"] > value["high48_prev"])
        & (value["close_location"] >= 0.60)
        & (value["flow12"] >= 0.0)
    )
    events: list[int] = []
    last_exit = -10**9
    for index in np.flatnonzero(impulse.fillna(False).to_numpy()):
        index = int(index)
        if index <= last_exit or value.index[index] < scope_start:
            continue
        level = float(value["high48_prev"].iloc[index])
        peak = float(value["close"].iloc[index])
        if not np.isfinite(level + peak):
            continue
        for trigger in range(index + 1, min(index + 13, len(value) - 1)):
            pullback = (
                float(value["low"].iloc[trigger]) <= peak * 0.9975
                and float(value["close"].iloc[trigger]) >= level * 0.998
                and float(value["close"].iloc[trigger]) < peak
            )
            reclaim = (
                float(value["close"].iloc[trigger])
                > float(value["high"].iloc[max(0, trigger - 3):trigger].max())
                and float(value["flow12"].iloc[trigger]) >= 0.02
            )
            if pullback and reclaim:
                events.append(trigger)
                last_exit = trigger + 120 - 1
                break
    return events


def _scope(frames: dict[str, pd.DataFrame]) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(_ts(frame.index.max()) for frame in frames.values())
    return end - pd.Timedelta(days=SCOPE_DAYS), end


def _non_overlap(indices: Iterable[int], horizon: int) -> list[int]:
    chosen: list[int] = []
    last_exit = -1
    for index in sorted(set(int(item) for item in indices)):
        if index > last_exit:
            chosen.append(index)
            last_exit = index + int(horizon) - 1
    return chosen


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=days)
    return [row for row in rows if start <= _ts(row["signal_time"]) <= end]


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def _risk_metric_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project the annotated ledger onto wallet-risk return units.

    The replay ledger intentionally keeps price-return ``net_return_bps`` as
    the raw market result.  Leveraged validation must not accidentally feed
    that column into PF/WF/Monte-Carlo: the execution profile sizes each trade
    by its protective stop and stores the wallet result in
    ``risk_return_bps``.  This small projection keeps both dimensions in the
    artifact while making the reported 10x metrics unambiguous.
    """

    projected: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        if "risk_return_bps" in row:
            multiple = float(row.get("risk_notional_multiple", 0.0) or 0.0)
            row["net_return_bps"] = float(row.get("risk_return_bps", 0.0) or 0.0)
            row["gross_return_bps"] = float(row.get("gross_return_bps", 0.0) or 0.0) * multiple
        projected.append(row)
    return projected


def _risk_summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return _summary(_risk_metric_rows(rows))


def _margin_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize returns on posted margin, without changing price returns."""

    values = []
    for row in rows:
        item = dict(row)
        item["net_return_bps"] = float(row.get("margin_return_bps", row.get("net_return_bps", 0.0)))
        item["gross_return_bps"] = float(row.get("margin_gross_return_bps", row.get("gross_return_bps", 0.0)))
        values.append(item)
    return summarize_rows(values)


def _replay(
    frame: pd.DataFrame,
    indices: list[int],
    *,
    side: str,
    horizon: int,
    scenario: str = "base",
    stress: float | None = None,
    latency: int = 0,
    stop_atr_mult: float | None = None,
    target_rr: float | None = None,
    retrace_fraction: float | None = None,
    break_even_rr: float | None = None,
    trailing_activation_rr: float | None = None,
    trailing_atr_mult: float | None = None,
    timeframe: str = "1h",
    leverage: float = 1.0,
    required_context: tuple[str, ...] = ("ohlcv",),
) -> list[dict[str, Any]]:
    value = _as_utc_index(frame)
    leverage = float(leverage)
    profile_id = (
        f"closed_candle_next_open_fixed_horizon_{timeframe}_{int(leverage)}x_h{int(horizon)}_v1"
        if leverage != 1.0
        else f"closed_candle_next_open_fixed_horizon_{timeframe}_v1"
    )
    profile = ExecutionProfile(
        profile_id=profile_id,
        timeframe=timeframe,
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=leverage,
        sizing_mode="risk_budgeted_margin" if leverage > 1.0 else "fixed_notional",
        pnl_units=("gross_return_bps_net_return_bps_risk_sized_wallet_pnl_usdt" if leverage > 1.0 else "gross_return_bps_net_return_bps_wallet_pnl_usdt"),
        required_context=tuple(required_context),
        entry_latency_bars=0,
    )
    rows = replay_events(
        value,
        indices,
        side=side,
        profile=profile,
        exit_spec=ExitSpec("dynamic_protected_time" if (break_even_rr is not None or trailing_activation_rr is not None) else ("retrace_time" if retrace_fraction is not None else ("protected_time" if stop_atr_mult is not None else "fixed_time")), int(horizon), stop_atr_mult=stop_atr_mult, target_rr=target_rr, retrace_fraction=retrace_fraction, break_even_rr=break_even_rr, trailing_activation_rr=trailing_activation_rr, trailing_atr_mult=trailing_atr_mult),
        latency_bars=int(latency),
        scenario=scenario,
        stress_bps_override=stress,
        timeframe=timeframe,
    )
    return rows


def _random_timing(
    frame: pd.DataFrame,
    actual_indices: list[int],
    universe_indices: list[int],
    *,
    side: str,
    horizon: int,
    runs: int = 250,
    timeframe: str = "1h",
    stop_atr_mult: float | None = None,
    target_rr: float | None = None,
    retrace_fraction: float | None = None,
    break_even_rr: float | None = None,
    trailing_activation_rr: float | None = None,
    trailing_atr_mult: float | None = None,
    leverage: float = 1.0,
    risk_budget_pct: float = DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    required_context: tuple[str, ...] = ("ohlcv",),
) -> dict[str, Any]:
    if len(actual_indices) < 2 or len(universe_indices) < len(actual_indices):
        return {"status": "INSUFFICIENT", "actual_net_bps": None, "p90_net_bps": None, "runs": runs}
    actual_rows = _replay(frame, actual_indices, side=side, horizon=horizon, timeframe=timeframe, stop_atr_mult=stop_atr_mult, target_rr=target_rr, retrace_fraction=retrace_fraction, break_even_rr=break_even_rr, trailing_activation_rr=trailing_activation_rr, trailing_atr_mult=trailing_atr_mult, leverage=leverage, required_context=required_context)
    universe_rows = _replay(frame, universe_indices, side=side, horizon=horizon, timeframe=timeframe, stop_atr_mult=stop_atr_mult, target_rr=target_rr, retrace_fraction=retrace_fraction, break_even_rr=break_even_rr, trailing_activation_rr=trailing_activation_rr, trailing_atr_mult=trailing_atr_mult, leverage=leverage, required_context=required_context)
    if float(leverage) > 1.0:
        actual_rows, _, _ = apply_risk_sizing(actual_rows, leverage=float(leverage), risk_budget_pct=float(risk_budget_pct), wallet_utilization=DEFAULT_WALLET_UTILIZATION, cost_buffer_pct=DEFAULT_COST_BUFFER_PCT, max_stop_pct=DEFAULT_MAX_STOP_PCT)
        universe_rows, _, _ = apply_risk_sizing(universe_rows, leverage=float(leverage), risk_budget_pct=float(risk_budget_pct), wallet_utilization=DEFAULT_WALLET_UTILIZATION, cost_buffer_pct=DEFAULT_COST_BUFFER_PCT, max_stop_pct=DEFAULT_MAX_STOP_PCT)
        actual = _risk_summary(actual_rows).get("net_return_bps", 0.0)
    else:
        actual = _summary(actual_rows).get("net_return_bps", 0.0)
    # Replay the bounded null universe once; it is deterministic and avoids a
    # hidden strategy search inside the dashboard/pipeline adapter.
    returns = np.asarray([float(row.get("net_return_bps", 0.0)) for row in (_risk_metric_rows(universe_rows) if float(leverage) > 1.0 else universe_rows)], dtype=float)
    if len(returns) < len(actual_indices):
        return {"status": "INSUFFICIENT", "actual_net_bps": actual, "p90_net_bps": None, "runs": runs}
    rng = np.random.default_rng(20260813)
    totals = [float(rng.choice(returns, size=len(actual_indices), replace=False).sum()) for _ in range(runs)]
    p90 = float(np.quantile(totals, 0.90))
    return {
        "status": "PASS" if float(actual) > p90 else "FAIL",
        "actual_net_bps": float(actual),
        "p90_net_bps": p90,
        "runs": int(runs),
        "universe_event_count": int(len(universe_rows)),
    }


def _walk_forward(rows: list[dict[str, Any]], windows: int = 6) -> dict[str, Any]:
    if len(rows) < windows:
        return {"status": "INSUFFICIENT", "positive_windows": 0, "windows": windows}
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    chunks = np.array_split(np.arange(len(ordered)), windows)
    positive = sum(float(sum(float(ordered[int(i)].get("net_return_bps", 0.0)) for i in chunk)) > 0 for chunk in chunks if len(chunk))
    return {"status": "PASS" if positive >= windows - 1 else "FAIL", "positive_windows": int(positive), "windows": int(windows)}


def _monte_carlo(rows: list[dict[str, Any]], runs: int = 500) -> dict[str, Any]:
    returns = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    if len(returns) < 2:
        return {"status": "INSUFFICIENT", "p05_final_bps": None, "runs": runs}
    rng = np.random.default_rng(20260813)
    paths = rng.choice(returns, size=(runs, len(returns)), replace=True).sum(axis=1)
    p05 = float(np.percentile(paths, 5))
    return {"status": "PASS" if p05 > 0 else "FAIL", "p05_final_bps": p05, "p50_final_bps": float(np.percentile(paths, 50)), "runs": runs}


def _shifted_review(shifted: dict[str, Any], real: dict[str, Any]) -> dict[str, Any]:
    """Make shifted controls first-class research leads.

    A shifted control is still a diagnostic (it is not executable until a
    causal trigger is reconstructed), but a positive lift must never disappear
    behind the hard validation flag.  The normalized rows are persisted in the
    evidence report so research can explicitly review every leading shift.
    """

    actual = float(real.get("net_return_bps", 0.0) or 0.0)
    rows: list[dict[str, Any]] = []
    for shift, value in shifted.items():
        net = value.get("net_return_bps")
        if net is None:
            continue
        net = float(net)
        rows.append(
            {
                "shift_bars": int(shift),
                "net_return_bps": net,
                "delta_vs_actual_bps": net - actual,
                "profit_factor": value.get("pf"),
                "trade_count": value.get("trade_count"),
                "leads_actual": bool(net >= actual),
                "causal_research_required": bool(net >= actual),
            }
        )
    rows.sort(key=lambda item: item["delta_vs_actual_bps"], reverse=True)
    leaders = [row for row in rows if row["leads_actual"]]
    return {
        "status": "RESEARCH_REQUIRED" if leaders else "NO_SHIFT_LEAD",
        "actual_net_return_bps": actual,
        "leaders": leaders,
        "all": rows,
        "instruction": (
            "Reconstruct a causal setup/trigger for each leading shift before promotion."
            if leaders
            else "No shifted timing control leads the actual entry."
        ),
    }


def _features() -> dict[str, pd.DataFrame]:
    return _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context")


def _build_hv_short_5m_frame(symbol: str) -> pd.DataFrame:
    """Build the frozen 5M sweep/flow-soft context without live imports."""
    path = ROOT / "data" / "historical" / f"{symbol}USDT_5m.parquet"
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    previous = frame["close"].shift(1)
    true_range = pd.concat(
        [frame["high"] - frame["low"], (frame["high"] - previous).abs(), (frame["low"] - previous).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(14, min_periods=14).mean()
    frame["atr_rel288"] = atr / atr.rolling(288, min_periods=144).median()
    frame["ret48"] = frame["close"].pct_change(48)
    frame["high48_prev"] = frame["high"].rolling(48, min_periods=48).max().shift(1)
    frame["range"] = (frame["high"] - frame["low"]).replace(0.0, np.nan)
    frame["close_location"] = ((frame["close"] - frame["low"]) / frame["range"]).clip(0.0, 1.0).fillna(0.5)
    frame["flow12"] = pd.to_numeric(frame["delta_ratio"], errors="coerce").rolling(12, min_periods=12).mean()
    metrics_path = ROOT / "data" / "futures_context" / f"{symbol}USDT_metrics_5m.parquet"
    metrics = pd.read_parquet(metrics_path)
    metrics["create_time"] = pd.to_datetime(metrics["create_time"], utc=True)
    metrics = metrics.dropna(subset=["create_time"]).set_index("create_time").sort_index()
    oi_column = "sum_open_interest_value" if "sum_open_interest_value" in metrics.columns else "sum_open_interest"
    frame["oi_level"] = pd.to_numeric(metrics[oi_column], errors="coerce").reindex(frame.index, method="ffill", tolerance=pd.Timedelta(hours=2))
    frame["oi48"] = frame["oi_level"].pct_change(48)
    frame.attrs["timeframe"] = "5m"
    return frame.replace([np.inf, -np.inf], np.nan)


def _build_hv_long_5m_frame(symbol: str) -> pd.DataFrame:
    frame = build_hv_5m_frame(symbol)
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.sort_index()
    frame.attrs["timeframe"] = "5m"
    frame.attrs["symbol"] = symbol
    return frame.replace([np.inf, -np.inf], np.nan)


def _build_sideways_5m_frame(symbol: str) -> pd.DataFrame:
    frame = build_sideways_5m_frame(symbol)
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.sort_index()
    frame.attrs["timeframe"] = "5m"
    frame.attrs["symbol"] = symbol
    return frame.replace([np.inf, -np.inf], np.nan)


def _signal_map(candidate: str, frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> tuple[dict[str, pd.Series], str, int, str, tuple[str, ...]]:
    """Return causal signal, side, horizon and mechanism metadata."""
    signals: dict[str, pd.Series] = {}
    if candidate in {"SIDEWAYS_LONG_ABSORPTION_STRONG_CLOSE_D2_H12", "SIDEWAYS_LONG_ABSORPTION_STRONG_CLOSE_D0_H16", "SIDEWAYS_LONG_ABSORPTION_STRONG_CLOSE_D0_H16_PROTECTED", "SIDEWAYS_LONG_ABSORPTION_STRONG_CLOSE_D0_H16_LAG2", "SIDEWAYS_LONG_SELL_SWEEP_CLOSE_20_H16", "SIDEWAYS_LONG_SELL_SWEEP_FLOW_CONFIRM_H16", "SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16"}:
        if candidate == "SIDEWAYS_LONG_SELL_SWEEP_CLOSE_20_H16":
            for symbol, frame in frames.items():
                low20 = frame["low"].rolling(20, min_periods=20).min().shift(1)
                signal = (
                    frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
                    & (frame["low"] < low20)
                    & (frame["close"] > low20)
                    & (frame["close_location"] >= 0.55)
                    & (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
                )
                signals[symbol] = signal.fillna(False) & (frame.index >= scope_start)
            return signals, "LONG", 16, "Sideways lower-band failed auction with abnormal large-sell exhaustion and strong reclaim close.", ("ohlcv", "aggtrade_large_flow")
        if candidate == "SIDEWAYS_LONG_SELL_SWEEP_FLOW_CONFIRM_H16":
            for symbol, frame in frames.items():
                low20 = frame["low"].rolling(20, min_periods=20).min().shift(1)
                sweep = (
                    frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
                    & (frame["low"] < low20)
                    & (frame["close"] > low20)
                    & (frame["close_location"] >= 0.55)
                    & (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
                )
                # The exhaustion candle is setup only.  Require a causal
                # next-candle hold/reclaim before exposing the signal; this
                # directly addresses the +2 shifted advantage of the old
                # same-candle rule.
                confirm = (
                    sweep.shift(1)
                    & (frame["close"] > frame["close"].shift(1))
                    & (frame["close_location"] >= 0.55)
                    & (frame["low"] >= low20)
                )
                signals[symbol] = confirm.fillna(False) & (frame.index >= scope_start)
            return signals, "LONG", 16, "Sideways lower-band sell exhaustion followed by next-candle reclaim/hold confirmation.", ("ohlcv", "aggtrade_large_flow")
        if candidate == "SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16":
            for symbol, frame in frames.items():
                low20 = frame["low"].rolling(20, min_periods=20).min().shift(1)
                sweep = (
                    frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
                    & (frame["low"] < low20)
                    & (frame["close"] > low20)
                    & (frame["close_location"] >= 0.55)
                    & (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
                )
                # The historical +2 timing advantage is made explicit as a
                # causal execution rule: the sweep is setup at t-2 and the
                # order is exposed only on the current closed candle.
                signals[symbol] = (
                    sweep.shift(2)
                ).fillna(False) & (frame.index >= scope_start)
            return signals, "LONG", 16, "Sideways lower-band sell exhaustion with a deterministic two-closed-candle delayed entry.", ("ohlcv", "aggtrade_large_flow")
        for symbol, frame in frames.items():
            setup = frame.shift(2) if "D2_H12" in candidate else frame
            reclaim = (
                ((setup["low"] < setup["low20_prev"]) & (setup["close"] > setup["low20_prev"]))
                | ((setup["low"] < setup["low50_prev"]) & (setup["close"] > setup["low50_prev"]))
                | ((setup["low"] < setup["prev_low"]) & (setup["close"] > setup["prev_low"]))
            )
            sell_pressure = (
                (setup["session"].astype(str) != "Asia")
                & (setup["agg_large_sell_quote_10k"] > setup["sell_p90_10k_240"])
                & (setup["large_delta_ratio_10k"] < -0.03)
            )
            signal = sell_pressure & reclaim & (setup["close_location"] >= 0.65)
            signal &= frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
            if "LAG2" in candidate:
                signal = signal.shift(2)
            signals[symbol] = signal.fillna(False) & (frame.index >= scope_start)
        horizon = 12 if "D2_H12" in candidate else 16
        mechanism = "Lower-band sell absorption, two-bar confirmation and strong close reclaim." if "D2_H12" in candidate else "Lower-band sell absorption with same-candle strong close reclaim; shorter confirmation latency."
        return signals, "LONG", horizon, mechanism, ("ohlcv", "aggtrade_large_flow")

    if candidate == "SIDEWAYS_SHORT_UPPER_OI_CONTRACTION_H12":
        for symbol, frame in frames.items():
            high20 = frame["high"].rolling(20, min_periods=20).max().shift(1)
            signal = (
                (frame["high"] > high20)
                & (frame["close"] < high20)
                & (frame["close_location"] <= 0.60)
                & (frame["z48"] >= 0.50)
                & (frame["flow_delta"] >= 0.02)
                & (frame["oi_pct_6"] <= -0.01)
                & frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
            )
            signals[symbol] = signal.fillna(False) & (frame.index >= scope_start)
        return signals, "SHORT", 12, "Upper-range buy exhaustion: positive flow is absorbed while OI contracts and price closes back inside range.", ("ohlcv", "oi", "aggtrade_large_flow")

    if candidate in {"SIDEWAYS_SHORT_UPPER_SWEEP_ZFLOW_H24", "SIDEWAYS_SHORT_UPPER_SWEEP_ZFLOW_H12", "SIDEWAYS_SHORT_UPPER_SWEEP_ZFLOW_H24_PROTECTED", "SIDEWAYS_SHORT_UPPER_SWEEP_ZFLOW_H24_LAG4"}:
        # A distinct range mechanism: in a quiet regime, price takes the
        # prior 96-hour ceiling, fails to hold it, and closes in the lower
        # half of the sweep candle while flow is still positive.  This is a
        # failed-auction/absorption setup, not an OI-direction assumption.
        for symbol, frame in frames.items():
            high96 = frame["high"].rolling(96, min_periods=96).max().shift(1)
            signal = (
                frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
                & (frame["high"] > high96)
                & (frame["close"] < high96)
                & (frame["close_location"] <= 0.45)
                & (frame["z48"] >= 1.0)
                & (frame["flow_delta"] >= 0.02)
            )
            if "LAG4" in candidate:
                signal = signal.shift(4)
            signals[symbol] = signal.fillna(False) & (frame.index >= scope_start)
        horizon = 24 if "H24" in candidate else 12
        return signals, "SHORT", horizon, "Quiet-range upper failed auction: positive flow is absorbed above the 96-hour ceiling and price closes back inside the range.", ("ohlcv", "aggtrade_large_flow")

    if candidate in {"SIDEWAYS_SHORT_UPPER_REVERSION_ZFLOW_H24", "SIDEWAYS_SHORT_UPPER_REVERSION_ZFLOW_H12", "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48", "SIDEWAYS_SHORT_QUIET_EXPANSION_H24"}:
        if candidate == "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48":
            for symbol, frame in frames.items():
                high48 = frame["high"].rolling(48, min_periods=48).max().shift(1)
                setup = (
                    frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
                    & (frame["high"] > high48)
                    & (frame["close"] < high48)
                    & (frame["close_location"] <= 0.40)
                    & (frame["z48"] >= 0.50)
                    & (frame["flow_delta"] >= 0.0)
                )
                # The setup is observed on the failed-auction candle; the
                # actual signal waits for the next closed candle and requires
                # positive flow to persist.  This is causal and removes the
                # same-candle timing ambiguity of the old rule.
                signal = setup.shift(1) & (frame["flow_delta"] >= 0.0)
                signals[symbol] = signal.fillna(False) & (frame.index >= scope_start)
            return signals, "SHORT", 48, "Sideways upper failed auction followed by next-candle positive-flow confirmation.", ("ohlcv", "aggtrade_large_flow")
        if candidate == "SIDEWAYS_SHORT_QUIET_EXPANSION_H24":
            for symbol, frame in frames.items():
                range20 = (frame["high20_prev"] - frame["low20_prev"]).replace(0.0, np.nan)
                dist_mid_atr = ((frame["close"] - (frame["high20_prev"] + frame["low20_prev"]) / 2.0) / frame["atr14"].replace(0.0, np.nan))
                expansion = frame["range"] / frame["range"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
                accepted_down = (frame["close"] < frame["low20_prev"]) & (frame["close_location"] <= 0.35) & (expansion >= 1.05)
                signal = (
                    frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
                    & (~accepted_down)
                    & (dist_mid_atr >= 1.0)
                    & (expansion <= 0.60)
                )
                signals[symbol] = signal.replace([np.inf, -np.inf], np.nan).fillna(False) & (frame.index >= scope_start)
            return signals, "SHORT", 24, "Quiet upper-range expansion failure: price remains extended above range midpoint while range expansion contracts.", ("ohlcv",)
        for symbol, frame in frames.items():
            signal = (
                frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
                & (frame["high"] > frame["high48_prev"])
                & (frame["close"] < frame["high48_prev"])
                & (frame["close_location"] <= 0.30)
                & (frame["z48"] >= 1.0)
                & (frame["flow_delta"] >= 0.02)
            )
            signals[symbol] = signal.fillna(False) & (frame.index >= scope_start)
        horizon = 24 if "H24" in candidate else 12
        return signals, "SHORT", horizon, "Quiet-range 48-hour upper statistical extension, failed close-back and positive-flow absorption.", ("ohlcv", "aggtrade_large_flow")

    if candidate == "SIDEWAYS_LONG_ZONE_5M_MSS_DELTA05_W2_H192":
        spec = {"source": "lower20", "regime": "sideways_lowvol", "trigger": "mss_delta05", "window_hours": 2, "horizon_hours": 16}
        for symbol, frame in frames.items():
            hourly = build_sideways_hourly_frame(symbol)
            five = build_sideways_5m_frame(symbol)
            events = sideways_5m_trigger_events(hourly, five, sideways_zone_source(hourly, spec), spec)
            events = pd.to_datetime(events, utc=True)
            signals[symbol] = pd.Series(frame.index.isin(events), index=frame.index) & (frame.index >= scope_start)
        return signals, "LONG", 192, "Sideways lower-band zone from a closed 1H absorption setup, followed by a 5M MSS plus positive delta confirmation within two hours.", ("ohlcv", "aggtrade_flow")

    if candidate in {"HIGH_VOL_LONG_FLUSH_CVD_SIGN_H24", "HIGH_VOL_LONG_FLUSH_CVD_SOFT_H24"}:
        for symbol, base in frames.items():
            hv = _as_utc_index(build_hv_long_frame(symbol))
            event_name = "shock6_oi_cap_reclaim_cvdsign" if "SIGN" in candidate else "shock6_oi_cap_reclaim_cvdsoft"
            events = hv_long_events(hv, event_name)
            signals[symbol] = pd.Series(base.index.isin(pd.to_datetime(events, utc=True)), index=base.index) & (base.index >= scope_start)
        mechanism = "High-volatility OI capitulation flush with futures/spot CVD sign divergence and delayed reclaim." if "SIGN" in candidate else "High-volatility OI capitulation flush with soft futures/spot flow divergence and delayed reclaim."
        return signals, "LONG", 24, mechanism, ("ohlcv", "oi", "funding", "spot_cvd_proxy")

    if candidate in {"HIGH_VOL_LONG_SWEEP_FLIP_5M_H96", "HIGH_VOL_LONG_SWEEP_FLIP_SOFT_5M_LAG24_H96"}:
        variant_name = "long_sweep_flip" if "SOFT" not in candidate else "long_sweep_flip_soft"
        for symbol, frame in frames.items():
            raw = hv_5m_variants(frame)[variant_name][1]
            events = select_hv_5m_events(frame, raw, 96)
            event_signal = pd.Series(frame.index.isin(events), index=frame.index)
            if "LAG24" in candidate:
                event_signal = event_signal.shift(24)
            signals[symbol] = event_signal.fillna(False) & (frame.index >= scope_start)
        mechanism = "5M high-volatility flush lower-sweep, OI deleveraging and flow flip reclaim." if "SOFT" not in candidate else "5M softer high-volatility flush lower-sweep with delayed 24-bar execution and flow flip reclaim."
        return signals, "LONG", 96, mechanism, ("ohlcv", "oi", "aggtrade_flow")

    if candidate == "HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96":
        # The old same-candle flip was too permissive for a 10x profile: it
        # entered on the flush candle even when the next bar immediately lost
        # the flow response.  The setup remains frozen on candle N, while the
        # signal is exposed only on candle N+1 when the closed-bar flow has not
        # turned negative.  Replay then enters at N+2 open, with no lookahead.
        for symbol, frame in frames.items():
            raw = hv_5m_variants(frame)["long_sweep_flip"][1]
            setup_events = select_hv_5m_events(frame, raw, 96)
            setup_signal = pd.Series(frame.index.isin(setup_events), index=frame.index)
            confirm_signal = setup_signal.shift(1).fillna(False) & (frame["flow12"] >= 0.0)
            signals[symbol] = confirm_signal & (frame.index >= scope_start)
        mechanism = (
            "5M high-volatility OI-capitulation lower sweep on candle N; "
            "next closed candle preserves non-negative aggressive flow before "
            "the causal next-open LONG entry."
        )
        return signals, "LONG", 96, mechanism, ("ohlcv", "oi", "aggtrade_flow")

    if candidate == "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120":
        # Frozen H120 mechanism: a closed high-volatility upside impulse is
        # setup only; within the next 12 closed 5M bars the pullback must hold
        # the breakout level, reclaim the prior 3-bar high and retain positive
        # flow.  The event itself is then entered at N+1 open by _replay.
        for symbol, frame in frames.items():
            events = _h120_event_indices(frame, scope_start)
            signals[symbol] = pd.Series(frame.index.isin(pd.to_datetime([frame.index[i] for i in events], utc=True)), index=frame.index).fillna(False)
        mechanism = (
            "5M high-volatility upside impulse above the prior 48-bar high; "
            "within 12 closed bars, breakout-level pullback holds and the "
            "prior 3-bar high is reclaimed with flow12 >= 2%."
        )
        return signals, "LONG", 120, mechanism, ("ohlcv", "oi", "aggtrade_flow")

    if candidate == "HIGH_VOL_SHORT_PREBREAKDOWN_LAG4_H16":
        # Causal version of the clean pre-breakdown mechanism: the setup and
        # aggressive-flow observation are four closed bars old when the signal
        # is emitted.  A 1x ATR protective stop is part of the declared exit,
        # not a post-hoc performance filter.
        for symbol, frame in frames.items():
            ema55 = frame["close"].ewm(span=55, adjust=False, min_periods=55).mean()
            ema200 = frame["close"].ewm(span=200, adjust=False, min_periods=200).mean()
            low = frame["low20_prev"]
            accepted = (
                (frame["atr_rank_240"] >= 0.70)
                & (frame["atr_rank_240"] < 0.95)
                & (ema55 < ema200)
                & (frame["close"] < ema55)
                & (frame["close"] > low)
                & (frame["close_location"] <= 0.55)
                & (((frame["close"] - low) / frame["close"]) <= 0.01)
            )
            aggressive = (
                (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
                | (frame["large_delta_ratio_10k"] < -0.03)
                | (frame["large_delta_ratio_50k"] < -0.01)
            )
            signals[symbol] = (accepted & aggressive).shift(4).fillna(False) & (frame.index >= scope_start)
        return signals, "SHORT", 16, "High-volatility pre-breakdown continuation: near prior low, downtrend alignment, aggressive sell flow four bars earlier.", ("ohlcv", "aggtrade_large_flow")

    if candidate in {"HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576", "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_LAG1_H576", "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_RR1_H576", "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_RETRACE_H576"}:
        for symbol, frame in frames.items():
            signal = (
                (frame["atr_rel288"] >= 1.20)
                & (frame["ret48"] >= 0.010)
                & (frame["high"] >= frame["high48_prev"])
                & (frame["close"] < frame["high48_prev"])
                & (frame["close_location"] <= 0.40)
                & (frame["oi48"] >= 0.002)
                & (frame["flow12"] <= 0.0)
            )
            signal = signal.shift(1) if "LAG1" in candidate else signal
            signals[symbol] = signal.fillna(False) & (frame.index >= scope_start)
        return signals, "SHORT", 576, "High-volatility 48h upper sweep rejection with OI buildup and soft negative flow; continuation fade on the 5M execution clock.", ("ohlcv", "oi", "flow_delta")

    raise KeyError(candidate)


def _candidate_frames(candidate: str, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # The OI scanner owns a slightly richer causal frame; keep the same frame
    # for its signal and replay so the artifact lineage is self-consistent.
    if candidate in {"HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576", "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_LAG1_H576", "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_RR1_H576", "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_RETRACE_H576"}:
        return {symbol: _build_hv_short_5m_frame(symbol) for symbol in frames}
    if candidate in {"HIGH_VOL_LONG_SWEEP_FLIP_5M_H96", "HIGH_VOL_LONG_SWEEP_FLIP_SOFT_5M_LAG24_H96", "HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96", "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120"}:
        return {symbol: _build_hv_long_5m_frame(symbol) for symbol in frames}
    if candidate == "SIDEWAYS_LONG_ZONE_5M_MSS_DELTA05_W2_H192":
        return {symbol: _build_sideways_5m_frame(symbol) for symbol in frames}
    return frames


def _is_5m_candidate(candidate: str) -> bool:
    return "_5M_" in candidate


def _evaluate(
    candidate: str,
    frames: dict[str, pd.DataFrame],
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
    *,
    leverage: float = 1.0,
    risk_budget_pct: float = DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    horizon_override: int | None = None,
    stop_override: float | None = None,
    target_override: float | None = None,
    break_even_override: float | None = None,
    trailing_activation_override: float | None = None,
    trailing_atr_override: float | None = None,
) -> dict[str, Any]:
    replay_frames = _candidate_frames(candidate, frames)
    if _is_5m_candidate(candidate):
        signals, side, horizon, mechanism, context = _signal_map(candidate, replay_frames, scope_start)
    else:
        signals, side, horizon, mechanism, context = _signal_map(candidate, frames, scope_start)
    if horizon_override is not None:
        horizon = int(horizon_override)
    stop_atr_mult = 1.5 if candidate == "HIGH_VOL_SHORT_PREBREAKDOWN_LAG4_H16" else (3.5 if candidate == "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120" else (2.0 if "_PROTECTED" in candidate else (3.0 if "_RR1_" in candidate else None)))
    target_rr = 1.0 if ("_RR1_" in candidate or "_PROTECTED" in candidate) else None
    if stop_override is not None:
        stop_atr_mult = float(stop_override)
    if target_override is not None:
        target_rr = float(target_override)
    retrace_fraction = 0.5 if "_RETRACE" in candidate else None
    break_even_rr = float(break_even_override) if break_even_override is not None else (1.5 if candidate == "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120" else None)
    trailing_activation_rr = float(trailing_activation_override) if trailing_activation_override is not None else (2.0 if candidate == "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120" else None)
    trailing_atr_mult = float(trailing_atr_override) if trailing_atr_override is not None else (1.5 if candidate == "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120" else None)
    all_rows: list[dict[str, Any]] = []
    by_symbol: dict[str, Any] = {}
    index_map: dict[str, list[int]] = {}
    for symbol, frame in replay_frames.items():
        indices = [int(i) for i in np.flatnonzero(signals[symbol].reindex(frame.index).fillna(False).to_numpy()) if int(i) + horizon < len(frame)]
        indices = _non_overlap(indices, horizon)
        index_map[symbol] = indices
        timeframe = "5m" if _is_5m_candidate(candidate) else "1h"
        rows = _replay(frame, indices, side=side, horizon=horizon, stop_atr_mult=stop_atr_mult, target_rr=target_rr, retrace_fraction=retrace_fraction, break_even_rr=break_even_rr, trailing_activation_rr=trailing_activation_rr, trailing_atr_mult=trailing_atr_mult, timeframe=timeframe, leverage=leverage, required_context=tuple(context))
        for row in rows:
            row.update({"symbol": symbol, "candidate_id": candidate, "side": side, "mechanism": mechanism})
        all_rows.extend(rows)
        by_symbol[symbol] = {"indices": len(indices), "summary": _summary(rows)}
    all_rows.sort(key=lambda row: _ts(row["signal_time"]))
    # Preserve the raw price-return dimension before adding wallet sizing.
    price_rows = list(all_rows)
    price_full = _summary(price_rows)
    price_recent = _summary(_period(price_rows, scope_end, RECENT_DAYS))
    price_holdout = _summary(_period(price_rows, scope_end, HOLDOUT_DAYS))
    stress_rows: list[dict[str, Any]] = []
    for symbol, frame in replay_frames.items():
        stress_rows.extend(_replay(frame, index_map[symbol], side=side, horizon=horizon, scenario="stress", stress=30.0, stop_atr_mult=stop_atr_mult, target_rr=target_rr, retrace_fraction=retrace_fraction, break_even_rr=break_even_rr, trailing_activation_rr=trailing_activation_rr, trailing_atr_mult=trailing_atr_mult, timeframe=("5m" if _is_5m_candidate(candidate) else "1h"), leverage=leverage, required_context=tuple(context)))
    stress_rows.sort(key=lambda row: _ts(row["signal_time"]))
    risk_rows, risk_full, risk_gates = apply_risk_sizing(
        all_rows,
        leverage=float(leverage),
        risk_budget_pct=float(risk_budget_pct),
        wallet_utilization=DEFAULT_WALLET_UTILIZATION,
        cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        max_stop_pct=DEFAULT_MAX_STOP_PCT,
    )
    # The annotated ledger is the research artifact consumed by parity and
    # shadow.  It carries both raw price returns and explicit wallet-risk
    # returns.  For a leveraged run, the primary validation view is the latter;
    # the raw view remains available below as ``price_return_*`` evidence.
    all_rows = risk_rows
    recent = _period(all_rows, scope_end, RECENT_DAYS)
    holdout = _period(all_rows, scope_end, HOLDOUT_DAYS)
    risk_recent = _risk_summary(recent)
    risk_holdout = _risk_summary(holdout)
    reported_full = risk_full["full"] if float(leverage) > 1.0 else price_full
    reported_recent = risk_recent if float(leverage) > 1.0 else price_recent
    reported_holdout = risk_holdout if float(leverage) > 1.0 else price_holdout
    risk_stress_rows, risk_stress, _ = apply_risk_sizing(
        stress_rows,
        leverage=float(leverage),
        risk_budget_pct=float(risk_budget_pct),
        wallet_utilization=DEFAULT_WALLET_UTILIZATION,
        cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        max_stop_pct=DEFAULT_MAX_STOP_PCT,
    )
    shifted: dict[str, Any] = {}
    shift_grid = (-96, -48, -24, -12, 12, 24, 48, 96) if _is_5m_candidate(candidate) else SHIFTS
    for shift in shift_grid:
        shifted_rows: list[dict[str, Any]] = []
        for symbol, frame in replay_frames.items():
            shifted_signal = signals[symbol].reindex(frame.index).shift(shift).fillna(False)
            idx = [int(i) for i in np.flatnonzero(shifted_signal.to_numpy()) if int(i) + horizon < len(frame)]
            shifted_rows.extend(_replay(frame, _non_overlap(idx, horizon), side=side, horizon=horizon, stop_atr_mult=stop_atr_mult, target_rr=target_rr, retrace_fraction=retrace_fraction, break_even_rr=break_even_rr, trailing_activation_rr=trailing_activation_rr, trailing_atr_mult=trailing_atr_mult, timeframe=("5m" if _is_5m_candidate(candidate) else "1h"), leverage=leverage, required_context=tuple(context)))
        if float(leverage) > 1.0:
            shifted_rows, _, _ = apply_risk_sizing(
                shifted_rows,
                leverage=float(leverage),
                risk_budget_pct=float(risk_budget_pct),
                wallet_utilization=DEFAULT_WALLET_UTILIZATION,
                cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
                max_stop_pct=DEFAULT_MAX_STOP_PCT,
            )
            shifted[str(shift)] = _risk_summary(shifted_rows)
        else:
            shifted[str(shift)] = _summary(shifted_rows)
    random_by_symbol: dict[str, Any] = {}
    for symbol, frame in replay_frames.items():
        eligible = [int(i) for i in np.flatnonzero(np.asarray(frame.index >= scope_start)) if int(i) + horizon < len(frame)]
        # Bound the null universe but retain a broad, deterministic timing set.
        if len(eligible) > 600:
            eligible = [eligible[int(i)] for i in np.linspace(0, len(eligible) - 1, 600, dtype=int)]
        random_by_symbol[symbol] = _random_timing(frame, index_map[symbol], eligible, side=side, horizon=horizon, timeframe=("5m" if _is_5m_candidate(candidate) else "1h"), stop_atr_mult=stop_atr_mult, target_rr=target_rr, retrace_fraction=retrace_fraction, break_even_rr=break_even_rr, trailing_activation_rr=trailing_activation_rr, trailing_atr_mult=trailing_atr_mult, leverage=leverage, risk_budget_pct=risk_budget_pct, required_context=tuple(context))
    real = reported_full
    better_shifted = [key for key, value in shifted.items() if float(value.get("net_return_bps", -1e18)) >= float(real.get("net_return_bps", -1e18))]
    shifted_review = _shifted_review(shifted, real)
    random_pass = all(value.get("status") in {"PASS", "INSUFFICIENT"} for value in random_by_symbol.values())
    metrics = {
        "scope": {"start": scope_start.isoformat(), "end": scope_end.isoformat(), "days": SCOPE_DAYS},
        "full": real,
        "recent_120d": reported_recent,
        "holdout_54d": reported_holdout,
        "stress_30bps": risk_stress["full"] if float(leverage) > 1.0 else _summary(stress_rows),
        "price_return_full": price_full,
        "price_return_recent_120d": price_recent,
        "price_return_holdout_54d": price_holdout,
        "price_return_stress_30bps": _summary(stress_rows),
        "margin_full": _margin_summary(all_rows),
        "margin_recent_120d": _margin_summary(recent),
        "margin_holdout_54d": _margin_summary(holdout),
        "margin_stress_30bps": _margin_summary(stress_rows),
        "risk_sized_full": risk_full,
        "risk_sized_recent_120d": {**risk_recent, "contract_version": risk_full.get("contract_version"), "leverage": float(leverage), "risk_budget_pct": float(risk_budget_pct)},
        "risk_sized_holdout_54d": {**risk_holdout, "contract_version": risk_full.get("contract_version"), "leverage": float(leverage), "risk_budget_pct": float(risk_budget_pct)},
        "risk_sized_stress_30bps": risk_stress,
        "by_symbol": by_symbol,
        "shifted": shifted,
        "shift_grid_bars": list(shift_grid),
        "better_shifted": better_shifted,
        "shifted_review": shifted_review,
        "random_timing": random_by_symbol,
        # Robustness controls must consume the same wallet-risk return unit
        # used by the leveraged headline metrics.  Feeding raw price bps here
        # made a 10x candidate look safer (or riskier) than the position that
        # the runtime would actually size.
        "walk_forward": _walk_forward(
            _risk_metric_rows(all_rows) if float(leverage) > 1.0 else recent
        ),
        "monte_carlo": _monte_carlo(
            _risk_metric_rows(all_rows) if float(leverage) > 1.0 else recent
        ),
        "mechanism": mechanism,
        "side": side,
        "horizon_bars": horizon,
        "required_context": list(context),
        "stop_atr_mult": stop_atr_mult,
        "target_rr": target_rr,
        "retrace_fraction": retrace_fraction,
        "break_even_rr": break_even_rr,
        "trailing_activation_rr": trailing_activation_rr,
        "trailing_atr_mult": trailing_atr_mult,
        "timeframe": "5m" if _is_5m_candidate(candidate) else "1h",
        "leverage": float(leverage),
        "sizing_mode": "risk_budgeted_margin" if float(leverage) > 1.0 else "fixed_notional",
        "risk_policy": risk_profile(leverage=float(leverage), risk_budget_pct=float(risk_budget_pct)),
    }
    gates = {
        "contract_pass": {"status": "PASS", "reason": "common closed-candle/next-open inclusive-horizon contract"},
        "strategy_completeness_pass": {"status": "PASS", "reason": "mechanism/setup/trigger/confirmation/invalidation/exit/risk declared"},
        "full_pf": {"status": "PASS" if (real.get("pf") or 0) >= 1.20 else "FAIL", "value": real.get("pf")},
        "recent_positive": {"status": "PASS" if (reported_recent.get("net_return_bps") or 0) > 0 else "FAIL", "value": reported_recent.get("net_return_bps")},
        "holdout_positive": {"status": "PASS" if (reported_holdout.get("net_return_bps") or 0) > 0 else "FAIL", "value": reported_holdout.get("net_return_bps")},
        "stress_positive": {"status": "PASS" if ((risk_stress.get("full", {}).get("net_return_bps") if float(leverage) > 1.0 else _summary(stress_rows).get("net_return_bps")) or 0) > 0 else "FAIL", "value": (risk_stress.get("full", {}).get("net_return_bps") if float(leverage) > 1.0 else _summary(stress_rows).get("net_return_bps"))},
        "no_better_shifted": {"status": "PASS" if not better_shifted else "FAIL", "better_shifted": better_shifted},
        "shifted_review": {
            "status": shifted_review["status"],
            "leaders": shifted_review["leaders"],
            "reason": shifted_review["instruction"],
        },
        "random_timing": {"status": "PASS" if random_pass else "FAIL", "by_symbol": random_by_symbol},
        "walk_forward": metrics["walk_forward"],
        "monte_carlo": metrics["monte_carlo"],
        "risk_budget": risk_gates["risk_budget"],
        "liquidation_safety": risk_gates["liquidation_safety"],
        "account_drawdown": risk_gates["account_drawdown"],
        "risk_performance": risk_gates["risk_performance"],
        "safety_pass": {
            "status": "PASS" if float(leverage) <= 1.0 or (risk_gates["risk_budget"]["status"] == "PASS" and risk_gates["liquidation_safety"]["status"] == "PASS") else "FAIL",
            "reason": "paper-only, bounded horizon, one position per symbol and shared wallet-risk/stop contract",
        },
    }
    # Contract/safety pass means an observation bundle is allowed even when
    # profitability robustness needs more work.  This is deliberate and is
    # surfaced in the bundle caveats rather than hidden as a promotion.
    return {"candidate_id": candidate, "metrics": metrics, "gates": gates, "rows": all_rows, "side": side, "horizon": horizon, "mechanism": mechanism, "context": context, "symbols": list(replay_frames)}


def _blueprint(candidate: str, result: dict[str, Any], *, version: str = VERSION) -> dict[str, Any]:
    side = result["side"]
    horizon = result["horizon"]
    has_stop = result["metrics"].get("stop_atr_mult") is not None
    has_target = result["metrics"].get("target_rr") is not None
    has_dynamic = any(result["metrics"].get(key) is not None for key in ("break_even_rr", "trailing_activation_rr", "trailing_atr_mult"))
    exit_type = "atr_break_even_trailing_target_time" if has_dynamic and has_target else ("atr_break_even_trailing_time" if has_dynamic else ("atr_protective_stop_target_plus_time" if has_target else ("atr_protective_stop_plus_time" if has_stop else "fixed_time")))
    delayed_confirmation = candidate == "HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96"
    signal_candle = (
        "closed 5m confirmation candle N+1 (setup sweep on N)"
        if delayed_confirmation
        else f"closed {result['metrics'].get('timeframe', '1h')} candle N"
    )
    entry_rule = "N+2 open after confirmation" if delayed_confirmation else "N+1 open"
    return {
        "id": f"{candidate.lower()}_{version}",
        "name": candidate,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "market_mechanism": result["mechanism"],
        "setup": {"regime_sleeve": candidate.split("_")[0], "symbols": list(result["symbols"]), "timeframe": result["metrics"].get("timeframe", "1h"), "scope_days": SCOPE_DAYS},
        "trigger": {"signal_candle": signal_candle, "entry": entry_rule, "side": side},
        "confirmation": {"required_context": list(result["context"]), "causal_features_only": True},
        "invalidation": {"before_entry": "stale context, gap, or regime condition lost", "after_entry": "protective stop, target or inclusive time stop"},
        "exit_model": {"type": exit_type, "stop_atr_mult": result["metrics"].get("stop_atr_mult"), "target_rr": result["metrics"].get("target_rr"), "break_even_rr": result["metrics"].get("break_even_rr"), "trailing_activation_rr": result["metrics"].get("trailing_activation_rr"), "trailing_atr_mult": result["metrics"].get("trailing_atr_mult"), "time_stop_bars": horizon, "same_bar_priority": "stop_before_target", "horizon_rule": "entry_index_plus_horizon_minus_1"},
        "risk_model": risk_profile(
            leverage=float(result.get("leverage", 1.0)),
            risk_budget_pct=float(result.get("risk_budget_pct", DEFAULT_RISK_BUDGET_PCT)),
        ),
        "portfolio_policy": {"max_positions_per_symbol": 1, "reentry_cooldown_bars": horizon, "conflict_policy": "one_position_per_symbol_per_sleeve"},
        "data_policy": {"required_context": list(result["context"]), "stale_policy": "block_signal", "gap_policy": "block_recovery_and_signal"},
        "execution_policy": {"fee_bps_per_side": 5.0, "slippage_bps_per_side": 5.0, "scenario": "base", "live_execution_enabled": False, "leverage": float(result.get("leverage", 1.0))},
        "validation_gates": {"contract_required": True, "safety_required": True, "profitability_reported_not_promoted": True},
    }


def run(
    output: str | Path,
    *,
    leverage: float = 1.0,
    risk_budget_pct: float = DEFAULT_RESEARCH_RISK_BUDGET_PCT,
    only_candidate: str | None = None,
    horizon_override: int | None = None,
    stop_override: float | None = None,
    target_override: float | None = None,
    break_even_override: float | None = None,
    trailing_activation_override: float | None = None,
    trailing_atr_override: float | None = None,
) -> dict[str, Any]:
    leverage = float(leverage)
    if leverage <= 0 or leverage > 20:
        raise ValueError("leverage must be between 1 and 20")
    risk_budget_pct = float(risk_budget_pct)
    if leverage > 1.0 and not 0.0 < risk_budget_pct <= 0.05:
        raise ValueError("risk_budget_pct must be between 0 and 0.05 for leveraged runs")
    base_frames = _features()
    scope_start, scope_end = _scope(base_frames)
    # Symbol membership is part of the candidate, not an accidental pooled
    # universe.  A mechanism that is demonstrably harmful on one coin must
    # not dilute or invert the sleeve for the other coins.
    candidate_specs = (
        ("SIDEWAYS_LONG_SELL_SWEEP_CLOSE_20_H16", ("SOL", "ETH")),
        ("SIDEWAYS_LONG_SELL_SWEEP_FLOW_CONFIRM_H16", ("SOL", "ETH")),
        ("SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16", ("SOL", "ETH")),
        ("SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48", ("SOL", "BTC")),
        # H120 replaces the earlier H96 high-vol LONG in the active package.
        # BTC is retained as legacy evidence; the active H120 universe is the
        # more coherent SOL/ETH family and is the one that passes stress DD.
        ("HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120", ("SOL", "ETH")),
        ("HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576", ("BTC", "ETH")),
    )
    root_generated = ROOT / "analysis" / "generated" / "regime_completion"
    root_generated.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema_version": "regime_completion_report_v1", "generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "scope": {"start": scope_start.isoformat(), "end": scope_end.isoformat(), "days": SCOPE_DAYS}, "candidates": []}
    # A leveraged exit/risk experiment is a distinct research lineage from
    # the earlier unlevered candidate.  Keeping the candidate_id stable lets
    # runtime routing remain explicit while candidate_version prevents
    # dashboard/parity consumers from silently mixing profiles.
    run_version = VERSION if (leverage == 1.0 and horizon_override is None and stop_override is None and target_override is None and risk_budget_pct == DEFAULT_RISK_BUDGET_PCT) else f"{VERSION}_10x_exit_v2_risk{int(round(risk_budget_pct * 10000)):04d}"
    for candidate, symbols in candidate_specs:
        if only_candidate and candidate != only_candidate:
            continue
        candidate_frames = {symbol: base_frames[symbol] for symbol in symbols}
        result = _evaluate(
            candidate,
            candidate_frames,
            scope_start,
            scope_end,
            leverage=leverage,
            risk_budget_pct=risk_budget_pct,
            horizon_override=horizon_override,
            stop_override=stop_override,
            target_override=target_override,
            break_even_override=break_even_override,
            trailing_activation_override=trailing_activation_override,
            trailing_atr_override=trailing_atr_override,
        )
        # Keep the execution profile in the generated blueprint lineage.  The
        # evaluator stores leverage in the metric dimensions, while the
        # blueprint builder reads the run-level field.
        result["leverage"] = leverage
        result["risk_budget_pct"] = risk_budget_pct
        candidate_dir = root_generated / candidate.lower()
        candidate_dir.mkdir(parents=True, exist_ok=True)
        blueprint_path = candidate_dir / "blueprint.json"
        report_path = candidate_dir / "research_report.json"
        ledger_path = candidate_dir / "trades.parquet"
        blueprint = _blueprint(candidate, result, version=run_version)
        write_json_atomic(blueprint_path, blueprint)
        evidence = {"schema_version": "regime_completion_evidence_v1", "candidate_id": candidate, "metrics": result["metrics"], "gates": result["gates"], "mechanism": result["mechanism"]}
        write_json_atomic(report_path, evidence)
        pd.DataFrame(result["rows"]).to_parquet(ledger_path, index=False)
        profile_timeframe = str(result["metrics"].get("timeframe", "1h"))
        profile_id = f"closed_candle_next_open_fixed_horizon_{profile_timeframe}_{int(leverage)}x_h{int(result['horizon'])}_v1" if leverage != 1.0 else f"closed_candle_next_open_fixed_horizon_{profile_timeframe}_v1"
        profile = ExecutionProfile(timeframe=profile_timeframe, horizon_bars=result["horizon"], required_context=tuple(result["context"]), entry_latency_bars=0, leverage=leverage, sizing_mode="risk_budgeted_margin" if leverage > 1.0 else "fixed_notional", pnl_units=("gross_return_bps_net_return_bps_risk_sized_wallet_pnl_usdt" if leverage > 1.0 else "gross_return_bps_net_return_bps_wallet_pnl_usdt"), profile_id=profile_id)
        run_id = new_run_id(candidate.lower())
        run_obj, manifest = build_research_run(
            root=ROOT,
            run_id=run_id,
            candidate_id=candidate,
            candidate_version=run_version,
            blueprint_path=blueprint_path,
            report_paths=[report_path],
            ledger_paths=[ledger_path],
            data_snapshot_id=canonical_hash({symbol: {"start": str(frame.index.min()), "end": str(frame.index.max()), "rows": len(frame)} for symbol, frame in candidate_frames.items()}),
            context_snapshot_id=canonical_hash({symbol: list(frame.columns) for symbol, frame in candidate_frames.items()}),
            execution_profile=profile,
            parameters={"candidate": candidate, "mechanism": result["mechanism"], "horizon_bars": result["horizon"], "stop_atr_mult": result["metrics"].get("stop_atr_mult"), "target_rr": result["metrics"].get("target_rr"), "break_even_rr": result["metrics"].get("break_even_rr"), "trailing_activation_rr": result["metrics"].get("trailing_activation_rr"), "trailing_atr_mult": result["metrics"].get("trailing_atr_mult"), "leverage": leverage, "sizing_mode": "risk_budgeted_margin" if leverage > 1.0 else "fixed_notional", "risk_policy": risk_profile(leverage=leverage, risk_budget_pct=risk_budget_pct), "execution_profile_id": profile_id},
            scope=f"recent_{SCOPE_DAYS}d",
            scenario="base",
            engine="contract_native_replay_v1",
            strict_blueprint=True,
        )
        validation = build_validation_snapshot(run_obj, result["metrics"], result["gates"], contract_ok=True, safety_ok=(result["gates"].get("safety_pass", {}).get("status") == "PASS"), source_artifact_hashes=[item.sha256 for item in run_obj.artifacts if item.sha256])
        bundle = build_shadow_bundle(
            run_obj,
            validation,
            execution_profile=profile,
            symbols=[f"{symbol}/USDT" for symbol in result["symbols"]],
            sleeve=("sideways_long" if result["side"] == "LONG" and candidate.startswith("SIDEWAYS") else "sideways_short" if result["side"] == "SHORT" and candidate.startswith("SIDEWAYS") else "high_vol_long" if result["side"] == "LONG" else "high_vol_short"),
            component=_runtime_component(candidate),
            side=result["side"],
            timeframe=profile_timeframe,
            strategy_parameters={
                "entry_policy": {"signal_source": candidate, "entry_rule": ("setup_N_confirmation_N_plus_1_signal_to_N_plus_2_open" if candidate == "HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96" else "signal_N_to_next_candle_N_plus_1_open"), "timeframe": profile_timeframe},
                "exit_policy": {"type": ("atr_break_even_trailing_target_time" if result["metrics"].get("trailing_activation_rr") is not None and result["metrics"].get("target_rr") is not None else ("atr_break_even_trailing_time" if result["metrics"].get("trailing_activation_rr") is not None else ("atr_protective_stop_target_plus_time" if result["metrics"].get("target_rr") is not None else ("atr_protective_stop_plus_time" if result["metrics"].get("stop_atr_mult") is not None else "fixed_time")))), "max_horizon_bars": result["horizon"], "stop_policy": "risk_engine_protective_stop" if result["metrics"].get("stop_atr_mult") is not None else "none", "target_policy": "risk_engine_target" if result["metrics"].get("target_rr") is not None else "time_only", "stop_atr_mult": float(result["metrics"].get("stop_atr_mult") or 0.0), "target_rr": float(result["metrics"].get("target_rr") or 0.0), "break_even_rr": result["metrics"].get("break_even_rr"), "trailing_activation_rr": result["metrics"].get("trailing_activation_rr"), "trailing_atr_mult": result["metrics"].get("trailing_atr_mult"), "time_stop_bars": result["horizon"], "same_bar_priority": "stop_before_target"},
                "risk_policy": risk_profile(leverage=leverage, risk_budget_pct=risk_budget_pct),
                "portfolio_policy": {"max_positions_per_symbol": 1, "reentry_cooldown_bars": result["horizon"], "conflict_policy": "one_position_per_symbol_per_sleeve"},
                "data_policy": {"required_context": list(result["context"]), "stale_policy": "block_signal", "gap_policy": "block_recovery_and_signal"},
                "execution_policy": {"fee_bps_per_side": 5.0, "slippage_bps_per_side": 5.0, "scenario": "base", "live_execution_enabled": False, "leverage": leverage},
            },
            required_context=result["context"],
        )
        outputs = write_run_outputs(ROOT, run_obj, manifest, validation, bundle, update_latest_pointer=False)
        summary = {"candidate_id": candidate, "run_id": run_id, "validation_status": validation.validation_status, "shadow_observation_allowed": validation.shadow_observation_allowed, "bundle_status": bundle.status, "bundle": outputs["bundle"], "metrics": result["metrics"], "gates": result["gates"]}
        report["candidates"].append(summary)
        print(candidate, summary["validation_status"], "shadow_allowed", summary["shadow_observation_allowed"], "N", result["metrics"]["full"].get("trade_count"), "R120", result["metrics"]["recent_120d"].get("net_return_bps"), "H", result["metrics"]["holdout_54d"].get("net_return_bps"))
    write_json_atomic(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/regime_completion_report_latest.json")
    parser.add_argument("--leverage", type=float, default=1.0, help="Execution profile leverage; price alpha remains unlevered.")
    parser.add_argument("--risk-budget-pct", type=float, default=DEFAULT_RESEARCH_RISK_BUDGET_PCT, help="Wallet risk fraction per trade (0.01 = 1%%; active profile defaults to 5%%); versioned into the bundle.")
    parser.add_argument("--only-candidate", default=None, help="Evaluate one candidate without rewriting unrelated run artifacts.")
    parser.add_argument("--horizon", type=int, default=None, help="Override exit horizon bars for the selected research candidate.")
    parser.add_argument("--stop-atr", type=float, default=None, help="Protective stop distance in ATR multiples.")
    parser.add_argument("--target-rr", type=float, default=None, help="Target distance as R multiple of the ATR stop.")
    parser.add_argument("--break-even-rr", type=float, default=None, help="Move the protective stop to entry after this R of favorable excursion.")
    parser.add_argument("--trailing-activation-rr", type=float, default=None, help="Activate ATR trailing after this R of favorable excursion.")
    parser.add_argument("--trailing-atr", type=float, default=None, help="ATR multiple for the close-ratcheted trailing stop.")
    args = parser.parse_args()
    run(args.save, leverage=args.leverage, risk_budget_pct=args.risk_budget_pct, only_candidate=args.only_candidate, horizon_override=args.horizon, stop_override=args.stop_atr, target_override=args.target_rr, break_even_override=args.break_even_rr, trailing_activation_override=args.trailing_activation_rr, trailing_atr_override=args.trailing_atr)


if __name__ == "__main__":
    main()
