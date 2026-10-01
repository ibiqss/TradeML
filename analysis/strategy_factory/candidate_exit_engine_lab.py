# -*- coding: utf-8 -*-
"""Candidate-specific causal stop/exit research for the five frozen surfaces.

Signals, entry timestamps, regime scope and scheduled exits are immutable.
Only the post-entry risk lifecycle changes.  Exit hypotheses are declared by
mechanism family rather than shared across all candidates:

* frozen broad LONG: wide structural/catastrophe protection;
* barrier LONGs: the natural U500/D300 path barriers plus structural variants;
* sideways SHORT: upper-range invalidation and range-mean targets;
* transition SHORT: swing invalidation and continuation trailing.

All stops are known at entry from already-closed 1h candles. Intrabar dual hits
are resolved stop-first, gaps receive the adverse opening price, and funding is
recomputed to the actual exit time. This module is research-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.economic_optimization_lab import (  # noqa: E402
    DEFAULT_PROFILE,
    _funding_lookup,
    _load_candidate_ledger,
    _max_drawdown_bps,
    _profile,
)


VERSION = "candidate_specific_exit_engine_lab_v1"
BASE_COST_BPS = 20.0
STRESS_EXTRA_BPS = 30.0
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_candidate_exit_engines_20260903.json"
DEFAULT_CSV = ROOT / "analysis/reports/five_strategy_candidate_exit_summary_20260903.csv"
DEFAULT_LEDGER = ROOT / "analysis/reports/five_strategy_candidate_exit_trade_ledger_20260903.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_candidate_exit_engines_20260903.md"


@dataclass(frozen=True)
class ExitHypothesis:
    name: str
    family: str
    rationale: str
    hard_stop_bps: float | None = None
    structural_lookback: int | None = None
    structural_buffer_atr: float = 0.0
    maximum_stop_bps: float = 650.0
    fixed_target_bps: float | None = None
    range_mid_target_lookback: int | None = None
    trailing_activation_bps: float | None = None
    trailing_atr_mult: float | None = None
    time_failure_arm_bars: int | None = None
    time_failure_persistence_bars: int = 2


HYPOTHESES: dict[str, tuple[ExitHypothesis, ...]] = {
    "LONG_FROZEN_CORE_69K": (
        ExitHypothesis("core_hard650", "catastrophic_guard", "Bound tail loss while preserving the broad-context horizon.", hard_stop_bps=650),
        ExitHypothesis("core_hard1000", "profit_preserving_guard", "Wider catastrophe guard intended to preserve at least 95% of frozen alpha.", hard_stop_bps=1000, maximum_stop_bps=1000),
        ExitHypothesis("core_hard1250", "profit_preserving_guard", "Tail-only guard; no historical trigger, retained as the raw-alpha control boundary.", hard_stop_bps=1250, maximum_stop_bps=1250),
        ExitHypothesis("core_low20_b025_cap650", "structural_guard", "Invalidate below the closed 20h swing with a small ATR buffer.", structural_lookback=20, structural_buffer_atr=0.25),
        ExitHypothesis("core_low48_b050_cap650", "structural_guard", "Use the wider pre-entry balance low; cap risk at 6.5%.", structural_lookback=48, structural_buffer_atr=0.50),
        ExitHypothesis("core_low20_time24", "structure_plus_thesis", "Swing protection plus persistent post-24h EMA thesis failure.", structural_lookback=20, structural_buffer_atr=0.25, time_failure_arm_bars=24, time_failure_persistence_bars=2),
    ),
    "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER": (
        ExitHypothesis("side_long_d300", "natural_barrier_stop", "Classifier invalidation barrier: D300.", hard_stop_bps=300),
        ExitHypothesis("side_long_hard650", "profit_preserving_guard", "Wider guard that keeps the H48 alpha while bounding a severe failure.", hard_stop_bps=650),
        ExitHypothesis("side_long_hard1250", "profit_preserving_guard", "Tail-only H48 guard and raw-alpha preservation control.", hard_stop_bps=1250, maximum_stop_bps=1250),
        ExitHypothesis("side_long_u500_d300", "natural_barrier_bracket", "Executable counterpart of the U500-before-D300 label.", hard_stop_bps=300, fixed_target_bps=500),
        ExitHypothesis("side_long_d300_trail500", "barrier_continuation_trail", "Protect D300 and trail only after the predicted U500 barrier is reached.", hard_stop_bps=300, trailing_activation_bps=500, trailing_atr_mult=2.0),
        ExitHypothesis("side_long_low20_cap500", "structural_guard", "Closed 20h lower structure with a 5% catastrophe cap.", structural_lookback=20, structural_buffer_atr=0.25, maximum_stop_bps=500),
    ),
    "LONG_TRANSITION_BARRIER_PATH_CLASSIFIER": (
        ExitHypothesis("trans_long_d300", "natural_barrier_stop", "Classifier invalidation barrier: D300.", hard_stop_bps=300),
        ExitHypothesis("trans_long_hard650", "profit_preserving_guard", "Transition reversal guard with near-zero historical alpha drag.", hard_stop_bps=650),
        ExitHypothesis("trans_long_u500_d300", "natural_barrier_bracket", "Direct U500/D300 lifecycle in transition.", hard_stop_bps=300, fixed_target_bps=500),
        ExitHypothesis("trans_long_u1000_d500", "expansion_bracket", "Allow transition expansion more room than the label barrier.", hard_stop_bps=500, fixed_target_bps=1000),
        ExitHypothesis("trans_long_low20_trail500", "structure_continuation_trail", "Swing invalidation with trailing only after +500 bps expansion.", structural_lookback=20, structural_buffer_atr=0.50, trailing_activation_bps=500, trailing_atr_mult=2.5),
    ),
    "SHORT_70K_SIDEWAYS_FEATURE_GUARD": (
        ExitHypothesis("side_short_high48_mid48", "range_mean_reversion", "Invalidate above the pre-entry range high and realize at its midpoint.", structural_lookback=48, structural_buffer_atr=0.25, range_mid_target_lookback=48),
        ExitHypothesis("side_short_high20_mid48", "local_rejection_to_range_mean", "Tighter local invalidation while retaining the 48h range-mid objective.", structural_lookback=20, structural_buffer_atr=0.25, range_mid_target_lookback=48),
        ExitHypothesis("side_short_u500_d500", "symmetric_range_bracket", "Simple bounded mean-reversion bracket.", hard_stop_bps=500, fixed_target_bps=500),
        ExitHypothesis("side_short_high48_cap650", "structural_guard", "Keep the original horizon with an upper-range catastrophe stop.", structural_lookback=48, structural_buffer_atr=0.25),
        ExitHypothesis("side_short_hard2000_tp2000", "wide_guard_profit_target", "Preserve the 72h edge while realizing only a +2000 bps tail and retaining a distant catastrophe guard.", hard_stop_bps=2000, maximum_stop_bps=2000, fixed_target_bps=2000),
        ExitHypothesis("side_short_hard1000", "profit_preserving_guard", "A wider adverse guard that retains at least 95% of the 72h alpha.", hard_stop_bps=1000, maximum_stop_bps=1000),
        ExitHypothesis("side_short_hard2000", "profit_preserving_guard", "Tail-only guard used to expose the alpha-versus-risk frontier.", hard_stop_bps=2000, maximum_stop_bps=2000),
    ),
    "SHORT_70K_TARGETED_CAUSAL_RANKER": (
        ExitHypothesis("trans_short_hard650", "catastrophic_guard", "Bound adverse transition reversal without capping continuation.", hard_stop_bps=650),
        ExitHypothesis("trans_short_high20_b050", "structural_continuation", "Invalidate above the closed 20h swing plus ATR buffer.", structural_lookback=20, structural_buffer_atr=0.50),
        ExitHypothesis("trans_short_high20_trail500", "structure_continuation_trail", "Swing invalidation and trail only after +500 bps continuation.", structural_lookback=20, structural_buffer_atr=0.50, trailing_activation_bps=500, trailing_atr_mult=2.5),
        ExitHypothesis("trans_short_high48_time24", "structure_plus_thesis", "Wider swing protection plus persistent post-24h EMA reversal failure.", structural_lookback=48, structural_buffer_atr=0.25, time_failure_arm_bars=24, time_failure_persistence_bars=2),
        ExitHypothesis("trans_short_hard2000_tp2000", "wide_guard_profit_target", "Preserve transition continuation while realizing the empirically repeated +2000 bps tail.", hard_stop_bps=2000, maximum_stop_bps=2000, fixed_target_bps=2000),
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_1h(symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = ROOT / "data/historical" / f"{symbol}USDT_1h.parquet"
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp").set_index("timestamp")
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    previous = close.shift(1)
    true_range = pd.concat([(high - low), (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
    frame["atr14"] = true_range.rolling(14, min_periods=14).mean()
    frame["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    return frame, {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path), "rows": len(frame)}


def _initial_levels(row: Mapping[str, Any], frame: pd.DataFrame, hypothesis: ExitHypothesis) -> tuple[float, float | None, dict[str, Any]]:
    side = str(row["side"]).upper()
    entry = float(row["entry_price"])
    entry_time = pd.Timestamp(row["entry_time"])
    position = int(frame.index.searchsorted(entry_time, side="left"))
    if position >= len(frame) or frame.index[position] != entry_time:
        raise ValueError(f"entry candle missing: {row['candidate_id']} {row['symbol']} {entry_time}")
    previous = max(0, position - 1)
    atr = float(frame.iloc[previous]["atr14"])
    if not np.isfinite(atr) or atr <= 0:
        atr = float((frame.iloc[max(0, previous - 13):position]["high"] - frame.iloc[max(0, previous - 13):position]["low"]).mean())
    cap = float(hypothesis.maximum_stop_bps) / 10000.0
    if hypothesis.hard_stop_bps is not None:
        distance = float(hypothesis.hard_stop_bps) / 10000.0
        stop = entry * (1.0 - distance) if side == "LONG" else entry * (1.0 + distance)
        raw_stop = stop
    else:
        lookback = int(hypothesis.structural_lookback or 20)
        history = frame.iloc[max(0, position - lookback):position]
        if history.empty:
            raise ValueError("insufficient structural history")
        if side == "LONG":
            raw_stop = float(history["low"].min()) - hypothesis.structural_buffer_atr * atr
            stop = max(raw_stop, entry * (1.0 - cap))
            # Avoid a stop at/above the entry after a gap beyond old structure.
            stop = min(stop, entry * 0.999)
        else:
            raw_stop = float(history["high"].max()) + hypothesis.structural_buffer_atr * atr
            stop = min(raw_stop, entry * (1.0 + cap))
            stop = max(stop, entry * 1.001)
    target: float | None = None
    if hypothesis.fixed_target_bps is not None:
        distance = float(hypothesis.fixed_target_bps) / 10000.0
        target = entry * (1.0 + distance) if side == "LONG" else entry * (1.0 - distance)
    elif hypothesis.range_mid_target_lookback is not None:
        lookback = int(hypothesis.range_mid_target_lookback)
        history = frame.iloc[max(0, position - lookback):position]
        midpoint = 0.5 * (float(history["high"].max()) + float(history["low"].min()))
        favorable = midpoint > entry if side == "LONG" else midpoint < entry
        target = midpoint if favorable else None
    stop_distance_bps = abs(entry - stop) / entry * 10000.0
    return float(stop), target, {
        "atr_at_entry": atr,
        "raw_structural_stop_price": float(raw_stop),
        "initial_stop_distance_bps": float(stop_distance_bps),
        "target_missing_or_unfavorable": target is None and hypothesis.range_mid_target_lookback is not None,
    }


def _funding_pnl_bps(side: str, entry_time: pd.Timestamp, exit_time: pd.Timestamp, lookup: tuple[np.ndarray, np.ndarray, dict[str, Any]]) -> float:
    times, cumulative, _ = lookup
    if len(times) == 0:
        return 0.0
    entry = entry_time.tz_convert("UTC").tz_localize(None).to_datetime64()
    exit_ = exit_time.tz_convert("UTC").tz_localize(None).to_datetime64()
    left = int(np.searchsorted(times, entry, side="right"))
    right = int(np.searchsorted(times, exit_, side="right"))
    rate = float(cumulative[right] - cumulative[left])
    return (-1.0 if side == "LONG" else 1.0) * rate * 10000.0


def _gross(side: str, entry: float, exit_: float) -> float:
    return ((exit_ - entry) / entry * 10000.0) if side == "LONG" else ((entry - exit_) / entry * 10000.0)


def _simulate(row: Mapping[str, Any], frame: pd.DataFrame, funding_lookup: tuple[np.ndarray, np.ndarray, dict[str, Any]], hypothesis: ExitHypothesis) -> dict[str, Any]:
    side = str(row["side"]).upper()
    entry = float(row["entry_price"])
    entry_time = pd.Timestamp(row["entry_time"])
    scheduled_exit_time = pd.Timestamp(row["exit_time"])
    start = int(frame.index.searchsorted(entry_time, side="left"))
    deadline = int(frame.index.searchsorted(scheduled_exit_time, side="left"))
    if start >= len(frame) or deadline >= len(frame) or frame.index[start] != entry_time or frame.index[deadline] != scheduled_exit_time:
        raise ValueError(f"candle alignment failure: {row['candidate_id']} {row['symbol']} {entry_time}")
    stop, target, level_meta = _initial_levels(row, frame, hypothesis)
    initial_stop = stop
    best = entry
    failure_streak = 0
    exit_index = deadline
    exit_price = float(row["exit_price"])
    exit_reason = "SOURCE_MAX_TIME"
    for index in range(start, deadline + 1):
        bar = frame.iloc[index]
        open_, high, low, close = map(float, (bar["open"], bar["high"], bar["low"], bar["close"]))
        stop_hit = low <= stop if side == "LONG" else high >= stop
        target_hit = target is not None and (high >= target if side == "LONG" else low <= target)
        if stop_hit:
            if side == "LONG":
                exit_price = open_ if open_ < stop else stop
            else:
                exit_price = open_ if open_ > stop else stop
            exit_index, exit_reason = index, "PROTECTIVE_STOP"
            break
        if target_hit:
            exit_price = float(target)
            exit_index, exit_reason = index, "PROFIT_TARGET"
            break
        if index == deadline:
            break

        best = max(best, high) if side == "LONG" else min(best, low)
        favorable_bps = ((best - entry) / entry * 10000.0) if side == "LONG" else ((entry - best) / entry * 10000.0)
        if hypothesis.trailing_activation_bps is not None and favorable_bps >= float(hypothesis.trailing_activation_bps):
            atr = float(bar["atr14"])
            if np.isfinite(atr) and atr > 0 and hypothesis.trailing_atr_mult is not None:
                candidate = best - hypothesis.trailing_atr_mult * atr if side == "LONG" else best + hypothesis.trailing_atr_mult * atr
                stop = max(stop, candidate) if side == "LONG" else min(stop, candidate)

        if hypothesis.time_failure_arm_bars is not None and (index - start + 1) >= int(hypothesis.time_failure_arm_bars):
            ema = float(bar["ema20"])
            adverse = (close < entry and close < ema) if side == "LONG" else (close > entry and close > ema)
            failure_streak = failure_streak + 1 if adverse else 0
            if failure_streak >= int(hypothesis.time_failure_persistence_bars) and index + 1 <= deadline:
                exit_index = index + 1
                exit_price = float(frame.iloc[exit_index]["open"])
                exit_reason = "TIME_THESIS_FAILURE"
                break

    actual_exit_time = frame.index[exit_index]
    gross_bps = _gross(side, entry, exit_price)
    funding_bps = _funding_pnl_bps(side, entry_time, actual_exit_time, funding_lookup)
    net_bps = gross_bps - BASE_COST_BPS + funding_bps
    baseline_funding = _funding_pnl_bps(side, entry_time, scheduled_exit_time, funding_lookup)
    baseline_net = float(row["gross_return_bps"]) - BASE_COST_BPS + baseline_funding
    return {
        "candidate_id": row["candidate_id"],
        "hypothesis": hypothesis.name,
        "family": hypothesis.family,
        "symbol": row["symbol"],
        "side": side,
        "signal_time": row.get("signal_time"),
        "entry_time": entry_time.isoformat(),
        "scheduled_exit_time": scheduled_exit_time.isoformat(),
        "exit_time": actual_exit_time.isoformat(),
        "entry_price": entry,
        "initial_stop_price": float(initial_stop),
        "final_stop_price": float(stop),
        "target_price": target,
        "exit_price": float(exit_price),
        "exit_reason": exit_reason,
        "bars_held": int(exit_index - start + 1),
        "gross_return_bps": float(gross_bps),
        "funding_pnl_bps": float(funding_bps),
        "fees_slippage_bps": BASE_COST_BPS,
        "net_return_bps": float(net_bps),
        "stress_net_return_bps": float(net_bps - STRESS_EXTRA_BPS),
        "baseline_net_return_bps": float(baseline_net),
        "delta_vs_baseline_bps": float(net_bps - baseline_net),
        **level_meta,
    }


def _summary(frame: pd.DataFrame, column: str = "net_return_bps") -> dict[str, Any]:
    values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy(dtype=float)
    wins, losses = values[values > 0], values[values < 0]
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_drawdown_bps": _max_drawdown_bps(values),
        "worst_trade_bps": float(values.min()) if len(values) else None,
        "win_rate_pct": float(100.0 * len(wins) / len(values)) if len(values) else None,
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["exit_time", "symbol"], kind="stable").reset_index(drop=True)
    end = pd.to_datetime(ordered["exit_time"], utc=True).max()
    start = pd.to_datetime(ordered["entry_time"], utc=True).min()
    holdout_start = start + (end - start) * 0.70
    holdout = ordered[pd.to_datetime(ordered["exit_time"], utc=True) >= holdout_start]
    recent = ordered[pd.to_datetime(ordered["exit_time"], utc=True) >= end - pd.Timedelta(days=120)]
    train = ordered[pd.to_datetime(ordered["exit_time"], utc=True) < holdout_start]
    folds = []
    for number, indexes in enumerate(np.array_split(np.arange(len(ordered)), 6), start=1):
        sample = ordered.iloc[indexes]
        folds.append(
            {
                "fold": number,
                **_summary(sample),
                "net_exit_alpha_bps": float(sample["delta_vs_baseline_bps"].sum()),
            }
        )
    baseline_positive = ordered["baseline_net_return_bps"] > 0
    baseline_negative = ordered["baseline_net_return_bps"] < 0
    delta = ordered["delta_vs_baseline_bps"]
    contributions = delta[delta > 0].sort_values(ascending=False)
    positive_total = float(contributions.sum())
    return {
        "full": _summary(ordered),
        "train70": _summary(train),
        "holdout30": _summary(holdout),
        "recent120": _summary(recent),
        "stress": _summary(ordered, "stress_net_return_bps"),
        "positive_folds": int(sum(item["net_return_bps"] > 0 for item in folds)),
        "positive_exit_alpha_folds": int(sum(item["net_exit_alpha_bps"] > 0 for item in folds)),
        "folds": folds,
        "exit_reasons": {str(key): int(value) for key, value in ordered["exit_reason"].value_counts().items()},
        "loser_bps_saved": float(delta[baseline_negative & (delta > 0)].sum()),
        "loser_bps_harmed": float(delta[baseline_negative & (delta < 0)].sum()),
        "winner_bps_improved": float(delta[baseline_positive & (delta > 0)].sum()),
        "winner_bps_sacrificed": float(delta[baseline_positive & (delta < 0)].sum()),
        "net_exit_alpha_bps": float(delta.sum()),
        "train_net_exit_alpha_bps": float(train["delta_vs_baseline_bps"].sum()),
        "holdout_net_exit_alpha_bps": float(holdout["delta_vs_baseline_bps"].sum()),
        "recent120_net_exit_alpha_bps": float(recent["delta_vs_baseline_bps"].sum()),
        "top1_positive_contribution_pct": float(100.0 * contributions.iloc[:1].sum() / positive_total) if positive_total > 0 else None,
        "top3_positive_contribution_pct": float(100.0 * contributions.iloc[:3].sum() / positive_total) if positive_total > 0 else None,
        "stop_coverage_pct": float(100.0 * ordered["initial_stop_price"].notna().mean()),
        "max_initial_stop_distance_bps": float(ordered["initial_stop_distance_bps"].max()),
    }


def _passes(metrics: Mapping[str, Any]) -> bool:
    return bool(
        metrics["stop_coverage_pct"] == 100.0
        and metrics["full"]["net_return_bps"] > 0
        and metrics["full"]["profit_factor"] is not None
        and metrics["full"]["profit_factor"] >= 1.20
        and metrics["recent120"]["net_return_bps"] > 0
        and metrics["holdout30"]["net_return_bps"] > 0
        and metrics["stress"]["net_return_bps"] > 0
        and metrics["positive_folds"] >= 5
        and metrics["max_initial_stop_distance_bps"] <= 650.0 + 1e-6
    )


def _profit_exit_passes(metrics: Mapping[str, Any]) -> bool:
    """An exit can only claim profit optimization if it beats frozen timing."""
    return bool(
        metrics["stop_coverage_pct"] == 100.0
        and metrics["full"]["net_return_bps"] > 0.0
        and metrics["holdout30"]["net_return_bps"] > 0.0
        and metrics["recent120"]["net_return_bps"] > 0.0
        and metrics["stress"]["net_return_bps"] > 0.0
        and metrics["max_initial_stop_distance_bps"] <= 2000.0 + 1e-6
        and metrics["net_exit_alpha_bps"] > 1.0
        and metrics["train_net_exit_alpha_bps"] > 1.0
        and metrics["holdout_net_exit_alpha_bps"] > 1.0
        and metrics["positive_exit_alpha_folds"] >= 4
    )


def _profit_preservation_passes(metrics: Mapping[str, Any]) -> bool:
    baseline = metrics["full"]["net_return_bps"] - metrics["net_exit_alpha_bps"]
    retained = metrics["full"]["net_return_bps"] / baseline if baseline > 0.0 else 0.0
    return bool(
        metrics["stop_coverage_pct"] == 100.0
        and retained >= 0.95
        and metrics["train70"]["net_return_bps"] > 0.0
        and metrics["holdout30"]["net_return_bps"] > 0.0
        and metrics["recent120"]["net_return_bps"] > 0.0
        and metrics["stress"]["net_return_bps"] > 0.0
        and metrics["positive_folds"] >= 5
        and metrics["max_initial_stop_distance_bps"] <= 2000.0 + 1e-6
    )


def _preferred(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [row for row in rows if row["gates_pass"]]
    if not eligible:
        return None
    # Select with pre-holdout information only. Holdout remains a pass/fail
    # gate and cannot rank the surviving configurations.
    frame = pd.DataFrame(
        [
            {
                "name": row["hypothesis"]["name"],
                "net": row["metrics"]["train70"]["net_return_bps"],
                "dd": row["metrics"]["train70"]["max_drawdown_bps"],
                "pf": row["metrics"]["train70"]["profit_factor"] or 0.0,
                "worst": row["metrics"]["train70"]["worst_trade_bps"],
            }
            for row in eligible
        ]
    )
    # Net/DD efficiency avoids the rank-sum pathology where a tiny worst-loss
    # improvement can outweigh tens of thousands of bps of sacrificed alpha.
    # PF is a deterministic tie-breaker; holdout is deliberately absent.
    frame["train_net_per_dd"] = frame["net"] / frame["dd"].clip(lower=1.0)
    selected_name = str(
        frame.sort_values(["train_net_per_dd", "net", "pf", "worst"], ascending=[False, False, False, False]).iloc[0]["name"]
    )
    return next(row for row in eligible if row["hypothesis"]["name"] == selected_name)


def run(profile_path: Path = DEFAULT_PROFILE) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, str]:
    profile = _profile(profile_path)
    frames: dict[str, pd.DataFrame] = {}
    data_lineage: dict[str, Any] = {}
    funding = {symbol: _funding_lookup(symbol) for symbol in ("BTC", "ETH", "SOL")}
    for symbol in ("BTC", "ETH", "SOL"):
        frames[symbol], data_lineage[symbol] = _load_1h(symbol)
    summary_rows: list[dict[str, Any]] = []
    trade_ledgers: list[pd.DataFrame] = []
    candidate_reports: list[dict[str, Any]] = []
    for candidate_id, source_spec in profile["candidate_ledgers"].items():
        source, source_lineage = _load_candidate_ledger(candidate_id, source_spec)
        results: list[dict[str, Any]] = []
        for hypothesis in HYPOTHESES[candidate_id]:
            ledger = pd.DataFrame(
                [
                    _simulate(row, frames[str(row["symbol"])], funding[str(row["symbol"])], hypothesis)
                    for row in source.to_dict("records")
                ]
            ).sort_values(["exit_time", "symbol"], kind="stable").reset_index(drop=True)
            metrics = _evaluate(ledger)
            passed = _passes(metrics)
            profit_passed = _profit_exit_passes(metrics)
            preservation_passed = _profit_preservation_passes(metrics)
            result = {
                "hypothesis": asdict(hypothesis),
                "metrics": metrics,
                "risk_overlay_gates_pass": passed,
                "profit_exit_gates_pass": profit_passed,
                "profit_preservation_gates_pass": preservation_passed,
                "gates_pass": passed,
            }
            results.append(result)
            ledger["gates_pass"] = passed
            trade_ledgers.append(ledger)
            summary_rows.append(
                {
                    "candidate_id": candidate_id,
                    "hypothesis": hypothesis.name,
                    "family": hypothesis.family,
                    "gates_pass": passed,
                    "risk_overlay_gates_pass": passed,
                    "profit_exit_gates_pass": profit_passed,
                    "profit_preservation_gates_pass": preservation_passed,
                    "alpha_retained_pct": 100.0 * metrics["full"]["net_return_bps"] / (metrics["full"]["net_return_bps"] - metrics["net_exit_alpha_bps"]),
                    "full_net_bps": metrics["full"]["net_return_bps"],
                    "full_pf": metrics["full"]["profit_factor"],
                    "full_max_dd_bps": metrics["full"]["max_drawdown_bps"],
                    "worst_trade_bps": metrics["full"]["worst_trade_bps"],
                    "recent120_net_bps": metrics["recent120"]["net_return_bps"],
                    "holdout30_net_bps": metrics["holdout30"]["net_return_bps"],
                    "stress_net_bps": metrics["stress"]["net_return_bps"],
                    "positive_folds": metrics["positive_folds"],
                    "net_exit_alpha_bps": metrics["net_exit_alpha_bps"],
                    "train_net_exit_alpha_bps": metrics["train_net_exit_alpha_bps"],
                    "holdout_net_exit_alpha_bps": metrics["holdout_net_exit_alpha_bps"],
                    "positive_exit_alpha_folds": metrics["positive_exit_alpha_folds"],
                    "loser_bps_saved": metrics["loser_bps_saved"],
                    "winner_bps_sacrificed": metrics["winner_bps_sacrificed"],
                    "max_stop_distance_bps": metrics["max_initial_stop_distance_bps"],
                }
            )
        preferred = _preferred(results)
        strict_profit = [row for row in results if row["profit_exit_gates_pass"]]
        selected_profit = (
            max(strict_profit, key=lambda row: row["metrics"]["train_net_exit_alpha_bps"])
            if strict_profit
            else None
        )
        candidate_reports.append(
            {
                "candidate_id": candidate_id,
                "source": source_lineage,
                "hypotheses": results,
                "preferred_for_risk_replay": preferred,
                "profit_exit_candidates": strict_profit,
                "profit_preserving_candidates": [row for row in results if row["profit_preservation_gates_pass"]],
                "profit_engine": {
                    "mode": "CAUSAL_OVERLAY" if selected_profit else "SOURCE_MAX_TIME_CONTROL",
                    "hypothesis": selected_profit["hypothesis"]["name"] if selected_profit else "SOURCE_MAX_TIME",
                    "net_exit_alpha_bps": selected_profit["metrics"]["net_exit_alpha_bps"] if selected_profit else 0.0,
                    "reason": "strict train+holdout+fold exit-alpha pass" if selected_profit else "no tested overlay beat the frozen horizon robustly",
                },
                "decision": "RISK_OVERLAY_ONLY_PROFIT_RESEARCH_MORE" if preferred else "RESEARCH_MORE_NO_RISK_OVERLAY",
            }
        )
    summary = pd.DataFrame(summary_rows)
    ledger = pd.concat(trade_ledgers, ignore_index=True)
    passed_candidates = sum(item["preferred_for_risk_replay"] is not None for item in candidate_reports)
    profit_passed_candidates = sum(bool(item["profit_exit_candidates"]) for item in candidate_reports)
    preservation_passed_candidates = sum(bool(item["profit_preserving_candidates"]) for item in candidate_reports)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "FIVE_STRATEGY_CANDIDATE_SPECIFIC_EXIT_ENGINES",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "contract": {
            "frozen": ["signal", "entry_time", "regime", "scheduled_exit"],
            "cost_bps_round_trip": BASE_COST_BPS,
            "stress_extra_bps": STRESS_EXTRA_BPS,
            "dual_hit": "stop_first",
            "gap_stop": "adverse_open",
            "selection": "pre-holdout rank only; holdout/recent/stress/WF are gates",
            "maximum_initial_stop_bps": 650.0,
        },
        "candidate_count": len(candidate_reports),
        "candidate_exit_pass_count": passed_candidates,
        "risk_overlay_pass_count": passed_candidates,
        "profit_exit_pass_count": profit_passed_candidates,
        "profit_preservation_pass_count": preservation_passed_candidates,
        "decision": "PROFIT_EXIT_RESEARCH_COMPLETE" if profit_passed_candidates == len(candidate_reports) else "RISK_OVERLAY_PASS_PROFIT_EXIT_RESEARCH_MORE",
        "candidates": candidate_reports,
        "data_lineage": data_lineage,
        "artifacts": {},
    }
    lines = [
        "# Five-strategy candidate-specific exit engines",
        "",
        f"Decision: **{report['decision']}** ({passed_candidates}/{len(candidate_reports)} risk overlay; {profit_passed_candidates}/{len(candidate_reports)} positive exit alpha)",
        "",
        "| Candidate | Profit engine | Exit alpha | Risk-overlay candidates |",
        "|---|---|---:|---:|",
    ]
    for item in candidate_reports:
        engine = item["profit_engine"]
        lines.append(
            f"| `{item['candidate_id']}` | `{engine['hypothesis']}` | {engine['net_exit_alpha_bps']:,.0f} | "
            f"{len(item['profit_preserving_candidates'])} |"
        )
    lines.extend(
        [
            "",
            "Bu seçimler kâr-optimum exit değildir. Frozen max-time'a göre pozitif exit alpha üretmeyen varyant yalnız risk overlay olarak etiketlenir.",
            "Risk replay çıktısı profit-exit kapısı geçmeden shadow/live profili sayılmaz.",
            "",
        ]
    )
    return report, summary, ledger, "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE))
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report, summary, ledger, markdown = run(Path(args.profile).resolve())
    paths = {"json": Path(args.save).resolve(), "csv": Path(args.csv).resolve(), "ledger": Path(args.ledger).resolve(), "markdown": Path(args.markdown).resolve()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths["csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    ledger.to_csv(paths["ledger"], index=False, encoding="utf-8-sig", float_format="%.12g")
    paths["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items() if key != "json"}
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "candidate_exit_pass_count": report["candidate_exit_pass_count"], "artifacts": {key: str(value) for key, value in paths.items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
