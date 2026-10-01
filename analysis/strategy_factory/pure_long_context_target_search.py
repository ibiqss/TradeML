# -*- coding: utf-8 -*-
"""Context-first pure long target search for SOL/BTC/ETH 1h.

The first pure-long search showed that OHLCV + aggTrade motifs do not approach
the +200% unlevered per-coin target once converted to non-overlapping trades.
This lab adds futures context and cross-asset context before giving up on the
long side:

- premium/funding discount pressure,
- sell absorption under discounted perp context,
- cross-asset tailwind while the coin lags,
- post-flush reclaim with context confirmation.

Research-only. No live configs, approved strategies, or strategy candidates.
"""

from __future__ import annotations

import argparse
import itertools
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
from analysis.strategy_factory.pure_long_target_search import (  # noqa: E402
    EXIT_MODELS,
    INITIAL_CAPITAL,
    RECENT_DAYS,
    HOLDOUT_DAYS,
    TARGET_RETURN_PCT,
    _apply_delay,
    _forward_net_bps,
    _monte_carlo,
    _period_trades,
    _stress_trades,
    _summarize_trades,
    _walk_forward,
    _fill_prices,
    controls_for_signal,
    run_mixed_non_overlap_backtest,
    run_non_overlap_backtest,
)
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
DELAY_GRID = (0, 1, 2, 3, 4, 6, 8)
EXIT_GRID = (8, 12, 16, 20, 24, 32, 48)
TOP_BACKTEST_PER_SYMBOL = 28

_FRAME_CACHE: dict[str, pd.DataFrame] = {}


@dataclass(frozen=True)
class ContextLongMotif:
    name: str
    mechanism: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out.sort_index()


def _load(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _join_asof(left: pd.DataFrame, right: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if right.empty:
        for col in cols:
            left[col] = np.nan
        return left
    left_index = left.index.copy()
    lhs = left.reset_index(names="timestamp")
    rhs = right.reset_index(names="timestamp")[["timestamp", *cols]]
    # pandas 3 requires identical timezone and datetime resolution for
    # merge_asof.  Treat naive source timestamps as UTC (the surrounding
    # loader already uses UTC-naive frames), convert aware values to UTC, and
    # use one ns-resolution dtype without shifting any event in time.
    for frame in (lhs, rhs):
        frame["timestamp"] = (
            pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
            .dt.tz_localize(None)
            .astype("datetime64[ns]")
        )
    order_col = "__asof_left_order__"
    lhs[order_col] = np.arange(len(lhs), dtype=np.int64)
    lhs = lhs.sort_values(["timestamp", order_col], kind="mergesort")
    rhs = rhs.sort_values("timestamp", kind="mergesort")
    joined = pd.merge_asof(lhs, rhs, on="timestamp", direction="backward")
    joined = joined.sort_values(order_col, kind="mergesort").set_index("timestamp")
    joined = joined.drop(columns=order_col)
    # Keep the caller's original row order/index values, matching the old
    # reindex-based projection while allowing normalized merge keys.
    joined.index = left_index
    joined.index.name = "timestamp"
    return joined


def _zscore(series: pd.Series, window: int = 96) -> pd.Series:
    mean = series.rolling(window, min_periods=max(20, window // 2)).mean().shift(1)
    std = series.rolling(window, min_periods=max(20, window // 2)).std().shift(1)
    return (series - mean) / std.replace(0.0, np.nan)


def context_frame(symbol: str) -> pd.DataFrame:
    if symbol in _FRAME_CACHE:
        return _FRAME_CACHE[symbol]
    frame = build_asset_frame(symbol).sort_index().copy()
    futures_dir = Path("data/futures_context")
    key = f"{symbol}USDT"

    premium = _index(_load(futures_dir / f"{key}_premium_index_1h.parquet"))
    if not premium.empty:
        frame = _join_asof(frame, premium[["premium_index_close"]], ["premium_index_close"])
    else:
        frame["premium_index_close"] = np.nan
    frame["premium_bps"] = pd.to_numeric(frame["premium_index_close"], errors="coerce") * 10000.0
    frame["premium_z96"] = _zscore(frame["premium_bps"], 96)
    frame["premium_delta4"] = frame["premium_bps"].diff(4)
    frame["premium_delta8"] = frame["premium_bps"].diff(8)

    funding = _index(_load(futures_dir / f"{key}_funding.parquet"))
    if not funding.empty:
        frame = _join_asof(frame, funding[["funding_rate"]], ["funding_rate"])
    else:
        frame["funding_rate"] = np.nan
    frame["funding_rate_bps"] = pd.to_numeric(frame["funding_rate"], errors="coerce") * 10000.0
    frame["funding_z30"] = _zscore(frame["funding_rate_bps"], 30)
    frame["funding_negative_3"] = frame["funding_rate_bps"].lt(0).rolling(3, min_periods=3).sum().eq(3)

    mark = _index(_load(futures_dir / f"{key}_mark_price_1h.parquet"))
    index_price = _index(_load(futures_dir / f"{key}_index_price_1h.parquet"))
    mark_col = "close" if "close" in mark.columns else None
    index_col = "close" if "close" in index_price.columns else None
    if mark_col is not None:
        mark = mark.rename(columns={mark_col: "mark_price_close"})
        frame = _join_asof(frame, mark[["mark_price_close"]], ["mark_price_close"])
    else:
        frame["mark_price_close"] = np.nan
    if index_col is not None:
        index_price = index_price.rename(columns={index_col: "index_price_close"})
        frame = _join_asof(frame, index_price[["index_price_close"]], ["index_price_close"])
    else:
        frame["index_price_close"] = np.nan
    frame["mark_index_basis_bps"] = (
        (pd.to_numeric(frame["mark_price_close"], errors="coerce") - pd.to_numeric(frame["index_price_close"], errors="coerce"))
        / pd.to_numeric(frame["index_price_close"], errors="coerce").replace(0.0, np.nan)
        * 10000.0
    )
    frame["basis_z96"] = _zscore(frame["mark_index_basis_bps"], 96)
    frame["basis_delta4"] = frame["mark_index_basis_bps"].diff(4)

    frame["ema21"] = frame["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    frame["ema55"] = frame["close"].ewm(span=55, adjust=False, min_periods=55).mean()
    frame["ema200"] = frame["close"].ewm(span=200, adjust=False, min_periods=200).mean()
    frame["ret4_bps"] = frame["close"].pct_change(4) * 10000.0
    frame["ret16_bps"] = frame["close"].pct_change(16) * 10000.0
    frame["range_expansion"] = frame["range"] / frame["range"].rolling(20, min_periods=5).mean()
    rng20 = (frame["high20_prev"] - frame["low20_prev"]).replace(0.0, np.nan)
    frame["position20"] = (frame["close"] - frame["low20_prev"]) / rng20
    frame["mid20"] = (frame["high20_prev"] + frame["low20_prev"]) / 2.0

    others = [item for item in SYMBOLS if item != symbol]
    basket_parts = []
    for other in others:
        other_frame = build_asset_frame(other).sort_index()
        basket_parts.append(other_frame["close"].pct_change(4).reindex(frame.index).ffill() * 10000.0)
    frame["basket_ret4_bps"] = pd.concat(basket_parts, axis=1).mean(axis=1)
    frame["relative_ret4_bps"] = frame["ret4_bps"] - frame["basket_ret4_bps"]
    frame["relative_ret16_bps"] = frame["ret16_bps"] - (
        pd.concat(
            [
                build_asset_frame(other).sort_index()["close"].pct_change(16).reindex(frame.index).ffill() * 10000.0
                for other in others
            ],
            axis=1,
        ).mean(axis=1)
    )
    frame["relative_z96"] = _zscore(frame["relative_ret16_bps"], 96)
    frame["premium_cross_up_neg1"] = (frame["premium_z96"].shift(1) <= -1.0) & (frame["premium_z96"] > -1.0)
    frame["delta3_prev"] = frame["delta_ratio"].rolling(3, min_periods=3).sum().shift(1)
    frame["higher_low_4"] = frame["low"] > frame["low"].rolling(4, min_periods=4).min().shift(1)
    frame["ema21_reclaim"] = (frame["close"].shift(1) <= frame["ema21"].shift(1)) & (frame["close"] > frame["ema21"])
    _FRAME_CACHE[symbol] = frame
    return frame


def context_long_motifs() -> tuple[ContextLongMotif, ...]:
    return (
        ContextLongMotif(
            "premium_discount_reclaim_long",
            "Perp trades at a discount, premium starts improving, and price is not breaking down.",
            lambda f: (f["premium_z96"] <= -1.0)
            & (f["premium_delta4"] > 0)
            & (f["close_location"] >= 0.45)
            & (f["taker_buy_ratio"] >= 0.48),
        ),
        ContextLongMotif(
            "premium_extreme_discount_flow_long",
            "Deep perp discount plus non-negative flow suggests panic shorts are losing pressure.",
            lambda f: (f["premium_z96"] <= -1.5)
            & (f["delta_ratio"] >= -0.03)
            & (f["close_location"] >= 0.50),
        ),
        ContextLongMotif(
            "funding_discount_squeeze_long",
            "Negative funding shorts pay while premium improves and price holds above EMA55.",
            lambda f: (f["funding_rate_bps"] < 0)
            & (f["premium_delta4"] > 0)
            & (f["close"] > f["ema55"])
            & (f["close_location"] >= 0.45),
        ),
        ContextLongMotif(
            "funding_negative_absorption_long",
            "Negative-funding shorts plus lower sweep/reclaim marks potential squeeze fuel.",
            lambda f: f["funding_negative_3"]
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close_location"] >= 0.55),
        ),
        ContextLongMotif(
            "premium_sell_absorption_long",
            "Perp discount and large sell flow fail to hold a lower-range breakdown.",
            lambda f: (f["premium_z96"] <= -0.5)
            & (f["agg_large_sell_quote_10k"] > f["sell_p90_10k_240"])
            & (f["large_delta_ratio_10k"] < -0.03)
            & (
                ((f["low"] < f["low20_prev"]) & (f["close"] > f["low20_prev"]))
                | ((f["low"] < f["low50_prev"]) & (f["close"] > f["low50_prev"]))
                | ((f["low"] < f["prev_low"]) & (f["close"] > f["prev_low"]))
            )
            & (f["close_location"] >= 0.55),
        ),
        ContextLongMotif(
            "cross_asset_tailwind_lag_reclaim_long",
            "BTC/ETH/SOL basket is rising while this coin lags and starts reclaiming.",
            lambda f: (f["basket_ret4_bps"] > 40.0)
            & (f["relative_z96"] <= -0.75)
            & (f["close_location"] >= 0.55)
            & (f["taker_buy_ratio"] >= 0.48),
        ),
        ContextLongMotif(
            "cross_asset_tailwind_lower_reclaim_long",
            "Cross-asset tailwind plus local lower sweep/reclaim.",
            lambda f: (f["basket_ret4_bps"] > 25.0)
            & (f["relative_ret16_bps"] < 0.0)
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close_location"] >= 0.55),
        ),
        ContextLongMotif(
            "discounted_calm_lower_reversion_long",
            "Quiet lower-zone stretch under non-rich premium snaps back.",
            lambda f: (f["premium_z96"] <= 0.25)
            & (f["position20"] <= 0.35)
            & (f["range_expansion"] <= 1.10)
            & (f["close_location"] >= 0.45),
        ),
        ContextLongMotif(
            "premium_cross_recovery_long",
            "Deep perp discount crosses back above its negative extreme while price closes constructively.",
            lambda f: f["premium_cross_up_neg1"]
            & (f["premium_delta4"] > 0)
            & (f["close_location"] >= 0.50)
            & (f["taker_buy_ratio"] >= 0.48),
        ),
        ContextLongMotif(
            "premium_discount_delta_flip_long",
            "Discounted perp context persists while prior sell pressure flips into positive delta.",
            lambda f: (f["premium_z96"] <= -0.75)
            & (f["delta3_prev"] <= -0.20)
            & (f["delta_ratio"] > 0.0)
            & (f["close_location"] >= 0.55),
        ),
        ContextLongMotif(
            "premium_discount_ema21_reclaim_long",
            "Discounted perp price reclaims EMA21 with a constructive close.",
            lambda f: (f["premium_z96"] <= -0.75)
            & f["ema21_reclaim"]
            & (f["close_location"] >= 0.55)
            & (f["taker_buy_ratio"] >= 0.48),
        ),
        ContextLongMotif(
            "premium_discount_higher_low_tailwind_long",
            "Discounted coin forms a higher low while the cross-asset basket has positive impulse.",
            lambda f: (f["premium_z96"] <= -0.75)
            & f["higher_low_4"]
            & (f["basket_ret4_bps"] > 20.0)
            & (f["close_location"] >= 0.50),
        ),
        ContextLongMotif(
            "premium_panic_no_sell_followthrough_long",
            "Extreme perp discount lacks confirming large-seller followthrough and closes off the low.",
            lambda f: (f["premium_z96"] <= -1.50)
            & (f["large_delta_ratio_10k"] >= -0.02)
            & (f["delta_ratio"] >= -0.03)
            & (f["close_location"] >= 0.55),
        ),
        ContextLongMotif(
            "funding_pressure_premium_turn_long",
            "Negative funding pressure remains while premium and delta turn upward.",
            lambda f: (f["funding_rate_bps"] < 0.0)
            & (f["premium_z96"] <= -0.50)
            & (f["premium_delta4"] > 0.0)
            & (f["delta_ratio"] > 0.0)
            & (f["close_location"] >= 0.50),
        ),
        ContextLongMotif(
            "basis_discount_reclaim_long",
            "Mark price trades below index on a z-score basis, then basis and price start recovering.",
            lambda f: (f["basis_z96"] <= -1.0)
            & (f["basis_delta4"] > 0.0)
            & (f["close_location"] >= 0.50)
            & (f["taker_buy_ratio"] >= 0.48),
        ),
        ContextLongMotif(
            "basis_panic_no_sell_followthrough_long",
            "Extreme mark-index discount lacks confirming sell flow and closes constructively.",
            lambda f: (f["basis_z96"] <= -1.50)
            & (f["delta_ratio"] >= -0.03)
            & (f["large_delta_ratio_10k"] >= -0.02)
            & (f["close_location"] >= 0.55),
        ),
        ContextLongMotif(
            "dual_discount_reclaim_long",
            "Premium and mark-index basis are both discounted while both spreads begin normalizing.",
            lambda f: (f["premium_z96"] <= -0.75)
            & (f["basis_z96"] <= -0.75)
            & (f["premium_delta4"] > 0.0)
            & (f["basis_delta4"] > 0.0)
            & (f["close_location"] >= 0.50),
        ),
    )


def _profit_factor(values: pd.Series) -> float | None:
    wins = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    if losses <= 0:
        return None
    return wins / losses


def _event_stats(values: pd.Series) -> dict[str, Any]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return {
            "events": 0,
            "return_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "avg_bps": None,
        }
    return {
        "events": int(len(clean)),
        "return_pct": float(clean.sum() / 100.0),
        "profit_factor": _profit_factor(clean),
        "win_rate": float((clean > 0).mean()),
        "avg_bps": float(clean.mean()),
    }


def screen_context_candidates(frame: pd.DataFrame, symbol: str) -> list[dict[str, Any]]:
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    forward_cache = {exit_bars: _forward_net_bps(frame, exit_bars) for exit_bars in EXIT_GRID}
    rows: list[dict[str, Any]] = []
    for motif in context_long_motifs():
        base = motif.fn(frame).fillna(False).astype(bool)
        for delay in DELAY_GRID:
            signal = _apply_delay(base, delay)
            if int((signal & (frame.index >= recent_start)).sum()) < 8:
                continue
            for exit_bars in EXIT_GRID:
                pnl = forward_cache[exit_bars].reindex(frame.index[signal]).dropna()
                recent = _event_stats(pnl[pnl.index >= recent_start])
                holdout = _event_stats(pnl[pnl.index >= holdout_start])
                if recent["events"] < 12 or recent["return_pct"] <= 0 or (recent["profit_factor"] or 0.0) < 1.05:
                    continue
                score = (
                    recent["return_pct"] * 100.0
                    + holdout["return_pct"] * 35.0
                    + ((recent["profit_factor"] or 0.0) - 1.0) * 100.0
                )
                rows.append(
                    {
                        "symbol": symbol,
                        "motif": motif.name,
                        "mechanism": motif.mechanism,
                        "delay_bars": int(delay),
                        "exit_bars": int(exit_bars),
                        "event_screen": {
                            "recent_180d": recent,
                            "recent_120d": holdout,
                        },
                        "score": float(score),
                    }
                )
    rows.sort(key=lambda row: row["score"], reverse=True)
    return rows


def select_backtest_candidates(screened: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = list(screened[:12])
    by_motif: dict[str, int] = {}
    for row in screened:
        count = by_motif.get(row["motif"], 0)
        if count >= 2:
            continue
        selected.append(row)
        by_motif[row["motif"]] = count + 1
    # Preserve the strongest discovered SOL seed even if event-screen ranking
    # moves slightly when new motifs are added.
    frozen = next(
        (
            row
            for row in screened
            if row["symbol"] == "SOL"
            and row["motif"] == "premium_discount_reclaim_long"
            and row["delay_bars"] == 3
            and row["exit_bars"] == 48
        ),
        None,
    )
    if frozen is not None:
        selected.insert(0, frozen)
    deduped = []
    seen = set()
    for row in selected:
        key = (row["motif"], row["delay_bars"], row["exit_bars"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped[:TOP_BACKTEST_PER_SYMBOL]


def signal_for(frame: pd.DataFrame, motif_name: str, delay: int) -> pd.Series:
    motif = {item.name: item for item in context_long_motifs()}[motif_name]
    return _apply_delay(motif.fn(frame).fillna(False).astype(bool), delay)


def evaluate_signal(
    frame: pd.DataFrame,
    symbol: str,
    motif: ContextLongMotif,
    delay: int,
    exit_bars: int,
    exit_model: str,
    *,
    run_heavy: bool = False,
) -> dict[str, Any]:
    signal = _apply_delay(motif.fn(frame).fillna(False).astype(bool), delay)
    trades = run_non_overlap_backtest(frame, signal, exit_bars, exit_model=exit_model)
    recent = _period_trades(trades, RECENT_DAYS)
    holdout = _period_trades(trades, HOLDOUT_DAYS)
    stress = _period_trades(_stress_trades(trades), RECENT_DAYS)
    row = {
        "symbol": symbol,
        "candidate_type": "single_context_long",
        "motif": motif.name,
        "mechanism": motif.mechanism,
        "delay_bars": delay,
        "exit_bars": exit_bars,
        "exit_model": exit_model,
        "non_overlap": {
            "full": _summarize_trades(trades),
            "recent_180d": _summarize_trades(recent),
            "recent_120d": _summarize_trades(holdout),
            "stress_180d_extra_20bps": _summarize_trades(stress),
            "walk_forward_recent": _walk_forward(recent) if run_heavy else {"status": "NOT_RUN_FAST_SCAN"},
            "monte_carlo_recent": _monte_carlo(recent) if run_heavy else {"status": "NOT_RUN_FAST_SCAN", "runs": 0},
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
    controls = row.get("controls", {})
    if recent["trades"] < 50:
        return "KILL_SAMPLE_LT_50"
    if recent["return_pct"] >= TARGET_RETURN_PCT:
        if (
            (recent["profit_factor"] or 0.0) >= 1.20
            and holdout["return_pct"] > 0
            and stress["return_pct"] > 0
            and wf["status"] == "PASS"
            and mc["status"] == "PASS"
            and controls.get("status") == "PASS"
        ):
            return "TARGET_200_VALIDATION_READY_RESEARCH_ONLY"
        return "TARGET_200_RESEARCH_MORE_GATES_FAIL"
    if recent["return_pct"] > 0 and (recent["profit_factor"] or 0.0) >= 1.20:
        return "WATCHLIST_BELOW_200"
    return "KILL_NO_LONG_EDGE"


def add_controls(frame: pd.DataFrame, row: dict[str, Any]) -> dict[str, Any]:
    signal = signal_for(frame, row["motif"], int(row["delay_bars"]))
    trades = run_non_overlap_backtest(frame, signal, int(row["exit_bars"]), exit_model=str(row["exit_model"]))
    recent = _period_trades(trades, RECENT_DAYS)
    out = dict(row)
    out["non_overlap"] = dict(row["non_overlap"])
    out["non_overlap"]["walk_forward_recent"] = _walk_forward(recent)
    out["non_overlap"]["monte_carlo_recent"] = _monte_carlo(recent)
    out["controls"] = controls_for_signal(frame, signal, int(row["exit_bars"]), recent, exit_model=str(row["exit_model"]))
    out["decision"] = classify(out)
    return out


def _component_name(row: dict[str, Any]) -> str:
    return f"{row['motif']}::d{row['delay_bars']}::x{row['exit_bars']}::{row['exit_model']}"


def run_context_mixed_backtest(
    frame: pd.DataFrame,
    components: list[dict[str, Any]],
    *,
    shift: int = 0,
    signal_overrides: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    prepared = []
    for row in components:
        name = _component_name(row)
        signal = (
            signal_overrides[name]
            if signal_overrides is not None and name in signal_overrides
            else signal_for(frame, row["motif"], int(row["delay_bars"])).shift(shift)
        )
        prepared.append(
            {
                "name": name,
                "signal": signal.reindex(frame.index).fillna(False).astype(bool).to_numpy(),
                "exit_bars": int(row["exit_bars"]),
                "exit_model": str(row["exit_model"]),
            }
        )
    rows = []
    i = 0
    max_exit = max((item["exit_bars"] for item in prepared), default=1)
    while i < len(frame) - max_exit - 1:
        chosen = next((item for item in prepared if item["signal"][i]), None)
        if chosen is None:
            i += 1
            continue
        fill = _fill_prices(frame, i, chosen["exit_bars"], exit_model=chosen["exit_model"])
        if fill is None:
            break
        fill["component"] = chosen["name"]
        rows.append(fill)
        i = int(frame.index.get_loc(fill["exit_time"])) + 1
    return pd.DataFrame(rows)


def controls_for_context_union(
    frame: pd.DataFrame,
    components: list[dict[str, Any]],
    real_recent: pd.DataFrame,
    runs: int = 30,
) -> dict[str, Any]:
    real_return = _summarize_trades(real_recent)["return_pct"]
    shifted = {}
    better = []
    for shift in (-4, -2, -1, 1, 2, 4):
        trades = run_context_mixed_backtest(frame, components, shift=shift)
        stats = _summarize_trades(_period_trades(trades, RECENT_DAYS))
        shifted[str(shift)] = stats
        if stats["return_pct"] >= real_return:
            better.append(str(shift))

    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    eligible = frame.index[frame.index >= recent_start]
    counts = real_recent["component"].value_counts().to_dict() if "component" in real_recent else {}
    rng = np.random.default_rng(20260630)
    random_returns = []
    if len(eligible):
        for _ in range(runs):
            overrides = {}
            for component in components:
                name = _component_name(component)
                count = int(counts.get(name, 0))
                signal = pd.Series(False, index=frame.index)
                if count > 0 and len(eligible) > count:
                    sampled = rng.choice(eligible.to_numpy(), size=count, replace=False)
                    signal.loc[pd.to_datetime(sampled)] = True
                overrides[name] = signal
            trades = run_context_mixed_backtest(frame, components, signal_overrides=overrides)
            random_returns.append(_summarize_trades(_period_trades(trades, RECENT_DAYS))["return_pct"])
    random_s = pd.Series(random_returns, dtype=float)
    p90 = float(random_s.quantile(0.90)) if len(random_s) else None
    return {
        "status": "PASS" if not better and p90 is not None and real_return > p90 else "FAIL",
        "better_or_equal_shifted": better,
        "random_return_pct": {
            "p50": float(random_s.quantile(0.50)) if len(random_s) else None,
            "p90": p90,
            "p95": float(random_s.quantile(0.95)) if len(random_s) else None,
        },
        "shifted": shifted,
    }


def evaluate_context_unions(frame: pd.DataFrame, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    viable = [
        row
        for row in rows
        if row["non_overlap"]["recent_180d"]["return_pct"] > 0
        and (row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0) >= 1.10
    ]
    diverse = []
    seen = set()
    for row in viable:
        if row["motif"] in seen:
            continue
        seen.add(row["motif"])
        diverse.append(row)
    out = []
    for count in range(2, min(7, len(diverse)) + 1):
        selected = diverse[:count]
        trades = run_context_mixed_backtest(frame, selected)
        recent = _period_trades(trades, RECENT_DAYS)
        holdout = _period_trades(trades, HOLDOUT_DAYS)
        stress = _period_trades(_stress_trades(trades), RECENT_DAYS)
        row = {
            "symbol": selected[0]["symbol"],
            "candidate_type": f"context_priority_union_{count}",
            "motif": f"context_diverse_top_{count}",
            "mechanism": "Priority union of distinct context-long release triggers with one active position maximum.",
            "delay_bars": "mixed",
            "exit_bars": "mixed",
            "exit_model": "mixed",
            "components": [
                {
                    "motif": item["motif"],
                    "delay_bars": item["delay_bars"],
                    "exit_bars": item["exit_bars"],
                    "exit_model": item["exit_model"],
                }
                for item in selected
            ],
            "non_overlap": {
                "full": _summarize_trades(trades),
                "recent_180d": _summarize_trades(recent),
                "recent_120d": _summarize_trades(holdout),
                "stress_180d_extra_20bps": _summarize_trades(stress),
                "walk_forward_recent": _walk_forward(recent),
                "monte_carlo_recent": _monte_carlo(recent),
            },
            "controls": {"status": "NOT_RUN_CONTEXT_UNION_SCAN"},
            "component_counts_recent_180d": recent["component"].value_counts().to_dict() if "component" in recent else {},
        }
        row["decision"] = classify(row)
        out.append(row)
    if out:
        best = max(out, key=lambda row: row["non_overlap"]["recent_180d"]["return_pct"])
        components_by_name = {item["motif"]: item for item in diverse}
        selected = [components_by_name[item["motif"]] for item in best["components"] if item["motif"] in components_by_name]
        real_trades = run_context_mixed_backtest(frame, selected)
        recent = _period_trades(real_trades, RECENT_DAYS)
        best["controls"] = controls_for_context_union(frame, selected, recent)
        best["decision"] = classify(best)
    return out


def scan_symbol(symbol: str) -> dict[str, Any]:
    frame = context_frame(symbol)
    screened = screen_context_candidates(frame, symbol)
    motif_map = {item.name: item for item in context_long_motifs()}
    rows = []
    for candidate in select_backtest_candidates(screened):
        motif = motif_map[candidate["motif"]]
        for exit_model in EXIT_MODELS:
            row = evaluate_signal(
                frame,
                symbol,
                motif,
                int(candidate["delay_bars"]),
                int(candidate["exit_bars"]),
                exit_model,
                run_heavy=False,
            )
            row["event_screen"] = candidate["event_screen"]
            row["score"] = candidate["score"]
            recent = row["non_overlap"]["recent_180d"]
            if recent["trades"] < 12:
                continue
            if recent["return_pct"] <= 0 and (recent["profit_factor"] or 0.0) < 1.05:
                continue
            rows.append(row)
    rows.sort(
        key=lambda row: (
            row["non_overlap"]["recent_180d"]["return_pct"],
            row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    controlled = [add_controls(frame, row) for row in rows[:4]]
    rest = rows[4:30]
    unions = evaluate_context_unions(frame, rows[:60])
    evaluated = controlled + rest + unions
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
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "recent_start": (frame.index.max() - pd.Timedelta(days=RECENT_DAYS)).isoformat(),
        },
        "screened_top": screened[:30],
        "evaluated": evaluated[:30],
        "best": evaluated[0] if evaluated else None,
        "target_200_status": "HIT" if any(row["decision"] == "TARGET_200_VALIDATION_READY_RESEARCH_ONLY" for row in evaluated) else "NOT_HIT",
    }


def build_report(symbols: tuple[str, ...]) -> dict[str, Any]:
    rows = [scan_symbol(symbol) for symbol in symbols]
    return {
        "schema_version": "pure_long_context_target_search_v1",
        "report": "PURE_CONTEXT_LONG_TARGET_SEARCH_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target": {
            "side": "LONG_ONLY",
            "recent_days": RECENT_DAYS,
            "target_return_pct_unlevered_non_overlap": TARGET_RETURN_PCT,
            "symbols": list(symbols),
            "context": ["premium", "funding", "cross_asset_relative", "aggTrade absorption"],
        },
        "symbols": rows,
        "summary": {
            row["symbol"]: {
                "target_200_status": row["target_200_status"],
                "best_decision": row["best"]["decision"] if row["best"] else "NO_CANDIDATE",
                "best_candidate": row["best"]["motif"] if row["best"] else None,
                "best_recent_180d_return_pct": row["best"]["non_overlap"]["recent_180d"]["return_pct"] if row["best"] else 0.0,
                "best_recent_180d_trades": row["best"]["non_overlap"]["recent_180d"]["trades"] if row["best"] else 0,
                "best_recent_180d_pf": row["best"]["non_overlap"]["recent_180d"]["profit_factor"] if row["best"] else None,
                "best_stress_180d_return_pct": row["best"]["non_overlap"]["stress_180d_extra_20bps"]["return_pct"] if row["best"] else 0.0,
            }
            for row in rows
        },
        "direction_check": {
            "verdict": "CONTINUE_WITH_CONSTRAINTS",
            "is_this_still_the_right_direction": "Partly",
            "reason": "Context data is the correct next information set for long-only edge, but the +200 target remains unproven until non-overlap results hit it.",
            "stop_condition": "If context-long best candidates stay below 50% recent 180d, stop refining these motifs and move to new data/source.",
            "next_step": "Run per-symbol context search, then timing repair only for candidates above 50% or with clear shifted precursor evidence.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Context-first pure long target search")
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument("--save", default="analysis/reports/pure_long_context_target_search_report.json")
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
            f"ret180={row['best_recent_180d_return_pct']:.2f}% "
            f"trades={row['best_recent_180d_trades']} pf={row['best_recent_180d_pf']} "
            f"stress={row['best_stress_180d_return_pct']:.2f}%"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
