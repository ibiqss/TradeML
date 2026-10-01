# -*- coding: utf-8 -*-
"""Causal high-volatility SHORT continuation with a 15M limit execution.

Research-only.  A 1H zone is observed only after its candle has closed.  The
execution order starts at ``t + 1h`` and uses the previous *closed* 15M EMA20
and ATR16 to place a short limit above the market.  This module deliberately
does not create a blueprint, live config, or strategy candidate.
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

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    dynamic_cost_bps,
    summarize_pnl,
)
from analysis.strategy_factory.high_vol_causal_continuation_lab import (  # noqa: E402
    _features,
    _resample_15m,
)
from analysis.strategy_factory.sideways_absorption_long_short_lab import SYMBOLS  # noqa: E402


LOOKBACK_DAYS = 270
HORIZON_BARS = 32  # 8 hours on the 15M execution frame
ORDER_WINDOW_BARS = 16  # limit order can rest for up to 4 hours
ACTION_DELAY_BARS = 0  # immediately after the closed 1H candle (+1h)
LIMIT_BUFFER_ATR = 0.20
STOP_ATR = 1.50
TARGET_ATR = 2.50
COOLDOWN_BARS = 32
VALID_TIMING_OFFSETS = (0, 1, 4, 8, 16)
INVALID_PRE_ZONE_OFFSETS = (-16, -8, -4, -1)
RANDOM_RUNS = 1000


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


def _execution_frame(symbol: str, scope_start: pd.Timestamp) -> pd.DataFrame:
    frame = _resample_15m(symbol, scope_start).copy()
    frame["ema20"] = frame["close"].ewm(span=20, adjust=False, min_periods=10).mean()
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - frame["close"].shift()).abs(),
            (frame["low"] - frame["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    frame["atr16"] = true_range.rolling(16, min_periods=8).mean()
    return frame


def _zone_mask(hourly: pd.DataFrame, btc_hourly: pd.DataFrame) -> pd.Series:
    """Frozen, high-vol directional SHORT zone with a BTC context veto."""

    local = (
        hourly["atr_rank_240"].between(0.65, 0.94, inclusive="left")
        & (
            (hourly["efficiency96"] >= 0.20)
            | (hourly["close"].pct_change(96).abs() >= 0.08)
        )
        & (hourly["ema55"] < hourly["ema200"])
        & (hourly["close"] < hourly["ema55"])
        & (hourly["range_expansion20"] <= 2.0)
        & (hourly["close_location"] <= 0.65)
    )
    btc_context = (
        (btc_hourly["ema55"] < btc_hourly["ema200"])
        & (btc_hourly["close"] < btc_hourly["ema55"])
        & (btc_hourly["close"].pct_change(96) < -0.05)
    )
    return (local & btc_context.reindex(hourly.index).fillna(False)).fillna(False)


def _trade_table(
    hourly: pd.DataFrame,
    execution: pd.DataFrame,
    zone: pd.Series,
    *,
    offset_bars: int = ACTION_DELAY_BARS,
) -> pd.DataFrame:
    """Simulate causal limit orders and return an auditable trade table."""

    costs = dynamic_cost_bps(execution, HORIZON_BARS)
    previous_ema = execution["ema20"].shift(1)
    previous_atr = execution["atr16"].shift(1)
    rows: list[dict[str, Any]] = []
    last_cooldown_position = -10**9
    zone_index = hourly.index[zone.reindex(hourly.index).fillna(False).to_numpy()]

    for signal_time in zone_index:
        actionable = signal_time + pd.Timedelta(hours=1)
        start = actionable + pd.Timedelta(minutes=15 * offset_bars)
        start_pos = execution.index.searchsorted(start, side="left")
        if start_pos >= len(execution) or start_pos <= last_cooldown_position:
            continue

        atr = float(previous_atr.iloc[start_pos])
        level = float(previous_ema.iloc[start_pos]) + LIMIT_BUFFER_ATR * atr
        if not np.isfinite(level + atr) or atr <= 0:
            continue

        fill_pos: int | None = None
        end_pos = min(start_pos + ORDER_WINDOW_BARS, len(execution))
        for position in range(start_pos, end_pos):
            if float(execution["high"].iloc[position]) >= level:
                fill_pos = position
                break
        if fill_pos is None or fill_pos + HORIZON_BARS >= len(execution):
            continue

        stop = level + STOP_ATR * atr
        target = level - TARGET_ATR * atr
        exit_pos = fill_pos + HORIZON_BARS
        reason = "TIME"
        for position in range(fill_pos + 1, min(fill_pos + HORIZON_BARS + 1, len(execution))):
            # Conservative same-candle ordering: stop is checked first.
            if float(execution["high"].iloc[position]) >= stop:
                exit_pos = position
                reason = "STOP"
                break
            if float(execution["low"].iloc[position]) <= target:
                exit_pos = position
                reason = "TARGET"
                break

        pnl_bps = (
            (level - float(execution["close"].iloc[exit_pos])) / level * 10000.0
            - float(costs.iloc[fill_pos])
        )
        rows.append(
            {
                "time": execution.index[fill_pos],
                "source_time": signal_time,
                "entry_time": execution.index[fill_pos],
                "exit_time": execution.index[exit_pos],
                "entry_price": level,
                "pnl_bps": pnl_bps,
                "exit_reason": reason,
                "offset_bars": offset_bars,
            }
        )
        # Fixed cooldown avoids re-entering repeatedly during one impulse.
        last_cooldown_position = fill_pos + COOLDOWN_BARS

    return pd.DataFrame(rows)


def _pool(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = [table for table in tables.values() if not table.empty]
    if not rows:
        return pd.DataFrame(columns=["time", "pnl_bps"])
    return pd.concat(rows, ignore_index=True).sort_values("time")


def _periods(pnl: pd.Series) -> dict[str, Any]:
    if pnl.empty:
        empty = summarize_pnl(np.array([], dtype=float))
        return {"last_270d": empty, "last_120d": empty, "holdout_last_30pct": empty}
    end = pnl.index.max()
    holdout_start = pnl.index.min() + (end - pnl.index.min()) * 0.70
    return {
        "last_270d": summarize_pnl(pnl.to_numpy(dtype=float)),
        "last_120d": summarize_pnl(
            pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)
        ),
        "holdout_last_30pct": summarize_pnl(
            pnl[pnl.index >= holdout_start].to_numpy(dtype=float)
        ),
    }


def _random_controls(
    executions: dict[str, pd.DataFrame],
    real_counts: dict[str, int],
    *,
    runs: int = RANDOM_RUNS,
) -> dict[str, Any]:
    """Spacing-preserving random order starts using the same causal fill model."""

    rng = np.random.default_rng(20260810)
    possible: dict[str, dict[int, tuple[int, float, pd.Timestamp]]] = {}
    for symbol, frame in executions.items():
        costs = dynamic_cost_bps(frame, HORIZON_BARS)
        previous_ema = frame["ema20"].shift(1)
        previous_atr = frame["atr16"].shift(1)
        rows: dict[int, tuple[int, float, pd.Timestamp]] = {}
        for start_pos in range(len(frame) - HORIZON_BARS - 1):
            atr = float(previous_atr.iloc[start_pos])
            level = float(previous_ema.iloc[start_pos]) + LIMIT_BUFFER_ATR * atr
            if not np.isfinite(level + atr) or atr <= 0:
                continue
            fill_pos = next(
                (
                    position
                    for position in range(
                        start_pos,
                        min(start_pos + ORDER_WINDOW_BARS, len(frame)),
                    )
                    if float(frame["high"].iloc[position]) >= level
                ),
                None,
            )
            if fill_pos is None or fill_pos + HORIZON_BARS >= len(frame):
                continue
            stop = level + STOP_ATR * atr
            target = level - TARGET_ATR * atr
            exit_pos = fill_pos + HORIZON_BARS
            for position in range(fill_pos + 1, min(fill_pos + HORIZON_BARS + 1, len(frame))):
                if float(frame["high"].iloc[position]) >= stop:
                    exit_pos = position
                    break
                if float(frame["low"].iloc[position]) <= target:
                    exit_pos = position
                    break
            pnl_bps = (
                (level - float(frame["close"].iloc[exit_pos])) / level * 10000.0
                - float(costs.iloc[fill_pos])
            )
            rows[start_pos] = (fill_pos, pnl_bps, frame.index[fill_pos])
        possible[symbol] = rows

    totals: list[float] = []
    for _ in range(runs):
        sampled: list[float] = []
        for symbol, rows in possible.items():
            target_count = real_counts[symbol]
            chosen: list[int] = []
            last_exit = -10**9
            positions = np.array(list(rows), dtype=int)
            for position in rng.permutation(positions):
                if position <= last_exit:
                    continue
                chosen.append(int(position))
                last_exit = rows[int(position)][0] + COOLDOWN_BARS
                if len(chosen) >= target_count:
                    break
            sampled.extend(rows[position][1] for position in chosen)
        totals.append(float(np.sum(sampled)))

    quantiles = pd.Series(totals)
    return {
        "runs": runs,
        "same_trade_count": real_counts,
        "total_pnl_bps": {
            "p05": float(quantiles.quantile(0.05)),
            "p50": float(quantiles.quantile(0.50)),
            "p90": float(quantiles.quantile(0.90)),
            "p95": float(quantiles.quantile(0.95)),
        },
    }


def build_report(*, random_runs: int = RANDOM_RUNS) -> dict[str, Any]:
    hourly: dict[str, pd.DataFrame] = {}
    executions: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        frame = _features(symbol)
        scope_start = frame.index.max() - pd.Timedelta(days=LOOKBACK_DAYS)
        hourly[symbol] = frame.loc[frame.index >= scope_start].copy()
        executions[symbol] = _execution_frame(symbol, scope_start)

    btc_hourly = hourly["BTC"]
    zones = {symbol: _zone_mask(hourly[symbol], btc_hourly) for symbol in SYMBOLS}
    real_tables = {
        symbol: _trade_table(hourly[symbol], executions[symbol], zones[symbol])
        for symbol in SYMBOLS
    }
    pooled_table = _pool(real_tables)
    pooled_pnl = pd.Series(
        pooled_table["pnl_bps"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(pooled_table["time"]),
    ).sort_index()
    periods = _periods(pooled_pnl)
    timing_rows: dict[str, Any] = {}
    for offset in VALID_TIMING_OFFSETS:
        table = _pool(
            {
                symbol: _trade_table(
                    hourly[symbol],
                    executions[symbol],
                    zones[symbol],
                    offset_bars=offset,
                )
                for symbol in SYMBOLS
            }
        )
        timing_rows[str(offset)] = summarize_pnl(table["pnl_bps"].to_numpy(dtype=float))

    real_total = periods["last_270d"]["total_pnl_bps"]
    valid_better = [
        offset
        for offset, stats in timing_rows.items()
        if offset != str(ACTION_DELAY_BARS)
        and stats["total_pnl_bps"] is not None
        and real_total is not None
        and stats["total_pnl_bps"] >= real_total
    ]
    randoms = _random_controls(
        executions,
        {symbol: len(table) for symbol, table in real_tables.items()},
        runs=random_runs,
    )
    random_p90 = randoms["total_pnl_bps"]["p90"]
    wf = _walk_forward(pooled_pnl, windows=6)
    mc = _monte_carlo(pooled_pnl, runs=random_runs, seed=20260810)
    stress = _scenario_stress(pooled_pnl)

    failed: list[str] = []
    full = periods["last_270d"]
    if full["trades"] < 80:
        failed.append("trades_below_80")
    if full["profit_factor"] is None or full["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    if full["total_pnl_bps"] is None or full["total_pnl_bps"] <= 0:
        failed.append("full_not_positive")
    if periods["last_120d"]["total_pnl_bps"] is None or periods["last_120d"]["total_pnl_bps"] <= 0:
        failed.append("last120_not_positive")
    if periods["holdout_last_30pct"]["total_pnl_bps"] is None or periods["holdout_last_30pct"]["total_pnl_bps"] <= 0:
        failed.append("holdout_not_positive")
    if valid_better:
        failed.append("valid_shifted_control_competitive")
    if full["total_pnl_bps"] is None or full["total_pnl_bps"] <= random_p90:
        failed.append("random_p90_not_beaten")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("cost_stress")

    return {
        "schema_version": "high_vol_limit_continuation_lab_v1",
        "report": "CAUSAL_HIGH_VOL_LIMIT_CONTINUATION_SHORT_RESEARCH",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism": {
            "side": "SHORT",
            "zone": "clean high-volatility downtrend with BTC 96h return below -5%",
            "execution": "after 1H candle close (+1h), previous-closed-15M EMA20 + 0.20 ATR limit; rest up to 16 bars",
            "risk": "1.5 ATR stop, 2.5 ATR target, 32-bar cooldown, 32-bar maximum horizon",
            "lookahead_policy": "EMA20 and ATR16 are shifted one 15M bar; negative pre-zone timing controls are invalid by contract",
        },
        "scope": {
            "symbols": list(SYMBOLS),
            "lookback_days": LOOKBACK_DAYS,
            "execution_timeframe": "15m resampled from closed 5m klines",
            "hourly_timestamp_contract": "1H timestamp is candle open; zone is actionable only at +1h",
            "valid_timing_offsets_bars": list(VALID_TIMING_OFFSETS),
            "invalid_pre_zone_offsets_bars": list(INVALID_PRE_ZONE_OFFSETS),
            "cost_model": "dynamic liquidity-aware round-trip estimate",
        },
        "source_1h_signals": {symbol: int(zones[symbol].sum()) for symbol in SYMBOLS},
        "per_symbol": {
            symbol: {
                "source_signals": int(zones[symbol].sum()),
                "trades": int(len(real_tables[symbol])),
                "stats": summarize_pnl(real_tables[symbol]["pnl_bps"].to_numpy(dtype=float)),
            }
            for symbol in SYMBOLS
        },
        "full": full,
        "periods": periods,
        "valid_timing_controls": timing_rows,
        "invalid_pre_zone_timing_controls": {
            str(offset): "REJECTED: would start before the 1H zone became observable"
            for offset in INVALID_PRE_ZONE_OFFSETS
        },
        "valid_better_or_equal_offsets": valid_better,
        "random_controls": randoms,
        "walk_forward": wf,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "exit_reasons": pooled_table["exit_reason"].value_counts().to_dict()
        if not pooled_table.empty
        else {},
        "trades": pooled_table.to_dict(orient="records"),
        "failed": failed,
        "decision": "PASSING_RESEARCH_GATES" if not failed else "RESEARCH_MORE",
        "summary": {
            "warning": "Research-only. A passing row is not a live authorization.",
            "negative_shift_note": "Earlier-than-zone controls are not admissible because the 1H close is not known yet.",
        },
    }


def markdown_report(report: dict[str, Any]) -> str:
    full = report["full"]
    periods = report["periods"]
    return f"""# Causal high-volatility limit continuation research

Research-only output; no blueprint, live config, or strategy candidate was generated.

## Frozen mechanism

- SHORT only, after a clean high-volatility downtrend zone and BTC 96h return below -5%.
- The 1H candle is open-timestamped; the zone is actionable only at `t + 1h`.
- At that point, use the previous closed 15M EMA20 plus `0.20 * ATR16` as a SHORT limit.
- Order rests for 16 15M bars; risk is a `1.5 ATR` stop, `2.5 ATR` target, 32-bar cooldown, and 32-bar maximum horizon.

## Gate result

Decision: **{report['decision']}**

| Window | Trades | Net bps | PF |
|---|---:|---:|---:|
| Last 270d | {full['trades']} | {full['total_pnl_bps']:.1f} | {full['profit_factor']:.2f} |
| Last 120d | {periods['last_120d']['trades']} | {periods['last_120d']['total_pnl_bps']:.1f} | {periods['last_120d']['profit_factor']:.2f} |
| Holdout 30% | {periods['holdout_last_30pct']['trades']} | {periods['holdout_last_30pct']['total_pnl_bps']:.1f} | {periods['holdout_last_30pct']['profit_factor']:.2f} |

- Max drawdown: `{full['max_drawdown_bps']:.1f}` bps
- Walk-forward: `{report['walk_forward']['status']}` ({report['walk_forward']['positive_windows']}/6 positive)
- Monte Carlo: `{report['monte_carlo']['status']}`, bootstrap p05 `{report['monte_carlo']['bootstrap_final_total_bps']['p05']:.1f}` bps
- +30 bps stress: `{report['scenario_stress']['status']}`
- Random timing p90: `{report['random_controls']['total_pnl_bps']['p90']:.1f}` bps; real `{full['total_pnl_bps']:.1f}` bps
- Valid delayed timing controls better/equal than real: `{report['valid_better_or_equal_offsets']}`

Negative shifts are explicitly rejected because they would place execution before the 1H zone became observable; they are not treated as valid live timing controls.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_limit_continuation_lab_report.json")
    parser.add_argument("--markdown", default="analysis/reports/high_vol_limit_continuation_lab_report.md")
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    args = parser.parse_args()
    report = build_report(random_runs=args.random_runs)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = Path(args.markdown)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown_report(_json_safe(report)), encoding="utf-8")
    print(report["report"])
    print(
        f"{report['decision']} | n={report['full']['trades']} "
        f"full={report['full']['total_pnl_bps']} "
        f"last120={report['periods']['last_120d']['total_pnl_bps']} "
        f"holdout={report['periods']['holdout_last_30pct']['total_pnl_bps']}"
    )
    print(f"Saved: {path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
