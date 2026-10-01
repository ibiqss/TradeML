# -*- coding: utf-8 -*-
"""Build a current SHORT sleeve inventory from the canonical execution ledger.

The inventory intentionally separates:

- CORE: positive 180d/120d execution with minimum PF quality;
- WATCH: positive evidence that misses at least one quality gate;
- KILL: negative recent execution.

It then replays only CORE sleeves under the same account constraints used by
``regime_portfolio_execution_lab``. Research-only; no promotion output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.regime_portfolio_execution_lab import (  # noqa: E402
    _period_discipline,
    _period_summary,
    replay_portfolio,
)


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
SOURCE_SCENARIO = "equal_sleeve_no_compound"
CONTROL_SHIFTS = (-8, -4, -2, -1, 1, 2, 4, 8)
RANDOM_RUNS = 300


def _raw_trades(path: str | Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame = frame[frame["scenario"] == SOURCE_SCENARIO].copy()
    for column in ("signal_time", "entry_time", "exit_time"):
        frame[column] = pd.to_datetime(frame[column])
    return frame.sort_values(["entry_time", "exit_time", "sleeve"]).reset_index(drop=True)


def _trade_summary(frame: pd.DataFrame, days: int) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "total_pnl_pct_full_notional": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct_full_notional": 0.0,
        }
    end = frame["entry_time"].max()
    sub = frame[frame["entry_time"] >= end - pd.Timedelta(days=days)].copy()
    returns = pd.to_numeric(sub["net_return_bps"], errors="coerce").dropna() / 10000.0
    wins = float(returns[returns > 0].sum())
    losses = abs(float(returns[returns < 0].sum()))
    equity = 1.0 + returns.cumsum()
    drawdown = (equity.cummax() - equity) / equity.cummax().replace(0.0, pd.NA)
    return {
        "trades": int(len(returns)),
        "total_pnl_pct_full_notional": float(returns.sum() * 100.0),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "win_rate": float((returns > 0).mean()) if len(returns) else None,
        "max_drawdown_pct_full_notional": (
            float(drawdown.max() * 100.0) if drawdown.notna().any() else 0.0
        ),
    }


def classify_sleeve(recent: dict[str, Any], holdout: dict[str, Any]) -> tuple[str, list[str]]:
    failed = []
    if recent["trades"] < 20:
        failed.append("recent_trades_lt_20")
    if recent["total_pnl_pct_full_notional"] <= 0.0:
        failed.append("recent_180d_not_positive")
    if (recent["profit_factor"] or 0.0) < 1.20:
        failed.append("recent_180d_pf_lt_1_20")
    if holdout["total_pnl_pct_full_notional"] <= 0.0:
        failed.append("recent_120d_not_positive")
    if (holdout["profit_factor"] or 0.0) < 1.10:
        failed.append("recent_120d_pf_lt_1_10")
    if not failed:
        return "CORE_EXECUTION_PASS_CONTROLS_PENDING", []
    if recent["total_pnl_pct_full_notional"] > 0.0:
        return "WATCH", failed
    return "KILL", failed


def _control_frame(symbol: str) -> pd.DataFrame:
    frame = pd.read_parquet(f"data/historical/{symbol}USDT_1h.parquet")
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame = frame.set_index("timestamp")
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    prior_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prior_close).abs(), (low - prior_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_pct = true_range.rolling(14, min_periods=14).mean() / close
    frame["ema55"] = close.ewm(span=55, adjust=False, min_periods=55).mean()
    frame["ema200"] = close.ewm(span=200, adjust=False, min_periods=200).mean()
    frame["trend_bucket"] = "mixed"
    frame.loc[(frame["ema55"] < frame["ema200"]) & (close < frame["ema55"]), "trend_bucket"] = "down"
    frame.loc[(frame["ema55"] > frame["ema200"]) & (close > frame["ema55"]), "trend_bucket"] = "up"
    frame["vol_rank"] = atr_pct.rolling(240, min_periods=100).rank(pct=True)
    frame["vol_bucket"] = pd.cut(
        frame["vol_rank"],
        bins=[-np.inf, 0.33, 0.67, np.inf],
        labels=["low", "normal", "high"],
    ).astype("object").fillna("unknown")
    prior_high = high.rolling(20, min_periods=20).max().shift(1)
    prior_low = low.rolling(20, min_periods=20).min().shift(1)
    position = (close - prior_low) / (prior_high - prior_low).replace(0.0, np.nan)
    frame["position_bucket"] = pd.cut(
        position,
        bins=[-np.inf, 0.33, 0.67, np.inf],
        labels=["lower", "middle", "upper"],
    ).astype("object").fillna("unknown")
    hour = frame.index.hour
    frame["session"] = np.where(hour < 8, "Asia", np.where(hour < 16, "Europe", "US"))
    return frame


def _short_net_bps(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1) * 0.9995
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-horizon) * 1.0005
    return (entry - exit_price) / entry * 10000.0 - 10.0


def _matched_random_controls(
    frame: pd.DataFrame,
    event_times: pd.DatetimeIndex,
    horizon: int,
    *,
    seed: int,
) -> dict[str, Any]:
    returns = _short_net_bps(frame, horizon)
    positions = frame.index.get_indexer(event_times)
    positions = positions[positions >= 0]
    real_values = returns.iloc[positions].dropna()
    if real_values.empty:
        return {"status": "FAIL", "runs": 0}
    start = event_times.min()
    eligible = np.flatnonzero(
        ((frame.index >= start) & (frame.index <= event_times.max()) & returns.notna()).to_numpy()
    )
    key_columns = ["session", "trend_bucket", "vol_bucket", "position_bucket"]
    keys = frame[key_columns].astype(str).agg("|".join, axis=1)
    session_trend = frame[["session", "trend_bucket"]].astype(str).agg("|".join, axis=1)
    exact_pools = {
        key: np.asarray(group, dtype=int)
        for key, group in pd.Series(eligible, index=keys.iloc[eligible]).groupby(level=0)
    }
    broad_pools = {
        key: np.asarray(group, dtype=int)
        for key, group in pd.Series(eligible, index=session_trend.iloc[eligible]).groupby(level=0)
    }
    session_pools = {
        key: np.asarray(group, dtype=int)
        for key, group in pd.Series(eligible, index=frame["session"].iloc[eligible]).groupby(level=0)
    }
    rng = np.random.default_rng(seed)
    totals = []
    fallbacks = []
    for _ in range(RANDOM_RUNS):
        selected: list[int] = []
        fallback_count = 0
        for position in rng.permutation(positions):
            exact = exact_pools.get(keys.iloc[position], np.asarray([], dtype=int))
            broad = broad_pools.get(session_trend.iloc[position], np.asarray([], dtype=int))
            session = session_pools.get(frame["session"].iloc[position], np.asarray([], dtype=int))
            chosen = None
            for level, pool in enumerate((exact, broad, session, eligible)):
                if len(pool) == 0:
                    continue
                sample_size = min(len(pool), 96)
                candidates = rng.choice(pool, size=sample_size, replace=False)
                for candidate in candidates:
                    value = int(candidate)
                    if all(abs(value - prior) > horizon for prior in selected):
                        chosen = value
                        fallback_count += level
                        break
                if chosen is not None:
                    break
            if chosen is None:
                selected = []
                break
            selected.append(chosen)
        if len(selected) == len(real_values):
            totals.append(float(returns.iloc[selected].sum()))
            fallbacks.append(int(fallback_count))
    null = pd.Series(totals, dtype=float)
    real_total = float(real_values.sum())
    return {
        "status": (
            "PASS"
            if len(null) and real_total > float(null.quantile(0.90))
            else "FAIL"
        ),
        "runs": int(len(null)),
        "real_total_bps": real_total,
        "null_total_bps": {
            "p50": float(null.quantile(0.50)) if len(null) else None,
            "p90": float(null.quantile(0.90)) if len(null) else None,
            "p95": float(null.quantile(0.95)) if len(null) else None,
        },
        "empirical_p_value": (
            float((null.ge(real_total).sum() + 1) / (len(null) + 1))
            if len(null)
            else None
        ),
        "fallback_score_median": float(pd.Series(fallbacks).median()) if fallbacks else None,
    }


def _individual_controls(frame: pd.DataFrame, sleeve_frame: pd.DataFrame, horizon: int, seed: int) -> dict[str, Any]:
    end = sleeve_frame["entry_time"].max()
    recent = sleeve_frame[sleeve_frame["entry_time"] >= end - pd.Timedelta(days=RECENT_DAYS)]
    events = pd.DatetimeIndex(recent["signal_time"])
    returns = _short_net_bps(frame, horizon)
    real = returns.reindex(events).dropna()
    shifted = {}
    better = []
    for shift in CONTROL_SHIFTS:
        shifted_events = events + pd.Timedelta(hours=shift)
        values = returns.reindex(shifted_events).dropna()
        row = {
            "events": int(len(values)),
            "total_bps": float(values.sum()),
            "mean_bps": float(values.mean()) if len(values) else None,
        }
        shifted[str(shift)] = row
        if len(values) == len(real) and row["total_bps"] >= float(real.sum()):
            better.append(str(shift))
    random = _matched_random_controls(frame, events, horizon, seed=seed)
    return {
        "real_events": int(len(real)),
        "real_total_bps": float(real.sum()),
        "shifted_status": "PASS" if not better else "FAIL",
        "better_or_equal_shifts": better,
        "shifted": shifted,
        "matched_random": random,
        "status": (
            "PASS"
            if not better and random["status"] == "PASS"
            else "FAIL"
        ),
    }


def build_inventory(raw: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for (symbol, sleeve), frame in raw.groupby(["symbol", "sleeve"], sort=True):
        recent = _trade_summary(frame, RECENT_DAYS)
        holdout = _trade_summary(frame, HOLDOUT_DAYS)
        status, failed = classify_sleeve(recent, holdout)
        first = frame.iloc[0]
        rows.append(
            {
                "symbol": symbol,
                "sleeve": sleeve,
                "motif": first["motif"],
                "side": first["side"],
                "delay_bars": int(first["delay_bars"]),
                "exit_bars": int(first["exit_bars"]),
                "recent_180d": recent,
                "recent_120d": holdout,
                "status": status,
                "failed": failed,
                "individual_shift_random_controls": "PENDING_REVALIDATION",
            }
        )
    return rows


def _scenario_report(raw: pd.DataFrame, name: str, allocation: str, max_concurrent: int | None, extra_cost: float) -> tuple[dict[str, Any], pd.DataFrame]:
    replay = replay_portfolio(
        raw,
        name=name,
        allocation_mode=allocation,
        max_concurrent=max_concurrent,
        allow_compounding=False,
        extra_cost_bps=extra_cost,
    )
    trades = replay.pop("trades")
    if not isinstance(trades, pd.DataFrame):
        trades = pd.DataFrame(trades)
    replay["recent_180d"] = _period_summary(trades, RECENT_DAYS)
    replay["recent_120d"] = _period_summary(trades, HOLDOUT_DAYS)
    replay["recent_180d_discipline"] = _period_discipline(trades, RECENT_DAYS)
    return replay, trades


def build_report(ledger_path: str | Path) -> tuple[dict[str, Any], pd.DataFrame]:
    raw = _raw_trades(ledger_path)
    inventory = build_inventory(raw)
    control_frames = {symbol: _control_frame(symbol) for symbol in ("SOL", "BTC", "ETH")}
    for index, row in enumerate(inventory):
        if not row["status"].startswith("CORE"):
            continue
        sleeve_frame = raw[raw["sleeve"] == row["sleeve"]].copy()
        controls = _individual_controls(
            control_frames[row["symbol"]],
            sleeve_frame,
            int(row["exit_bars"]),
            seed=20260702 + index,
        )
        row["individual_controls"] = controls
        row["individual_shift_random_controls"] = controls["status"]
        if controls["status"] == "PASS":
            row["status"] = "CORE_CONTROL_PASS"
        else:
            row["status"] = "WATCH_CONTROL_FAIL"
            row["failed"].append("individual_shift_random_controls")
    core_names = {
        row["sleeve"]
        for row in inventory
        if row["status"] == "CORE_CONTROL_PASS"
    }
    core = raw[raw["sleeve"].isin(core_names)].copy()
    scenario_args = (
        ("core_equal_sleeve_1x", "equal_sleeve", None, 0.0),
        ("core_equal_sleeve_1x_extra_20bps", "equal_sleeve", None, 20.0),
        ("core_single_position_1x", "single", 1, 0.0),
        ("core_slot3_1x", "slot", 3, 0.0),
    )
    scenarios = []
    frames = []
    for args in scenario_args:
        report, trades = _scenario_report(core, *args)
        scenarios.append(report)
        frames.append(trades)

    per_symbol = {}
    for symbol in ("SOL", "BTC", "ETH"):
        symbol_core = core[core["symbol"] == symbol].copy()
        if symbol_core.empty:
            per_symbol[symbol] = {"status": "NO_CORE_SHORT_SLEEVE"}
            continue
        report, _ = _scenario_report(
            symbol_core,
            f"{symbol.lower()}_core_equal_sleeve_1x",
            "equal_sleeve",
            None,
            0.0,
        )
        per_symbol[symbol] = report

    base = next(row for row in scenarios if row["name"] == "core_equal_sleeve_1x")
    stress = next(row for row in scenarios if row["name"] == "core_equal_sleeve_1x_extra_20bps")
    decision = (
        "CORE_SHORT_STACK_EXECUTION_PASS_CONTROLS_PENDING"
        if base["recent_180d"]["total_pnl_pct"] > 0.0
        and base["recent_120d"]["total_pnl_pct"] > 0.0
        and stress["recent_180d"]["total_pnl_pct"] > 0.0
        and base["recent_180d_discipline"]["walk_forward"]["status"] == "PASS"
        and base["recent_180d_discipline"]["monte_carlo"]["status"] == "PASS"
        else "CORE_SHORT_STACK_RESEARCH_MORE"
    )
    report = {
        "schema_version": "short_strategy_inventory_v1",
        "report": "SOL_BTC_ETH_1H_SHORT_STRATEGY_INVENTORY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_ledger": str(ledger_path),
        "source_scenario": SOURCE_SCENARIO,
        "inventory": inventory,
        "counts": {
            "total": len(inventory),
            "core": sum(row["status"] == "CORE_CONTROL_PASS" for row in inventory),
            "watch": sum(row["status"].startswith("WATCH") for row in inventory),
            "kill": sum(row["status"] == "KILL" for row in inventory),
        },
        "core_sleeves": sorted(core_names),
        "core_scenarios": scenarios,
        "per_symbol_core": per_symbol,
        "decision": decision,
        "next_gate": "portfolio-level shifted/random controls and paper incubation",
    }
    ledger = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return report, ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-ledger",
        default="analysis/reports/regime_portfolio_execution_trades.parquet",
    )
    parser.add_argument(
        "--save",
        default="analysis/reports/short_strategy_inventory_report.json",
    )
    parser.add_argument(
        "--save-trades",
        default="analysis/reports/short_strategy_inventory_trades.parquet",
    )
    args = parser.parse_args()
    report, trades = build_report(args.source_ledger)
    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    if not trades.empty:
        trades.to_parquet(args.save_trades, index=False)
    print(f"{report['report']} decision={report['decision']} counts={report['counts']}")
    for row in report["inventory"]:
        recent = row["recent_180d"]
        print(
            f"{row['symbol']} {row['sleeve']}: {row['status']} "
            f"trades={recent['trades']} pnl={recent['total_pnl_pct_full_notional']:.2f}% "
            f"PF={recent['profit_factor']} failed={','.join(row['failed'])}"
        )
    base = report["core_scenarios"][0]["recent_180d"]
    print(
        f"CORE 1x equal-sleeve: trades={base['accepted_trades']} "
        f"pnl={base['total_pnl_pct']:.2f}% PF={base['profit_factor']} "
        f"DD={base['max_drawdown_pct']:.2f}%"
    )
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
