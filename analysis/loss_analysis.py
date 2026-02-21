#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Detailed loss analysis for discovered indicator combos.

Usage examples:
  python analysis/loss_analysis.py --source latest-progress
  python analysis/loss_analysis.py --source strategy-active --out analysis/discovery_runs/history/loss_active.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.indicator_discoverer import IndicatorCombo, _load_data, _run_backtest


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except Exception:
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return default
        return int(v)
    except Exception:
        return default


def _load_combo(source: str) -> dict:
    if source == "latest-progress":
        path = ROOT / "analysis" / "discovery_runs" / "progress" / "latest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        combo = ((data.get("last_event") or {}).get("best_ever") or {}).get("combo")
        if not isinstance(combo, dict):
            raise ValueError(f"No combo found in {path}")
        return combo

    if source == "strategy-active":
        path = ROOT / "analysis" / "strategy_active.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        combo = data.get("combo")
        if not isinstance(combo, dict):
            raise ValueError(f"No combo found in {path}")
        return combo

    if source == "strategy-candidate":
        path = ROOT / "analysis" / "strategy_candidate.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        combo = data.get("combo")
        if not isinstance(combo, dict):
            raise ValueError(f"No combo found in {path}")
        return combo

    custom = Path(source)
    if not custom.is_absolute():
        custom = ROOT / custom
    data = json.loads(custom.read_text(encoding="utf-8"))
    combo = data.get("combo") if isinstance(data, dict) else None
    if not isinstance(combo, dict):
        raise ValueError(f"No combo found in {custom}")
    return combo


def _loss_streaks(df: pd.DataFrame) -> list[dict]:
    if df.empty or "pnl" not in df.columns:
        return []

    flags = (pd.to_numeric(df["pnl"], errors="coerce") < 0).fillna(False).tolist()
    out: list[dict] = []
    cur = 0
    start = 0

    for i, is_loss in enumerate(flags):
        if is_loss:
            if cur == 0:
                start = i
            cur += 1
        elif cur > 0:
            seg = df.iloc[start:i]
            out.append(
                {
                    "len": int(cur),
                    "start": str(seg.iloc[0].get("entry_time")),
                    "end": str(seg.iloc[-1].get("exit_time")),
                    "pnl_sum": _safe_float(
                        pd.to_numeric(seg.get("pnl"), errors="coerce").sum()
                    ),
                }
            )
            cur = 0

    if cur > 0:
        seg = df.iloc[start:]
        out.append(
            {
                "len": int(cur),
                "start": str(seg.iloc[0].get("entry_time")),
                "end": str(seg.iloc[-1].get("exit_time")),
                "pnl_sum": _safe_float(
                    pd.to_numeric(seg.get("pnl"), errors="coerce").sum()
                ),
            }
        )

    out.sort(key=lambda x: (x["len"], -x["pnl_sum"]), reverse=True)
    return out


def analyze(
    combo_dict: dict,
    symbol: str,
    oos_fraction: float,
    leverage: int,
    risk_per_trade: float,
    compound: bool,
    worst_n: int,
) -> dict:
    combo = IndicatorCombo(**combo_dict)
    df = _load_data(symbol)

    split = int(len(df) * (1.0 - oos_fraction))
    oos = df.iloc[split:].copy()

    result = _run_backtest(
        oos,
        combo,
        initial_capital=100.0,
        risk_per_trade=risk_per_trade,
        fixed_size_mode=(not compound),
        leverage=leverage,
    )
    if not isinstance(result, dict):
        raise RuntimeError("Backtest returned no result")

    trades = result.get("trades")
    if not isinstance(trades, pd.DataFrame):
        trades = pd.DataFrame()
    trades = trades.copy()

    if not trades.empty:
        if "entry_time" in trades.columns:
            trades["entry_time"] = pd.to_datetime(
                trades["entry_time"], errors="coerce", utc=True
            )
        if "exit_time" in trades.columns:
            trades["exit_time"] = pd.to_datetime(
                trades["exit_time"], errors="coerce", utc=True
            )
        if "exit_time" in trades.columns:
            trades = trades.sort_values("exit_time").reset_index(drop=True)

    pnl = (
        pd.to_numeric(trades.get("pnl"), errors="coerce")
        if "pnl" in trades.columns
        else pd.Series(dtype=float)
    )
    losses = trades[pnl < 0].copy() if not trades.empty else pd.DataFrame()
    wins = trades[pnl > 0].copy() if not trades.empty else pd.DataFrame()

    gross_loss_abs = (
        float(abs(pd.to_numeric(losses.get("pnl"), errors="coerce").sum()))
        if not losses.empty
        else 0.0
    )
    worst_losses = (
        losses.nsmallest(worst_n, "pnl")
        if (not losses.empty and "pnl" in losses.columns)
        else pd.DataFrame()
    )
    worst_loss_abs = (
        float(abs(pd.to_numeric(worst_losses.get("pnl"), errors="coerce").sum()))
        if not worst_losses.empty
        else 0.0
    )
    worst_loss_share = (
        (worst_loss_abs / gross_loss_abs * 100.0) if gross_loss_abs > 0 else 0.0
    )

    loss_by_reason = []
    if not losses.empty and "reason" in losses.columns:
        g = (
            losses.groupby("reason")["pnl"]
            .agg(["count", "sum", "mean", "median"])
            .sort_values("sum")
        )
        for idx, row in g.iterrows():
            loss_by_reason.append(
                {
                    "reason": str(idx),
                    "count": _safe_int(row.get("count")),
                    "sum": _safe_float(row.get("sum")),
                    "mean": _safe_float(row.get("mean")),
                    "median": _safe_float(row.get("median")),
                }
            )

    loss_by_side = []
    if not losses.empty and "side" in losses.columns:
        g = (
            losses.groupby("side")["pnl"]
            .agg(["count", "sum", "mean", "median"])
            .sort_values("sum")
        )
        for idx, row in g.iterrows():
            loss_by_side.append(
                {
                    "side": str(idx),
                    "count": _safe_int(row.get("count")),
                    "sum": _safe_float(row.get("sum")),
                    "mean": _safe_float(row.get("mean")),
                    "median": _safe_float(row.get("median")),
                }
            )

    time_patterns = {"worst_hours": [], "worst_weekdays": []}
    if not losses.empty and "entry_time" in losses.columns:
        losses = losses.copy()
        losses["entry_hour"] = losses["entry_time"].dt.hour
        losses["entry_weekday"] = losses["entry_time"].dt.day_name()
        h = (
            losses.groupby("entry_hour")["pnl"]
            .agg(["count", "sum", "mean"])
            .sort_values("sum")
        )
        w = (
            losses.groupby("entry_weekday")["pnl"]
            .agg(["count", "sum", "mean"])
            .sort_values("sum")
        )
        for idx, row in h.head(8).iterrows():
            time_patterns["worst_hours"].append(
                {
                    "hour": _safe_int(idx),
                    "count": _safe_int(row.get("count")),
                    "sum": _safe_float(row.get("sum")),
                    "mean": _safe_float(row.get("mean")),
                }
            )
        for idx, row in w.iterrows():
            time_patterns["worst_weekdays"].append(
                {
                    "weekday": str(idx),
                    "count": _safe_int(row.get("count")),
                    "sum": _safe_float(row.get("sum")),
                    "mean": _safe_float(row.get("mean")),
                }
            )

    monthly = []
    if not trades.empty and "exit_time" in trades.columns and "pnl" in trades.columns:
        m = (
            trades.set_index("exit_time")["pnl"]
            .resample("ME")
            .agg(["count", "sum", "mean"])
            .reset_index()
        )
        for _, row in m.iterrows():
            monthly.append(
                {
                    "month": str(row["exit_time"]),
                    "trades": _safe_int(row.get("count")),
                    "pnl_sum": _safe_float(row.get("sum")),
                    "pnl_mean": _safe_float(row.get("mean")),
                }
            )

    drawdown_episode = {}
    if not trades.empty and "capital_after" in trades.columns:
        c = pd.to_numeric(trades["capital_after"], errors="coerce")
        peak = c.cummax()
        dd = ((peak - c) / peak.replace(0, np.nan) * 100.0).fillna(0.0)
        trough_idx = int(dd.idxmax()) if len(dd) else 0
        peak_idx = int(c.iloc[: trough_idx + 1].idxmax()) if len(c) else 0
        drawdown_episode = {
            "drawdown_pct": _safe_float(dd.iloc[trough_idx]) if len(dd) else 0.0,
            "peak_time": str(trades.iloc[peak_idx].get("exit_time"))
            if len(trades)
            else None,
            "trough_time": str(trades.iloc[trough_idx].get("exit_time"))
            if len(trades)
            else None,
            "peak_capital": _safe_float(c.iloc[peak_idx]) if len(c) else 0.0,
            "trough_capital": _safe_float(c.iloc[trough_idx]) if len(c) else 0.0,
            "trades_in_episode": max(0, trough_idx - peak_idx + 1),
        }

    issues = []
    if worst_loss_share >= 65:
        issues.append(f"loss_concentration_high:{worst_loss_share:.1f}%")
    if result.get("max_drawdown", 0.0) >= 30:
        issues.append("drawdown_high")
    if result.get("sharpe_ratio", 0.0) < 1.0:
        issues.append("sharpe_low")
    if not losses.empty and not loss_by_reason:
        issues.append("loss_reason_missing")

    return {
        "combo": combo_dict,
        "period": {
            "start": str(oos.index[0]),
            "end": str(oos.index[-1]),
            "bars": int(len(oos)),
            "oos_fraction": float(oos_fraction),
        },
        "headline": {
            "total_trades": _safe_int(result.get("total_trades")),
            "win_rate": _safe_float(result.get("win_rate")),
            "total_pnl_pct": _safe_float(result.get("total_pnl_pct")),
            "sharpe": _safe_float(result.get("sharpe_ratio")),
            "max_drawdown_pct": _safe_float(result.get("max_drawdown")),
            "profit_factor": _safe_float(result.get("profit_factor")),
        },
        "loss_overview": {
            "losing_trades": int(len(losses)),
            "winning_trades": int(len(wins)),
            "loss_rate_pct": float((len(losses) / max(len(trades), 1)) * 100.0),
            "gross_loss": _safe_float(
                pd.to_numeric(losses.get("pnl"), errors="coerce").sum()
            )
            if not losses.empty
            else 0.0,
            "avg_loss": _safe_float(
                pd.to_numeric(losses.get("pnl"), errors="coerce").mean()
            )
            if not losses.empty
            else 0.0,
            "median_loss": _safe_float(
                pd.to_numeric(losses.get("pnl"), errors="coerce").median()
            )
            if not losses.empty
            else 0.0,
            "worst_n_loss_share_pct": float(worst_loss_share),
            "worst_n": int(worst_n),
        },
        "loss_by_reason": loss_by_reason,
        "loss_by_side": loss_by_side,
        "loss_streaks": {
            "max_len": int(
                max([s.get("len", 0) for s in _loss_streaks(trades)], default=0)
            ),
            "top5": _loss_streaks(trades)[:5],
        },
        "drawdown_episode": drawdown_episode,
        "time_patterns": time_patterns,
        "monthly_pnl": monthly,
        "worst_losses": [
            {
                "entry_time": str(row.get("entry_time")),
                "exit_time": str(row.get("exit_time")),
                "side": str(row.get("side")),
                "reason": str(row.get("reason")),
                "pnl": _safe_float(row.get("pnl")),
                "pnl_pct": _safe_float(row.get("pnl_pct")),
                "pnl_pct_leveraged": _safe_float(row.get("pnl_pct_leveraged")),
            }
            for _, row in worst_losses.iterrows()
        ],
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deep loss analysis for discovered combos"
    )
    parser.add_argument(
        "--source",
        default="latest-progress",
        help="latest-progress | strategy-active | strategy-candidate | <json-path>",
    )
    parser.add_argument("--symbol", default="SOL", help="Symbol without USDT")
    parser.add_argument("--oos-fraction", type=float, default=0.30)
    parser.add_argument("--leverage", type=int, default=10)
    parser.add_argument("--risk-per-trade", type=float, default=0.08)
    parser.add_argument("--compound", action="store_true")
    parser.add_argument("--worst-n", type=int, default=10)
    parser.add_argument(
        "--out",
        default="analysis/discovery_runs/history/loss_analysis_latest.json",
    )
    args = parser.parse_args()

    combo = _load_combo(args.source)
    payload = analyze(
        combo_dict=combo,
        symbol=args.symbol,
        oos_fraction=args.oos_fraction,
        leverage=args.leverage,
        risk_per_trade=args.risk_per_trade,
        compound=bool(args.compound),
        worst_n=args.worst_n,
    )

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(str(out))


if __name__ == "__main__":
    main()
