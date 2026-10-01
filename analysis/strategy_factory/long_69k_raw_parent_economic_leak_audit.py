# -*- coding: utf-8 -*-
"""Economic leak audit for the frozen 69k LONG parent.

This module does not alter the entry stream, scheduler, strategy blueprint or
shadow artifacts.  It measures where the immutable 250-trade parent earns and
loses money, how coin/horizon choices behave, and whether causal context at a
failed-exit trigger separates saved losers from sacrificed recovery winners.

All alternative horizons and partial exits are paired diagnostics.  They must
be replayed from the raw signal stream before they can become strategy logic.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRADES = ROOT / "analysis/reports/long_69k_raw_parent_trade_autopsy_20260831.csv"
PATHS = ROOT / "analysis/reports/long_69k_raw_parent_hourly_paths_20260831.csv"
EXIT_LEDGER = ROOT / "analysis/reports/long_69k_raw_parent_exit_hypothesis_screen_20260831.csv"
REPORT = ROOT / "analysis/reports/long_69k_raw_parent_economic_leak_audit_20260831.json"
MARKDOWN = ROOT / "analysis/reports/long_69k_raw_parent_economic_leak_audit_20260831.md"

HORIZONS = (24, 36, 48, 60, 72, 84, 96, 120, 144)
CHECKPOINTS = (12, 24, 36, 47)
CONTEXT = (
    "flow_delta", "flow_z48", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "atr_rank_240",
    "compression_ratio96", "range_position48", "shock_ratio", "rvol20",
    "close_location",
)
TRIGGER_SCENARIOS = (
    "nf18_mfe100_close75_stale10",
    "collapse36_mfe300_give80_stale18",
)


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _summary(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray([float(x) for x in values if _finite(x) is not None], dtype=float)
    winners = array[array > 0]
    losers = array[array < 0]
    equity = np.cumsum(array)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "trade_count": int(array.size),
        "winners": int(winners.size),
        "losers": int(losers.size),
        "net_bps": float(array.sum()),
        "gross_win_bps": float(winners.sum()),
        "gross_loss_bps": float(losers.sum()),
        "profit_factor": float(winners.sum() / abs(losers.sum())) if losers.size else None,
        "average_bps": float(array.mean()) if array.size else None,
        "max_drawdown_bps": float(np.max(peaks[1:] - equity)) if array.size else 0.0,
        "worst_bps": float(array.min()) if array.size else None,
    }


def _periods(frame: pd.DataFrame, value: str) -> dict[str, Any]:
    ordered = frame.sort_values(["signal_time", "symbol"], kind="stable")
    return {
        "full": _summary(ordered[value]),
        "train_150": _summary(ordered.iloc[:150][value]),
        "tune_50": _summary(ordered.iloc[150:200][value]),
        "lockbox_50": _summary(ordered.iloc[200:250][value]),
    }


def _horizon_matrix(trades: pd.DataFrame) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for symbol, group in trades.groupby("symbol", sort=True):
        for horizon in HORIZONS:
            column = f"h{horizon}_net_bps"
            rows.append({
                "symbol": symbol,
                "horizon": horizon,
                **_summary(group[column].dropna()),
            })

    source = trades["source_net_bps"].to_numpy(float)
    horizon_values = trades[[f"h{x}_net_bps" for x in HORIZONS]].to_numpy(float)
    valid = np.isfinite(horizon_values)
    oracle = np.where(valid, horizon_values, -np.inf).max(axis=1)
    oracle_horizon = np.asarray(HORIZONS)[np.where(valid, horizon_values, -np.inf).argmax(axis=1)]
    oracle_delta = oracle - source
    return {
        "by_symbol_fixed_horizon": rows,
        "source": _summary(source),
        "oracle_ceiling_not_causal": {
            "net_bps": float(oracle.sum()),
            "incremental_bps": float(oracle_delta.sum()),
            "positive_improvement_trades": int((oracle_delta > 1e-9).sum()),
            "median_improvement_bps": float(np.median(oracle_delta)),
            "chosen_horizon_counts": {
                str(key): int(value) for key, value in pd.Series(oracle_horizon).value_counts().sort_index().items()
            },
            "warning": "Uses future-best horizon per trade; opportunity-size diagnostic only.",
        },
    }


def _source_extension(trades: pd.DataFrame) -> dict[str, Any]:
    columns = [
        "post_exit_6h_incremental_bps", "post_exit_12h_incremental_bps",
        "post_exit_24h_incremental_bps", "post_exit_48h_incremental_bps",
    ]
    result: dict[str, Any] = {}
    for dimension in ("outcome", "symbol", "path_family"):
        result[dimension] = {}
        for key, group in trades.groupby(dimension, sort=True):
            result[dimension][str(key)] = {
                column: {
                    "count": int(group[column].notna().sum()),
                    "sum_bps": float(group[column].sum()),
                    "mean_bps": float(group[column].mean()),
                    "median_bps": float(group[column].median()),
                    "positive_rate": float((group[column].dropna() > 0).mean()),
                }
                for column in columns
            }
    return result


def _partial_h48_on_extended(trades: pd.DataFrame) -> dict[str, Any]:
    """Take a fixed fraction at H48 only for source-H96 trades."""
    extended = trades["holding_bars"] == 96
    scenarios: dict[str, Any] = {}
    for fraction in (0.25, 0.50, 0.75):
        value = trades["source_net_bps"].copy()
        value.loc[extended] = (
            fraction * trades.loc[extended, "h48_net_bps"]
            + (1.0 - fraction) * trades.loc[extended, "source_net_bps"]
        )
        delta = value - trades["source_net_bps"]
        scenarios[f"partial_{int(fraction * 100)}pct_at_h48"] = {
            "summary": _summary(value),
            "delta_bps": float(delta.sum()),
            "improved_trades": int((delta > 0).sum()),
            "harmed_trades": int((delta < 0).sum()),
            "winner_delta_bps": float(delta.loc[trades["outcome"] == "WIN"].sum()),
            "loser_delta_bps": float(delta.loc[trades["outcome"] == "LOSS"].sum()),
            "by_symbol_delta_bps": {
                symbol: float(delta.loc[group.index].sum())
                for symbol, group in trades.groupby("symbol", sort=True)
            },
        }
    return scenarios


def _source_cohort_horizon_deltas(trades: pd.DataFrame) -> dict[str, Any]:
    """Measure generic shortening/extension inside the chosen source cohorts."""
    result: dict[str, Any] = {"source_h48_extension": {}, "source_h96_shortening": {}}
    h48 = trades.loc[trades["holding_bars"] == 48]
    for symbol, group in h48.groupby("symbol", sort=True):
        result["source_h48_extension"][symbol] = {
            str(horizon): float((group[f"h{horizon}_net_bps"] - group["source_net_bps"]).sum())
            for horizon in (60, 72, 84, 96, 120, 144)
        }
    h96 = trades.loc[trades["holding_bars"] == 96]
    for symbol, group in h96.groupby("symbol", sort=True):
        result["source_h96_shortening"][symbol] = {
            str(horizon): float((group[f"h{horizon}_net_bps"] - group["source_net_bps"]).sum())
            for horizon in (24, 36, 48, 60, 72, 84)
        }
    return result


def _checkpoint_separation(trades: pd.DataFrame, paths: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    columns = (
        "close_return_bps", "running_mfe_bps", "running_mae_bps", "bars_since_high",
        *CONTEXT,
    )
    labels = trades[["trade_id", "outcome", "symbol", "path_family"]].copy()
    labels["trade_id"] = labels["trade_id"].astype(str)
    paths = paths.copy()
    paths["trade_id"] = paths["trade_id"].astype(str)
    for age in CHECKPOINTS:
        snap = paths.loc[paths["bar_age"] == age].merge(labels, on=["trade_id", "symbol"], how="inner")
        age_result: dict[str, Any] = {"sample": int(len(snap)), "features": {}}
        for column in columns:
            winner = pd.to_numeric(snap.loc[snap["outcome"] == "WIN", column], errors="coerce").dropna()
            loser = pd.to_numeric(snap.loc[snap["outcome"] == "LOSS", column], errors="coerce").dropna()
            pooled = pd.concat([winner, loser])
            scale = float(pooled.std(ddof=0)) if len(pooled) else 0.0
            win_median = float(winner.median()) if len(winner) else None
            loss_median = float(loser.median()) if len(loser) else None
            age_result["features"][column] = {
                "winner_n": int(len(winner)), "loser_n": int(len(loser)),
                "winner_median": win_median, "loser_median": loss_median,
                "median_gap": (win_median - loss_median) if win_median is not None and loss_median is not None else None,
                "standardized_median_gap": ((win_median - loss_median) / scale) if scale > 0 and win_median is not None and loss_median is not None else None,
            }
        result[str(age)] = age_result
    return result


def _trigger_context(trades: pd.DataFrame, paths: pd.DataFrame, exit_ledger: pd.DataFrame) -> dict[str, Any]:
    labels = trades[["trade_id", "source_net_bps", "outcome", "path_family"]].copy()
    labels["trade_id"] = labels["trade_id"].astype(str)
    paths = paths.copy()
    paths["trade_id"] = paths["trade_id"].astype(str)
    exit_ledger = exit_ledger.copy()
    exit_ledger["trade_id"] = exit_ledger["trade_id"].astype(str)
    result: dict[str, Any] = {}
    for scenario in TRIGGER_SCENARIOS:
        hits = exit_ledger.loc[
            (exit_ledger["scenario"] == scenario) & (exit_ledger["exit_reason"] != "SOURCE_EXIT"),
            ["trade_id", "trigger_age", "delta_bps"],
        ].copy()
        hits["trigger_age"] = hits["trigger_age"].astype(int)
        joined = hits.merge(paths, left_on=["trade_id", "trigger_age"], right_on=["trade_id", "bar_age"], how="left")
        joined = joined.merge(labels, on="trade_id", how="left", suffixes=("", "_source"))
        scenario_result: dict[str, Any] = {
            "trigger_count": int(len(joined)),
            "source_winners_triggered": int((joined["outcome"] == "WIN").sum()),
            "source_losers_triggered": int((joined["outcome"] == "LOSS").sum()),
            "winner_sacrifice_bps": float(joined.loc[(joined["outcome"] == "WIN") & (joined["delta_bps"] < 0), "delta_bps"].sum()),
            "loser_saved_bps": float(joined.loc[(joined["outcome"] == "LOSS") & (joined["delta_bps"] > 0), "delta_bps"].sum()),
            "by_symbol": {}, "features": {},
        }
        for symbol, group in joined.groupby("symbol", sort=True):
            scenario_result["by_symbol"][symbol] = {
                "triggers": int(len(group)),
                "winners": int((group["outcome"] == "WIN").sum()),
                "losers": int((group["outcome"] == "LOSS").sum()),
                "delta_bps": float(group["delta_bps"].sum()),
            }
        for column in ("trigger_age", "close_return_bps", "running_mfe_bps", "running_mae_bps", "bars_since_high", *CONTEXT):
            win = pd.to_numeric(joined.loc[joined["outcome"] == "WIN", column], errors="coerce").dropna()
            loss = pd.to_numeric(joined.loc[joined["outcome"] == "LOSS", column], errors="coerce").dropna()
            pooled = pd.concat([win, loss])
            scale = float(pooled.std(ddof=0)) if len(pooled) else 0.0
            win_median = float(win.median()) if len(win) else None
            loss_median = float(loss.median()) if len(loss) else None
            scenario_result["features"][column] = {
                "winner_n": int(len(win)), "loser_n": int(len(loss)),
                "winner_median": win_median, "loser_median": loss_median,
                "standardized_gap": ((win_median - loss_median) / scale) if scale > 0 and win_median is not None and loss_median is not None else None,
            }
        result[scenario] = scenario_result
    return result


def _family_attribution(trades: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for family, group in trades.groupby("path_family", sort=True):
        result[family] = {
            **_summary(group["source_net_bps"]),
            "symbols": {
                symbol: _summary(symbol_group["source_net_bps"])
                for symbol, symbol_group in group.groupby("symbol", sort=True)
            },
            "median_mfe_bps": float(group["mfe_bps"].median()),
            "median_mae_bps": float(group["mae_bps"].median()),
            "median_mfe_time": float(group["mfe_time_bars"].median()),
            "median_mae_time": float(group["mae_time_bars"].median()),
            "median_giveback_bps": float(group["giveback_bps"].median()),
            "median_exit_efficiency": float(group["exit_efficiency"].median()),
        }
    return result


def _coin_attribution(trades: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for symbol, group in trades.groupby("symbol", sort=True):
        result[symbol] = {
            **_summary(group["source_net_bps"]),
            "h48_source": _summary(group.loc[group["holding_bars"] == 48, "source_net_bps"]),
            "h96_source": _summary(group.loc[group["holding_bars"] == 96, "source_net_bps"]),
            "median_mfe_bps": float(group["mfe_bps"].median()),
            "median_mae_bps": float(group["mae_bps"].median()),
            "median_giveback_bps": float(group["giveback_bps"].median()),
            "median_exit_efficiency": float(group["exit_efficiency"].median()),
        }
    return result


def _top_leaks(trades: pd.DataFrame) -> dict[str, Any]:
    losses = trades.loc[trades["source_net_bps"] < 0].sort_values("source_net_bps")
    winners = trades.loc[trades["source_net_bps"] > 0]
    high_giveback = winners.sort_values("giveback_bps", ascending=False)
    return {
        "worst_10_loss_bps": float(losses.head(10)["source_net_bps"].sum()),
        "worst_20_loss_bps": float(losses.head(20)["source_net_bps"].sum()),
        "worst_20_share_of_gross_loss": float(abs(losses.head(20)["source_net_bps"].sum()) / abs(losses["source_net_bps"].sum())),
        "top_20_winner_giveback_bps": float(high_giveback.head(20)["giveback_bps"].sum()),
        "top_20_winner_realized_bps": float(high_giveback.head(20)["source_net_bps"].sum()),
        "top_20_winner_mfe_bps": float(high_giveback.head(20)["mfe_bps"].sum()),
    }


def run() -> dict[str, Any]:
    trades = pd.read_csv(TRADES).sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    paths = pd.read_csv(PATHS)
    exit_ledger = pd.read_csv(EXIT_LEDGER)
    if len(trades) != 250 or not np.isclose(trades["source_net_bps"].sum(), 69255.74988684537, atol=1e-6):
        raise RuntimeError("Frozen raw parent identity mismatch")

    report = {
        "schema_version": "long_69k_raw_parent_economic_leak_audit_v1",
        "report": "LONG_69K_RAW_PARENT_ECONOMIC_LEAK_AUDIT",
        "research_only": True,
        "scope": "exact frozen 250-trade raw parent; no add, stop, sizing, bundle or promotion",
        "canonical": _periods(trades, "source_net_bps"),
        "top_leaks": _top_leaks(trades),
        "coin_attribution": _coin_attribution(trades),
        "path_family_attribution": _family_attribution(trades),
        "horizon_diagnostics": _horizon_matrix(trades),
        "post_source_exit": _source_extension(trades),
        "partial_realization_on_source_h96": _partial_h48_on_extended(trades),
        "source_cohort_horizon_deltas": _source_cohort_horizon_deltas(trades),
        "checkpoint_winner_loser_separation": _checkpoint_separation(trades, paths),
        "failed_exit_trigger_context": _trigger_context(trades, paths, exit_ledger),
        "interpretation_contract": {
            "paired_diagnostics_are_not_strategy_logic": True,
            "oracle_is_not_deployable": True,
            "lockbox_not_used_for_selection": True,
            "next_step": "Only stable causal context differences may become preregistered raw-stream experiments.",
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    core = report["canonical"]["full"]
    lines = [
        "# LONG 69k Raw Parent — Economic Leak Audit",
        "",
        f"- Core: **{core['trade_count']} trade, {core['net_bps']:+,.1f} bps, PF {core['profit_factor']:.2f}, DD {core['max_drawdown_bps']:,.1f} bps**",
        f"- Gross winner/loss: **{core['gross_win_bps']:+,.1f} / {core['gross_loss_bps']:+,.1f} bps**",
        f"- Worst 20 losses gross loss'un **%{100 * report['top_leaks']['worst_20_share_of_gross_loss']:.1f}**'ini taşıyor.",
        "",
        "## Coin attribution",
        "",
        "| Coin | Trades | Net bps | PF | DD bps | Exit efficiency |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for symbol, metrics in report["coin_attribution"].items():
        lines.append(f"| {symbol} | {metrics['trade_count']} | {metrics['net_bps']:+,.1f} | {metrics['profit_factor']:.2f} | {metrics['max_drawdown_bps']:,.1f} | {metrics['median_exit_efficiency']:.3f} |")
    lines.extend(["", "## Paired diagnostics", ""])
    oracle = report["horizon_diagnostics"]["oracle_ceiling_not_causal"]
    lines.append(f"- Future-best horizon oracle: **{oracle['net_bps']:+,.1f} bps** (deployable değil; yalnız opportunity ceiling).")
    for name, item in report["partial_realization_on_source_h96"].items():
        lines.append(f"- {name}: delta **{item['delta_bps']:+,.1f} bps**, winner delta {item['winner_delta_bps']:+,.1f}, loser delta {item['loser_delta_bps']:+,.1f}.")
    lines.extend(["", "## Failed exit trigger context", ""])
    for name, item in report["failed_exit_trigger_context"].items():
        lines.append(f"- `{name}`: {item['trigger_count']} trigger, {item['source_winners_triggered']} winner / {item['source_losers_triggered']} loser; saved {item['loser_saved_bps']:+,.1f}, sacrificed {item['winner_sacrifice_bps']:+,.1f} bps.")
    lines.extend([
        "", "## Decision discipline", "",
        "Bu rapordaki alternatif horizon/partial/oracle sonuçları paired diagnostic'tir. Raw signal stream ve rolling scheduler replay olmadan strateji kuralı değildir.",
    ])
    MARKDOWN.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    payload = run()
    print(json.dumps({
        "report": str(REPORT),
        "markdown": str(MARKDOWN),
        "core": payload["canonical"]["full"],
        "top_leaks": payload["top_leaks"],
        "partial": payload["partial_realization_on_source_h96"],
    }, indent=2, ensure_ascii=False))
