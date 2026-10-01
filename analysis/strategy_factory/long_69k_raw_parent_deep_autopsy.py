# -*- coding: utf-8 -*-
"""Deep path autopsy of the immutable 69k LONG parent.

The scope is intentionally narrow: exactly the reconstructed 250 parent
trades, no stop overlay, no adds, no wallet sizing and no candidate promotion.
It exports a causal hourly state panel through H144, trade-level path metrics,
loss/winner families, coin attribution and paired exit-horizon diagnostics.

Alternative exits in this report are paired diagnostics.  They do not rebuild
the rolling scheduler and therefore cannot be promoted from this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_69k_parent_reconstruction import (  # noqa: E402
    EXPECTED_NET_BPS,
    EXPECTED_TRADES,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


VERSION = "long_69k_raw_parent_deep_autopsy_v1"
COST_BPS = 20.0
MAX_FORWARD_BARS = 144
HORIZONS = (24, 36, 48, 60, 72, 84, 96, 120, 144)
CONTEXT_COLUMNS = (
    "flow_delta",
    "flow_z48",
    "oi_pct_6",
    "oi_pct_24",
    "open_interest",
    "funding_rate",
    "funding_z_48",
    "relative_strength_24",
    "peer_basket_return_24",
    "atr_rank_240",
    "compression_ratio96",
    "range_position48",
    "shock_ratio",
    "rvol20",
    "close_location",
)

REPORT = ROOT / "analysis/reports/long_69k_raw_parent_deep_autopsy_20260831.json"
MARKDOWN = ROOT / "analysis/reports/long_69k_raw_parent_deep_autopsy_20260831.md"
TRADE_CSV = ROOT / "analysis/reports/long_69k_raw_parent_trade_autopsy_20260831.csv"
PATH_CSV = ROOT / "analysis/reports/long_69k_raw_parent_hourly_paths_20260831.csv"
RECON_LEDGER = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260831.csv"
RECON_REPORT = ROOT / "analysis/reports/long_69k_parent_reconstruction_20260831.json"


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray([float(value) for value in values if _finite(value) is not None], dtype=float)
    winners = array[array > 0.0]
    losers = array[array < 0.0]
    equity = np.cumsum(array)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    drawdown = float(np.max(peak[1:] - equity)) if array.size else 0.0
    return {
        "trade_count": int(array.size),
        "positive_trades": int(winners.size),
        "negative_trades": int(losers.size),
        "net_return_bps": float(array.sum()) if array.size else 0.0,
        "gross_winner_bps": float(winners.sum()) if winners.size else 0.0,
        "gross_loser_bps": float(losers.sum()) if losers.size else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if losers.size else None,
        "average_bps": float(array.mean()) if array.size else None,
        "median_bps": float(np.median(array)) if array.size else None,
        "worst_trade_bps": float(array.min()) if array.size else None,
        "max_drawdown_bps": drawdown,
    }


def _at(frame: pd.DataFrame, column: str, index: int) -> float | None:
    if column not in frame.columns or index < 0 or index >= len(frame):
        return None
    return _finite(frame[column].iloc[index])


def _net_at_close(frame: pd.DataFrame, entry: int, entry_price: float, horizon: int) -> float | None:
    index = entry + int(horizon) - 1
    close = _at(frame, "close", index)
    if close is None or entry_price <= 0.0:
        return None
    return float((close / entry_price - 1.0) * 10_000.0 - COST_BPS)


def _loss_family(row: dict[str, Any]) -> str:
    mfe = float(row["mfe_bps"])
    t_mfe = int(row["mfe_time_bars"])
    t_mae = int(row["mae_time_bars"])
    close24 = _finite(row.get("h24_net_bps"))
    if mfe < 100.0:
        return "NEVER_FOLLOWED_THROUGH"
    if close24 is not None and close24 > 0.0:
        return "LATE_PROFIT_COLLAPSE"
    if t_mfe <= 12:
        return "EARLY_UPSIDE_EXHAUSTION"
    if t_mae <= 12 and t_mfe > t_mae:
        return "RECOVERY_FAILED_AFTER_EARLY_MAE"
    return "MIXED_PATH_FAILURE"


def _winner_family(row: dict[str, Any]) -> str:
    mae = float(row["mae_bps"])
    giveback = float(row["giveback_bps"])
    efficiency = _finite(row.get("exit_efficiency"))
    t_mfe = int(row["mfe_time_bars"])
    t_mae = int(row["mae_time_bars"])
    if mae <= -100.0 and t_mae < t_mfe:
        return "RECOVERY_WINNER"
    if giveback >= 200.0 and efficiency is not None and efficiency < 0.50:
        return "HIGH_GIVEBACK_WINNER"
    if t_mfe >= 36:
        return "LATE_CONTINUATION_WINNER"
    return "CLEAN_OR_EARLY_WINNER"


def _build() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if not RECON_LEDGER.exists() or not RECON_REPORT.exists():
        raise FileNotFoundError("validated reconstruction artifacts are required")
    generated = pd.read_csv(RECON_LEDGER)
    reconstruction = json.loads(RECON_REPORT.read_text(encoding="utf-8"))
    if reconstruction.get("status") != "PARENT_PARITY_PASS":
        raise RuntimeError("reconstruction status is not PARENT_PARITY_PASS")
    scheduler = reconstruction.get("actual", {}).get("scheduler_diagnostics", {})
    if len(generated) != EXPECTED_TRADES:
        raise RuntimeError(f"expected {EXPECTED_TRADES} parent trades, got {len(generated)}")
    if abs(float(generated["parent_net_return_bps"].sum()) - EXPECTED_NET_BPS) > 1e-6:
        raise RuntimeError("frozen parent net mismatch")
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    numeric_columns = ("open", "high", "low", "close", *CONTEXT_COLUMNS)
    arrays = {
        symbol: {
            column: (
                pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
                if column in frame.columns else np.full(len(frame), np.nan, dtype=float)
            )
            for column in numeric_columns
        }
        for symbol, frame in frames.items()
    }

    path_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    for event in generated.sort_values(["signal_time", "symbol"], kind="stable").to_dict(orient="records"):
        symbol = str(event["symbol"])
        frame = frames[symbol]
        data = arrays[symbol]
        entry = int(event["entry_index"])
        source_exit = int(event["exit_index"])
        signal = int(event["signal_index"])
        entry_price = float(event["parent_entry_price"])
        last = min(entry + MAX_FORWARD_BARS - 1, len(frame) - 1)
        highs = data["high"][entry : source_exit + 1]
        lows = data["low"][entry : source_exit + 1]
        favorable = (highs / entry_price - 1.0) * 10_000.0
        adverse = (lows / entry_price - 1.0) * 10_000.0
        mfe = float(np.nanmax(favorable))
        mae = float(np.nanmin(adverse))
        mfe_time = int(np.nanargmax(favorable))
        mae_time = int(np.nanargmin(adverse))
        gross_realized = float(event["parent_net_return_bps"]) + COST_BPS
        giveback = float(mfe - gross_realized)
        exit_efficiency = float(gross_realized / mfe) if mfe > 0.0 else None

        running_mfe = -np.inf
        running_mae = np.inf
        last_high_bar = 0
        for index in range(entry, last + 1):
            age = index - entry
            high = float(data["high"][index])
            low = float(data["low"][index])
            close = float(data["close"][index])
            if not (math.isfinite(high) and math.isfinite(low) and math.isfinite(close)):
                continue
            favorable_now = (high / entry_price - 1.0) * 10_000.0
            adverse_now = (low / entry_price - 1.0) * 10_000.0
            new_high = favorable_now > running_mfe + 1e-12
            if new_high:
                running_mfe = favorable_now
                last_high_bar = age
            running_mae = min(running_mae, adverse_now)
            row = {
                "trade_id": str(event["trade_id"]),
                "symbol": symbol,
                "signal_time": str(event["signal_time"]),
                "entry_time": str(event["parent_entry_time"]),
                "source_exit_time": str(event["parent_exit_time"]),
                "bar_time": frame.index[index].isoformat(),
                "bar_age": age,
                "inside_source_trade": bool(index <= source_exit),
                "source_holding_bars": int(source_exit - entry + 1),
                "close_return_bps": float((close / entry_price - 1.0) * 10_000.0),
                "high_return_bps": float(favorable_now),
                "low_return_bps": float(adverse_now),
                "running_mfe_bps": float(running_mfe),
                "running_mae_bps": float(running_mae),
                "new_high": bool(new_high),
                "bars_since_high": int(age - last_high_bar),
            }
            for column in CONTEXT_COLUMNS:
                value = float(data[column][index])
                row[column] = value if math.isfinite(value) else None
            path_rows.append(row)

        trade = {
            "trade_id": str(event["trade_id"]),
            "symbol": symbol,
            "signal_time": str(event["signal_time"]),
            "entry_time": str(event["parent_entry_time"]),
            "exit_time": str(event["parent_exit_time"]),
            "signal_index": signal,
            "entry_index": entry,
            "exit_index": source_exit,
            "holding_bars": int(source_exit - entry + 1),
            "entry_price": entry_price,
            "source_net_bps": float(event["parent_net_return_bps"]),
            "outcome": "WIN" if float(event["parent_net_return_bps"]) > 0.0 else "LOSS",
            "mfe_bps": mfe,
            "mae_bps": mae,
            "mfe_time_bars": mfe_time,
            "mae_time_bars": mae_time,
            "giveback_bps": giveback,
            "exit_efficiency": exit_efficiency,
        }
        for horizon in HORIZONS:
            trade[f"h{horizon}_net_bps"] = _net_at_close(frame, entry, entry_price, horizon)
        for hours in (6, 12, 24, 48):
            index = source_exit + hours
            close = _at(frame, "close", index)
            trade[f"post_exit_{hours}h_entry_net_bps"] = (
                float((close / entry_price - 1.0) * 10_000.0 - COST_BPS)
                if close is not None else None
            )
            exit_close = _at(frame, "close", source_exit)
            trade[f"post_exit_{hours}h_incremental_bps"] = (
                float((close / exit_close - 1.0) * 10_000.0)
                if close is not None and exit_close is not None and exit_close > 0.0 else None
            )
        trade["path_family"] = _winner_family(trade) if trade["outcome"] == "WIN" else _loss_family(trade)
        trade_rows.append(trade)

    return pd.DataFrame(trade_rows), pd.DataFrame(path_rows), scheduler


def _group_report(frame: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    rows = []
    for value, group in frame.groupby(column, dropna=False, sort=True):
        summary = _summary(group["source_net_bps"].tolist())
        rows.append({
            column: str(value),
            **summary,
            "median_mfe_bps": float(group["mfe_bps"].median()),
            "median_mae_bps": float(group["mae_bps"].median()),
            "median_mfe_time_bars": float(group["mfe_time_bars"].median()),
            "median_mae_time_bars": float(group["mae_time_bars"].median()),
            "median_giveback_bps": float(group["giveback_bps"].median()),
            "median_exit_efficiency": float(group["exit_efficiency"].dropna().median()) if group["exit_efficiency"].notna().any() else None,
        })
    return rows


def _horizon_report(trades: pd.DataFrame) -> list[dict[str, Any]]:
    ordered = trades.sort_values(["signal_time", "symbol"], kind="stable")
    lockbox_start = max(0, len(ordered) - 50)
    rows = []
    for horizon in HORIZONS:
        column = f"h{horizon}_net_bps"
        covered = ordered.loc[ordered[column].notna()].copy()
        full = _summary(covered[column].tolist())
        lockbox = _summary(covered.iloc[lockbox_start:][column].tolist()) if len(covered) == len(ordered) else _summary(covered.tail(50)[column].tolist())
        folds = [
            _summary(covered.iloc[indexes][column].tolist())["net_return_bps"]
            for indexes in np.array_split(np.arange(len(covered)), 5)
            if len(indexes)
        ]
        rows.append({
            "horizon": horizon,
            "coverage": int(len(covered)),
            "full": full,
            "lockbox_last50": lockbox,
            "walk_forward_equal_folds_bps": folds,
            "positive_folds": int(sum(float(value) > 0.0 for value in folds)),
            "paired_diagnostic_only": True,
        })
    return rows


def _winner_loss_path_separation(paths: pd.DataFrame, trades: pd.DataFrame) -> list[dict[str, Any]]:
    outcomes = trades.set_index("trade_id")["outcome"]
    frame = paths.copy()
    frame["outcome"] = frame["trade_id"].map(outcomes)
    rows = []
    for age in (0, 3, 6, 12, 18, 24, 36, 47):
        point = frame.loc[frame["bar_age"] == age]
        for outcome in ("WIN", "LOSS"):
            group = point.loc[point["outcome"] == outcome]
            if group.empty:
                continue
            item = {
                "bar_age": age,
                "outcome": outcome,
                "count": int(len(group)),
                "median_close_return_bps": float(group["close_return_bps"].median()),
                "median_running_mfe_bps": float(group["running_mfe_bps"].median()),
                "median_running_mae_bps": float(group["running_mae_bps"].median()),
                "median_bars_since_high": float(group["bars_since_high"].median()),
            }
            for column in ("flow_delta", "flow_z48", "oi_pct_6", "oi_pct_24", "funding_z_48", "relative_strength_24", "atr_rank_240"):
                values = pd.to_numeric(group[column], errors="coerce").dropna()
                item[f"median_{column}"] = float(values.median()) if len(values) else None
            rows.append(item)
    return rows


def build_report() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    trades, paths, scheduler = _build()
    base = _summary(trades["source_net_bps"].tolist())
    if base["trade_count"] != EXPECTED_TRADES or abs(base["net_return_bps"] - EXPECTED_NET_BPS) > 1e-6:
        raise RuntimeError("autopsy population drift")
    report = {
        "schema_version": VERSION,
        "report": "LONG_69K_RAW_PARENT_DEEP_AUTOPSY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "scope": {
            "parent": "frozen raw parent only",
            "trade_count": EXPECTED_TRADES,
            "adds": False,
            "stop_overlay": False,
            "wallet_sizing": False,
            "max_forward_bars": MAX_FORWARD_BARS,
        },
        "canonical": base,
        "scheduler": scheduler,
        "by_outcome": _group_report(trades, "outcome"),
        "by_path_family": _group_report(trades, "path_family"),
        "by_symbol": _group_report(trades, "symbol"),
        "symbol_path_family": [
            {"symbol": str(symbol), "families": _group_report(group, "path_family")}
            for symbol, group in trades.groupby("symbol", sort=True)
        ],
        "horizon_frontier": _horizon_report(trades),
        "winner_loss_path_separation": _winner_loss_path_separation(paths, trades),
        "exit_efficiency": {
            "winner_median": float(trades.loc[trades["outcome"] == "WIN", "exit_efficiency"].median()),
            "winner_median_giveback_bps": float(trades.loc[trades["outcome"] == "WIN", "giveback_bps"].median()),
            "loss_median_mfe_bps": float(trades.loc[trades["outcome"] == "LOSS", "mfe_bps"].median()),
            "losses_with_mfe_ge_100": int(((trades["outcome"] == "LOSS") & (trades["mfe_bps"] >= 100.0)).sum()),
            "losses_with_mfe_ge_200": int(((trades["outcome"] == "LOSS") & (trades["mfe_bps"] >= 200.0)).sum()),
        },
        "artifacts": {},
        "decision": {
            "status": "AUTOPSY_COMPLETE_RESEARCH_ONLY",
            "next": "Use the fixed path families to formulate pre-registered exit/invalidation hypotheses; rerun any accepted policy from the raw signal stream with the scheduler.",
        },
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, trades, paths


def _markdown(report: dict[str, Any]) -> str:
    base = report["canonical"]
    lines = [
        "# Raw 69k LONG parent deep autopsy",
        "",
        f"Canonical: **{base['trade_count']} trades / {base['net_return_bps']:,.2f} bps / PF {base['profit_factor']:.2f}**",
        "",
        "## Path families",
        "",
        "| Family | Trades | Net bps | PF | Median MFE | Median MAE | Median giveback |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["by_path_family"]:
        lines.append(
            f"| {row['path_family']} | {row['trade_count']} | {row['net_return_bps']:,.1f} | "
            f"{float(row['profit_factor'] or 0):.2f} | {row['median_mfe_bps']:,.1f} | {row['median_mae_bps']:,.1f} | {row['median_giveback_bps']:,.1f} |"
        )
    lines.extend(["", "## Coins", "", "| Coin | Trades | Net bps | PF | Median MFE | Median MAE |", "|---|---:|---:|---:|---:|---:|"])
    for row in report["by_symbol"]:
        lines.append(f"| {row['symbol']} | {row['trade_count']} | {row['net_return_bps']:,.1f} | {float(row['profit_factor'] or 0):.2f} | {row['median_mfe_bps']:,.1f} | {row['median_mae_bps']:,.1f} |")
    lines.extend(["", "## Paired horizon frontier", "", "| Horizon | Coverage | Net bps | PF | Lockbox bps | Positive folds |", "|---:|---:|---:|---:|---:|---:|"])
    for row in report["horizon_frontier"]:
        lines.append(f"| H{row['horizon']} | {row['coverage']} | {row['full']['net_return_bps']:,.1f} | {float(row['full']['profit_factor'] or 0):.2f} | {row['lockbox_last50']['net_return_bps']:,.1f} | {row['positive_folds']}/{len(row['walk_forward_equal_folds_bps'])} |")
    lines.extend(["", "> Horizon rows are paired diagnostics; scheduler-aware raw-stream replay is required before adoption.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(REPORT))
    parser.add_argument("--markdown", default=str(MARKDOWN))
    parser.add_argument("--trades", default=str(TRADE_CSV))
    parser.add_argument("--paths", default=str(PATH_CSV))
    args = parser.parse_args()
    report, trades, paths = build_report()
    report_path = Path(args.save).resolve()
    md_path = Path(args.markdown).resolve()
    trade_path = Path(args.trades).resolve()
    path_path = Path(args.paths).resolve()
    for path in (report_path, md_path, trade_path, path_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(trade_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    paths.to_csv(path_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["artifacts"] = {
        "trade_csv": {"path": str(trade_path.relative_to(ROOT)).replace("\\", "/"), "rows": len(trades), "sha256": _sha256(trade_path)},
        "hourly_path_csv": {"path": str(path_path.relative_to(ROOT)).replace("\\", "/"), "rows": len(paths), "sha256": _sha256(path_path)},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "canonical": report["canonical"],
        "path_families": report["by_path_family"],
        "coins": report["by_symbol"],
        "horizons": [{"h": x["horizon"], "net": x["full"]["net_return_bps"], "lockbox": x["lockbox_last50"]["net_return_bps"], "folds": x["positive_folds"]} for x in report["horizon_frontier"]],
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
