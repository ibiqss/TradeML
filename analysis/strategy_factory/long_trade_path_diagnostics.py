# -*- coding: utf-8 -*-
"""Separate classic LONG winners and losers by their causal price path.

This report is deliberately diagnostic: it never chooses an entry gate or
creates a candidate.  It reconstructs each frozen 48-bar trade path from the
same historical frame used by the canonical ledger, then compares early-peak
losses, early-peak winners, late-continuation winners and late-peak losses.
Protection variants are joined by the immutable signal/entry key so winner
cuts can be audited instead of inferred from aggregate PnL.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402


CHECKPOINTS = (3, 6, 12, 24, 36, 48)


def _number(value: Any) -> float:
    try:
        if isinstance(value, str):
            value = value.replace(",", ".")
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    # Canonical replay artifacts carry integer candle indices.  Prefer them
    # because legacy exports used Europe/Istanbul wall-clock strings while v2
    # exports use UTC ISO timestamps; matching by text would miss every pair.
    if row.get("signal_index") not in (None, "") and row.get("entry_index") not in (None, ""):
        try:
            return (
                str(row.get("symbol", "")),
                f"idx:{int(float(row['signal_index']))}",
                f"idx:{int(float(row['entry_index']))}",
            )
        except (TypeError, ValueError):
            pass

    def _time(value: Any) -> str:
        try:
            # Legacy ledgers use ``DD.MM.YYYY HH:MM`` while replay exports use
            # ISO-8601 UTC.  Parse the unambiguous ISO form first to avoid
            # dayfirst warnings and then fall back to the legacy form.
            if isinstance(value, str) and "T" in value:
                parsed = pd.to_datetime(value, utc=True)
            else:
                parsed = pd.to_datetime(value, dayfirst=True, utc=True)
            return parsed.isoformat()
        except (TypeError, ValueError):
            return str(value)

    return (
        str(row.get("symbol", "")),
        _time(row.get("signal_time", "")),
        _time(row.get("entry_time", "")),
    )


def _group(row: dict[str, Any]) -> str:
    loss = float(row["net_return_bps"]) <= 0.0
    time_to_mfe = int(row["time_to_mfe_bars"])
    if loss and time_to_mfe <= 6:
        return "early_peak_loss"
    if not loss and time_to_mfe <= 6:
        return "early_peak_winner"
    if loss and time_to_mfe > 24:
        return "late_peak_loss"
    if not loss and time_to_mfe > 24:
        return "late_continuation_winner"
    return "middle_path"


def _path_metrics(frame: pd.DataFrame, entry_index: int, horizon: int = 48) -> dict[str, Any]:
    entry = float(frame.iloc[entry_index]["open"])
    end = min(len(frame), entry_index + int(horizon))
    window = frame.iloc[entry_index:end]
    high = pd.to_numeric(window["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(window["low"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(window["close"], errors="coerce").to_numpy(dtype=float)
    favorable_high = (high - entry) / entry * 10000.0
    adverse_low = (low - entry) / entry * 10000.0
    favorable_close = (close - entry) / entry * 10000.0
    running_mfe = np.maximum.accumulate(favorable_high)
    new_high = favorable_high > np.concatenate(([0.0], running_mfe[:-1]))
    bars_since_high = np.zeros(len(window), dtype=int)
    for i in range(len(window)):
        if bool(new_high[i]):
            bars_since_high[i] = 0
        elif i:
            bars_since_high[i] = bars_since_high[i - 1] + 1
    out: dict[str, Any] = {
        "entry_price": entry,
        "path_bars": int(len(window)),
        "mfe_bps_path": float(np.nanmax(favorable_high)) if len(window) else 0.0,
        "mae_bps_path": float(np.nanmin(adverse_low)) if len(window) else 0.0,
        "new_high_count": int(new_high.sum()),
        "stale8_observed": bool(
            any((i + 1) >= 8 and int(bars_since_high[i]) >= 8 for i in range(len(window)))
        ),
        "stale8_close_nonpositive": bool(
            any(
                (i + 1) >= 8
                and int(bars_since_high[i]) >= 8
                and float(favorable_close[i]) <= 0.0
                for i in range(len(window))
            )
        ),
    }
    for checkpoint in CHECKPOINTS:
        n = min(int(checkpoint), len(window))
        if n <= 0:
            continue
        out[f"mfe_{checkpoint}_bps"] = float(np.nanmax(favorable_high[:n]))
        out[f"mae_{checkpoint}_bps"] = float(np.nanmin(adverse_low[:n]))
        out[f"close_{checkpoint}_bps"] = float(favorable_close[n - 1])
        out[f"bars_since_high_{checkpoint}"] = int(bars_since_high[n - 1])
    return out


def _aggregate(data: pd.DataFrame) -> list[dict[str, Any]]:
    numeric = [
        "net_return_bps",
        "gross_return_bps",
        "mfe_bps",
        "mae_bps",
        "time_to_mfe_bars",
        "time_to_mae_bars",
        "mfe_3_bps",
        "mfe_6_bps",
        "mfe_12_bps",
        "mfe_24_bps",
        "mfe_36_bps",
        "mfe_48_bps",
        "mae_6_bps",
        "mae_12_bps",
        "mae_24_bps",
        "mae_36_bps",
        "mae_48_bps",
        "close_6_bps",
        "close_12_bps",
        "close_24_bps",
        "close_36_bps",
        "close_48_bps",
        "bars_since_high_12",
        "bars_since_high_24",
        "bars_since_high_36",
        "bars_since_high_48",
    ]
    rows: list[dict[str, Any]] = []
    for group, subset in data.groupby("path_group", sort=False):
        item: dict[str, Any] = {
            "path_group": str(group),
            "trade_count": int(len(subset)),
            "loss_count": int((subset["net_return_bps"] <= 0.0).sum()),
            "net_return_bps": float(subset["net_return_bps"].sum()),
            "gross_return_bps": float(subset["gross_return_bps"].sum()),
            "avg_net_bps": float(subset["net_return_bps"].mean()),
            "median_net_bps": float(subset["net_return_bps"].median()),
            "stale8_observed_count": int(subset["stale8_observed"].sum()),
            "stale8_close_nonpositive_count": int(subset["stale8_close_nonpositive"].sum()),
        }
        for column in numeric:
            if column in subset:
                values = pd.to_numeric(subset[column], errors="coerce").dropna()
                if len(values):
                    item[f"median_{column}"] = float(values.median())
        rows.append(item)
    return rows


def _variant_cuts(base: pd.DataFrame, variant_path: Path) -> dict[str, Any] | None:
    if not variant_path.exists():
        return None
    variant = pd.read_csv(variant_path, decimal=",")
    variant_by_key = {_key(row): row for row in variant.to_dict("records")}
    cuts: list[dict[str, Any]] = []
    for row in base.to_dict("records"):
        if float(row["net_return_bps"]) <= 0.0:
            continue
        other = variant_by_key.get(_key(row))
        if other is None:
            continue
        variant_net = _number(other.get("net_return_bps"))
        if variant_net >= float(row["net_return_bps"]):
            continue
        cuts.append(
            {
                "path_group": row["path_group"],
                "baseline_net_bps": float(row["net_return_bps"]),
                "variant_net_bps": variant_net,
                "delta_net_bps": variant_net - float(row["net_return_bps"]),
                "variant_exit_reason": str(other.get("exit_reason", "")),
                "variant_exit_index": int(_number(other.get("exit_index"))),
                "mfe_bps": float(row["mfe_bps"]),
                "time_to_mfe_bars": int(row["time_to_mfe_bars"]),
                "time_to_mae_bars": int(row["time_to_mae_bars"]),
            }
        )
    cut_frame = pd.DataFrame(cuts)
    worsened = int(len(cuts))
    flipped = int(sum(float(item["variant_net_bps"]) <= 0.0 for item in cuts))
    return {
        "variant_path": str(variant_path.relative_to(ROOT)).replace("\\", "/"),
        "winner_worsened_count": worsened,
        "winner_worsened_net_delta_bps": float(cut_frame["delta_net_bps"].sum()) if len(cut_frame) else 0.0,
        "winner_flipped_negative_count": flipped,
        "winner_flipped_negative_net_delta_bps": float(cut_frame.loc[cut_frame["variant_net_bps"] <= 0.0, "delta_net_bps"].sum()) if len(cut_frame) else 0.0,
        "by_path_group": (
            cut_frame.groupby("path_group").agg(
                count=("delta_net_bps", "size"),
                delta_net_bps=("delta_net_bps", "sum"),
                median_mfe_bps=("mfe_bps", "median"),
                median_time_to_mfe_bars=("time_to_mfe_bars", "median"),
                median_time_to_mae_bars=("time_to_mae_bars", "median"),
            ).reset_index().to_dict("records")
            if len(cut_frame)
            else []
        ),
    }


def run(
    *,
    scope_days: int = 730,
    ledger_path: Path | None = None,
    variant_dir: Path | None = None,
) -> dict[str, Any]:
    frames, _, *_ = _prepare(side="LONG", scope_days=scope_days)
    if ledger_path is None:
        ledger_path = ROOT / "analysis/reports/classic_long_risk0p5pct/all_context_upside_slope05_lat2_fixed48__raw_trades.csv"
    raw_rows = list(csv.DictReader(ledger_path.open(encoding="utf-8-sig")))
    records: list[dict[str, Any]] = []
    for row in raw_rows:
        base = {
            "symbol": str(row["symbol"]),
            "signal_time": str(row["signal_time"]),
            "entry_time": str(row["entry_time"]),
            "signal_index": int(_number(row.get("signal_index"))),
            "entry_index": int(_number(row.get("entry_index"))),
            "net_return_bps": _number(row.get("net_return_bps")),
            "gross_return_bps": _number(row.get("gross_return_bps")),
            "mfe_bps": _number(row.get("mfe_bps")),
            "mae_bps": _number(row.get("mae_bps")),
            "time_to_mfe_bars": int(_number(row.get("time_to_mfe_bars"))),
            "time_to_mae_bars": int(_number(row.get("time_to_mae_bars"))),
        }
        path = _path_metrics(frames[base["symbol"]], int(row["entry_index"]), horizon=48)
        base.update(path)
        base["path_group"] = _group(base)
        records.append(base)
    data = pd.DataFrame(records)
    if variant_dir is None:
        variant_dir = ROOT / "analysis/reports/raw_trades/long_dynamic_sl_730d_20260827"
    pattern_counts = {
        "early_peak_all": {
            "trade_count": int((data["time_to_mfe_bars"] <= 6).sum()),
            "loss_count": int(((data["time_to_mfe_bars"] <= 6) & (data["net_return_bps"] <= 0)).sum()),
            "winner_count": int(((data["time_to_mfe_bars"] <= 6) & (data["net_return_bps"] > 0)).sum()),
            "net_return_bps": float(data.loc[data["time_to_mfe_bars"] <= 6, "net_return_bps"].sum()),
        },
        "early_peak_loss": {
            "trade_count": int(((data["time_to_mfe_bars"] <= 6) & (data["net_return_bps"] <= 0)).sum()),
            "net_return_bps": float(data.loc[(data["time_to_mfe_bars"] <= 6) & (data["net_return_bps"] <= 0), "net_return_bps"].sum()),
        },
        "late_continuation_winner": {
            "trade_count": int(((data["time_to_mfe_bars"] > 24) & (data["net_return_bps"] > 0)).sum()),
            "net_return_bps": float(data.loc[(data["time_to_mfe_bars"] > 24) & (data["net_return_bps"] > 0), "net_return_bps"].sum()),
        },
        "mfe_le_50_loss": {
            "trade_count": int(((data["mfe_bps"] <= 50) & (data["net_return_bps"] <= 0)).sum()),
            "net_return_bps": float(data.loc[(data["mfe_bps"] <= 50) & (data["net_return_bps"] <= 0), "net_return_bps"].sum()),
        },
        "worst_50_loss_share": float(
            data.nsmallest(50, "gross_return_bps")["gross_return_bps"].sum()
            / data.loc[data["gross_return_bps"] < 0, "gross_return_bps"].sum()
        ),
    }
    variants = {
        "mfe_step_sl": _variant_cuts(data, variant_dir / "mfe_step_sl__trades.csv"),
        "mfe_step_sl_stale8": _variant_cuts(data, variant_dir / "mfe_step_sl_stale8__trades.csv"),
    }
    return {
        "schema_version": "long_trade_path_diagnostics_v1",
        "report": "LONG_TRADE_PATH_DIAGNOSTICS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "timeframe": "1h", "horizon_bars": 48, "entry_latency_bars": 2},
        "ledger": {"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "row_count": int(len(data))},
        "group_definition": {
            "early_peak_loss": "net <= 0 and final MFE time <= 6 bars",
            "early_peak_winner": "net > 0 and final MFE time <= 6 bars",
            "late_peak_loss": "net <= 0 and final MFE time > 24 bars",
            "late_continuation_winner": "net > 0 and final MFE time > 24 bars",
            "middle_path": "all other trades",
        },
        "pattern_counts": pattern_counts,
        "group_summaries": _aggregate(data),
        "variant_winner_cuts": variants,
        "interpretation": "MFE/MAE path labels are diagnostic. A protection rule is acceptable only if it improves the paired trade set without cutting the late-continuation winner population; no gate is promoted by this report.",
        "report_hash": canonical_hash({"scope_days": scope_days, "pattern_counts": pattern_counts, "group_summaries": _aggregate(data), "variant_winner_cuts": variants}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--ledger", default="analysis/reports/classic_long_risk0p5pct/all_context_upside_slope05_lat2_fixed48__raw_trades.csv")
    parser.add_argument("--variant-dir", default="analysis/reports/raw_trades/long_dynamic_sl_730d_20260827")
    parser.add_argument("--save", default="analysis/reports/long_trade_path_diagnostics_730d_20260827.json")
    args = parser.parse_args()
    ledger = Path(args.ledger)
    if not ledger.is_absolute():
        ledger = ROOT / ledger
    variant_dir = Path(args.variant_dir)
    if not variant_dir.is_absolute():
        variant_dir = ROOT / variant_dir
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    report = run(scope_days=max(60, int(args.scope_days)), ledger_path=ledger, variant_dir=variant_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | n={report['ledger']['row_count']}")
    for item in report["group_summaries"]:
        print(f"{item['path_group']} | n={item['trade_count']} net={item['net_return_bps']:.1f} stale8_nonpos={item['stale8_close_nonpositive_count']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
