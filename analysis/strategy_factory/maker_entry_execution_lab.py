# -*- coding: utf-8 -*-
"""Causal 5m maker-entry versus taker-entry execution study.

The frozen 1h signal and scheduled exit are unchanged.  A post-only limit is
placed at the original entry decision time and may fill only when a later 5m
bar actually trades through its limit.  Unfilled orders are either cancelled
or converted to a taker entry after the declared timeout.  Fee savings alone
can never pass this lab: missed winners, avoided losers, fill latency, and
adverse fallback prices are all attributed explicitly.

This is research-only and cannot create a strategy candidate or shadow bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.economic_optimization_lab import (  # noqa: E402
    DEFAULT_PROFILE,
    _attach_funding,
    _load_candidate_ledger,
    _metrics,
    _profile,
)


VERSION = "maker_entry_execution_lab_v1"
DEFAULT_JSON = ROOT / "analysis/reports/five_strategy_maker_entry_execution_20260903.json"
DEFAULT_CSV = ROOT / "analysis/reports/five_strategy_maker_entry_execution_20260903.csv"
DEFAULT_LEDGER = ROOT / "analysis/reports/five_strategy_maker_entry_trade_attribution_20260903.csv"
DEFAULT_MD = ROOT / "analysis/reports/five_strategy_maker_entry_execution_20260903.md"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_5m(symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = ROOT / "data/historical" / f"{symbol}USDT_5m.parquet"
    frame = pd.read_parquet(path, columns=["timestamp", "open", "high", "low", "close"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp").set_index("timestamp")
    return frame, {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": _sha256(path),
        "rows": int(len(frame)),
        "start": frame.index.min().isoformat(),
        "end": frame.index.max().isoformat(),
    }


def _gross_return_bps(side: str, entry: float, exit_: float) -> float:
    if str(side).upper() == "LONG":
        return (float(exit_) / float(entry) - 1.0) * 10000.0
    # Canonical futures research ledgers use entry notional as denominator
    # for both directions: SHORT return = (entry - exit) / entry.
    return ((float(entry) - float(exit_)) / float(entry)) * 10000.0


def _simulate_trade(
    row: Mapping[str, Any],
    bars: pd.DataFrame,
    *,
    limit_offset_bps: float,
    timeout_bars: int,
    unfilled_policy: str,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    taker_slippage_bps: float = 5.0,
) -> dict[str, Any]:
    side = str(row["side"]).upper()
    entry_time = pd.Timestamp(row["entry_time"])
    exit_time = pd.Timestamp(row["exit_time"])
    reference_entry = float(row["entry_price"])
    exit_price = float(row["exit_price"])
    start = int(bars.index.searchsorted(entry_time, side="left"))
    if start >= len(bars) or bars.index[start] >= exit_time:
        return {"status": "DATA_MISSING"}
    limit = reference_entry * (1.0 - limit_offset_bps / 10000.0) if side == "LONG" else reference_entry * (1.0 + limit_offset_bps / 10000.0)
    fill_index: int | None = None
    end = min(len(bars), start + max(1, int(timeout_bars)))
    for index in range(start, end):
        if bars.index[index] >= exit_time:
            break
        low, high = float(bars.iloc[index]["low"]), float(bars.iloc[index]["high"])
        touched = low <= limit if side == "LONG" else high >= limit
        if touched:
            fill_index = index
            break

    original_funding = float(row.get("funding_pnl_bps", 0.0) or 0.0)
    original_net = float(row["gross_return_bps"]) - 20.0 + original_funding
    result: dict[str, Any] = {
        "candidate_id": row["candidate_id"],
        "symbol": row["symbol"],
        "side": side,
        "entry_time": entry_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "limit_offset_bps": float(limit_offset_bps),
        "post_only_confidence": "UNPROVABLE_AT_TOUCH_PRICE" if float(limit_offset_bps) <= 0.0 else "OHLC_TOUCH_PROXY",
        "timeout_bars_5m": int(timeout_bars),
        "unfilled_policy": unfilled_policy,
        "original_configured_funding_net_bps": original_net,
        "limit_price": float(limit),
        "maker_filled": fill_index is not None,
        "fallback_taker": False,
        "cancelled": False,
        "status": "FILLED_MAKER" if fill_index is not None else "UNFILLED",
    }
    if fill_index is not None:
        actual_entry = float(limit)
        actual_time = bars.index[fill_index]
        execution_cost = maker_fee_bps + taker_fee_bps + taker_slippage_bps
    elif unfilled_policy == "fallback_taker":
        fallback_index = min(len(bars) - 1, start + max(1, int(timeout_bars)))
        if bars.index[fallback_index] >= exit_time:
            result.update({"status": "CANCELLED_NO_TIME", "cancelled": True, "economic_net_return_bps": 0.0})
            actual_entry = None
            actual_time = None
            execution_cost = 0.0
        else:
            actual_entry = float(bars.iloc[fallback_index]["open"])
            actual_time = bars.index[fallback_index]
            execution_cost = 2.0 * (taker_fee_bps + taker_slippage_bps)
            result.update({"status": "FILLED_FALLBACK_TAKER", "fallback_taker": True})
    else:
        actual_entry = None
        actual_time = None
        execution_cost = 0.0
        result.update({"status": "CANCELLED", "cancelled": True, "economic_net_return_bps": 0.0})

    if actual_entry is not None and actual_time is not None:
        gross = _gross_return_bps(side, actual_entry, exit_price)
        net = gross - execution_cost + original_funding
        improvement = _gross_return_bps(side, reference_entry, actual_entry) * -1.0
        # Direct expression is clearer for the two sides: positive means the
        # executed entry is better than the original market reference.
        improvement = ((reference_entry - actual_entry) / reference_entry * 10000.0) if side == "LONG" else ((actual_entry - reference_entry) / reference_entry * 10000.0)
        result.update(
            {
                "actual_entry_time": actual_time.isoformat(),
                "actual_entry_price": actual_entry,
                "fill_latency_minutes": float((actual_time - entry_time).total_seconds() / 60.0),
                "entry_price_improvement_bps": float(improvement),
                "execution_cost_bps": float(execution_cost),
                "gross_return_bps": float(gross),
                "funding_pnl_bps": original_funding,
                "economic_net_return_bps": float(net),
            }
        )
    result.setdefault("actual_entry_time", None)
    result.setdefault("actual_entry_price", None)
    result.setdefault("fill_latency_minutes", None)
    result.setdefault("entry_price_improvement_bps", None)
    result.setdefault("execution_cost_bps", execution_cost)
    result.setdefault("gross_return_bps", None)
    result.setdefault("funding_pnl_bps", original_funding)
    result.setdefault("economic_net_return_bps", 0.0)
    result["delta_vs_original_bps"] = float(result["economic_net_return_bps"] - original_net)
    result["missed_winner_bps"] = float(max(original_net, 0.0)) if result["cancelled"] else 0.0
    result["avoided_loser_bps"] = float(max(-original_net, 0.0)) if result["cancelled"] else 0.0
    return result


def _folds(frame: pd.DataFrame, count: int = 6) -> dict[str, Any]:
    ordered = frame.sort_values(["exit_time", "symbol"], kind="stable").reset_index(drop=True)
    chunks = np.array_split(np.arange(len(ordered)), count)
    results = []
    positive = 0
    for number, indexes in enumerate(chunks, start=1):
        sample = ordered.iloc[indexes]
        net = float(sample["economic_net_return_bps"].sum())
        positive += int(net > 0.0)
        results.append({"fold": number, "trade_count": int(len(sample)), "net_return_bps": net})
    return {"positive_folds": positive, "fold_count": count, "status": "PASS" if positive >= 5 else "FAIL", "folds": results}


def _summarize(rows: pd.DataFrame) -> dict[str, Any]:
    fill_mask = rows["status"].isin(["FILLED_MAKER", "FILLED_FALLBACK_TAKER"])
    maker_mask = rows["status"].eq("FILLED_MAKER")
    fallback_mask = rows["status"].eq("FILLED_FALLBACK_TAKER")
    end = pd.to_datetime(rows["exit_time"], utc=True).max()
    start = pd.to_datetime(rows["entry_time"], utc=True).min()
    holdout_start = start + (end - start) * 0.70
    recent = rows[pd.to_datetime(rows["exit_time"], utc=True) >= end - pd.Timedelta(days=120)]
    holdout = rows[pd.to_datetime(rows["exit_time"], utc=True) >= holdout_start]
    metrics = _metrics(rows, "economic_net_return_bps")
    return {
        **metrics,
        "maker_fill_rate_pct": float(100.0 * maker_mask.mean()),
        "effective_fill_rate_pct": float(100.0 * fill_mask.mean()),
        "fallback_rate_pct": float(100.0 * fallback_mask.mean()),
        "cancel_rate_pct": float(100.0 * rows["cancelled"].mean()),
        "average_fill_latency_minutes": float(pd.to_numeric(rows.loc[fill_mask, "fill_latency_minutes"], errors="coerce").mean()) if fill_mask.any() else None,
        "average_entry_price_improvement_bps": float(pd.to_numeric(rows.loc[maker_mask, "entry_price_improvement_bps"], errors="coerce").mean()) if maker_mask.any() else None,
        "missed_winner_bps": float(rows["missed_winner_bps"].sum()),
        "avoided_loser_bps": float(rows["avoided_loser_bps"].sum()),
        "net_delta_vs_original_bps": float(rows["delta_vs_original_bps"].sum()),
        "recent_120d_net_bps": float(recent["economic_net_return_bps"].sum()),
        "holdout_net_bps": float(holdout["economic_net_return_bps"].sum()),
        "walk_forward": _folds(rows),
    }


def run(profile_path: Path = DEFAULT_PROFILE) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, str]:
    profile = _profile(profile_path)
    maker = profile["maker_entry_research"]
    frames: dict[str, pd.DataFrame] = {}
    data_lineage: dict[str, Any] = {}
    for symbol in ("BTC", "ETH", "SOL"):
        frames[symbol], data_lineage[symbol] = _load_5m(symbol)
    summary_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    candidate_reports: list[dict[str, Any]] = []
    for candidate_id, spec in profile["candidate_ledgers"].items():
        ledger, lineage = _load_candidate_ledger(candidate_id, spec)
        ledger, _ = _attach_funding(ledger)
        candidate_result_count = 0
        for offset in maker["limit_offsets_bps"]:
            for timeout in maker["timeouts_bars"]:
                for policy in maker["unfilled_policies"]:
                    rows = pd.DataFrame(
                        [
                            _simulate_trade(
                                row,
                                frames[str(row["symbol"])],
                                limit_offset_bps=float(offset),
                                timeout_bars=int(timeout),
                                unfilled_policy=str(policy),
                            )
                            for row in ledger.to_dict("records")
                        ]
                    )
                    data_missing = int(rows["status"].eq("DATA_MISSING").sum())
                    valid = rows[~rows["status"].eq("DATA_MISSING")].copy()
                    if valid.empty:
                        continue
                    summary = _summarize(valid)
                    summary_rows.append(
                        {
                            "candidate_id": candidate_id,
                            "limit_offset_bps": float(offset),
                            "post_only_confidence": "UNPROVABLE_AT_TOUCH_PRICE" if float(offset) <= 0.0 else "OHLC_TOUCH_PROXY",
                            "timeout_bars_5m": int(timeout),
                            "timeout_minutes": int(timeout) * 5,
                            "unfilled_policy": str(policy),
                            "data_missing_trades": data_missing,
                            **{key: value for key, value in summary.items() if key != "walk_forward"},
                            "walk_forward_status": summary["walk_forward"]["status"],
                            "walk_forward_positive_folds": summary["walk_forward"]["positive_folds"],
                        }
                    )
                    for item in valid.to_dict("records"):
                        trade_rows.append(item)
                    candidate_result_count += 1
        candidate_reports.append(
            {
                "candidate_id": candidate_id,
                "source": lineage,
                "configuration_count": candidate_result_count,
                "decision": "RESEARCH_MORE_NO_ORDER_PROFILE_SELECTED",
            }
        )
    summary_frame = pd.DataFrame(summary_rows)
    trade_frame = pd.DataFrame(trade_rows)
    report = {
        "schema_version": VERSION,
        "report": "FIVE_STRATEGY_MAKER_ENTRY_EXECUTION",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "profile": str(profile_path.relative_to(ROOT)).replace("\\", "/"),
        "contract": {
            "signal_and_exit": "frozen",
            "maker_fill": "causal 5m low/high touch after original entry decision",
            "zero_offset_policy": "diagnostic upper bound only; a touch-price order is not provably post-only without book state",
            "maker_fee_bps": 2.0,
            "taker_fee_bps": 5.0,
            "taker_slippage_bps": 5.0,
            "maker_adverse_selection": "captured by subsequent realised exit return, but queue position and partial fills remain unavailable",
            "selection": "no full-sample maximum may promote; WF/holdout plus shadow fill telemetry required",
        },
        "candidate_count": len(candidate_reports),
        "configuration_count": int(len(summary_frame)),
        "decision": "MAKER_EXECUTION_RESEARCH_READY_NO_PROFILE_SELECTED",
        "candidates": candidate_reports,
        "data_lineage": data_lineage,
        "limitations": [
            "5m OHLCV touch cannot prove queue position or full fill quantity.",
            "Existing scheduled exit time is preserved; this isolates entry execution instead of mixing exit alpha.",
            "Maker fee assumptions are profile inputs and must be refreshed from the actual account before shadow.",
            "A maker profile requires shadow fill telemetry before execution eligibility.",
        ],
    }
    lines = [
        "# Five-strategy maker-entry execution lab",
        "",
        "Post-only giriş 5m barlarda causal touch ile test edildi. Sinyal ve mevcut exit zamanı değiştirilmedi.",
        "",
        "**Karar: MAKER_EXECUTION_RESEARCH_READY_NO_PROFILE_SELECTED**",
        "",
        "Fee-only tasarruf sonucu seçim yapmaz. Fill oranı, kaçan winner, kaçınılan loser, fallback ve holdout/WF birlikte değerlendirilecek; queue/partial-fill gerçeği shadow telemetrisiyle tamamlanacak.",
        "",
    ]
    return report, summary_frame, trade_frame, "\n".join(lines)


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
    print(json.dumps({"decision": report["decision"], "configurations": len(summary), "artifacts": {key: str(value) for key, value in paths.items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
