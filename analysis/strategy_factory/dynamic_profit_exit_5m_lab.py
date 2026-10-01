# -*- coding: utf-8 -*-
"""5-minute execution layer for Sideways LONG dynamic profit management.

The 1H setup, entry, -650 bps guard and validated 18-hour extension are fixed.
Only trades that actually entered that extension are observed.  A 5m close may
arm or confirm an exit; execution is always the next 5m open.  The lab contains
four pre-registered mechanism families rather than a large threshold grid.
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

from analysis.strategy_factory.candidate_exit_engine_lab import BASE_COST_BPS, _funding_lookup, _funding_pnl_bps, _gross, _summary  # noqa: E402
from analysis.strategy_factory.dynamic_profit_exit_lab import CANDIDATE_ID, EXIT_LEDGER, GUARD, PROFIT_LEDGER, STATIC_POLICY  # noqa: E402


VERSION = "dynamic_profit_exit_5m_lab_v1"
DEFAULT_JSON = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_5m_20260904.json"
DEFAULT_CSV = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_5m_summary_20260904.csv"
DEFAULT_LEDGER = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_5m_trade_ledger_20260904.csv"
DEFAULT_MD = ROOT / "analysis/reports/sideways_long_dynamic_profit_exit_5m_20260904.md"


@dataclass(frozen=True)
class FiveMinutePolicy:
    name: str
    family: str
    minimum_age_bars: int
    arm_giveback_bps: float
    arm_stale_bars: int
    confirm_votes: int
    confirm_consecutive_bars: int
    post_static_only: bool = False
    maximum_post_static_bars: int = 0


def _policies() -> tuple[FiveMinutePolicy, ...]:
    return (
        FiveMinutePolicy("hour_warning_5m_confirm_balanced", "hour_warning_5m_confirm", 12, 250, 6, 2, 2),
        FiveMinutePolicy("hour_warning_5m_confirm_strict", "hour_warning_5m_confirm", 24, 350, 12, 3, 2),
        FiveMinutePolicy("native_two_stage_balanced", "native_two_stage", 36, 250, 6, 3, 2),
        FiveMinutePolicy("native_two_stage_strict", "native_two_stage", 48, 350, 12, 3, 3),
        FiveMinutePolicy("structure_break_balanced", "structure_break", 24, 200, 6, 3, 2),
        FiveMinutePolicy("structure_break_strict", "structure_break", 36, 300, 12, 4, 2),
        FiveMinutePolicy("post18_renewal_6h", "post_static_renewal", 0, 250, 6, 3, 2, True, 72),
        FiveMinutePolicy("post18_renewal_12h", "post_static_renewal", 0, 300, 12, 3, 2, True, 144),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_5m(symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    price_path = ROOT / "data/historical" / f"{symbol}USDT_5m.parquet"
    frame = pd.read_parquet(price_path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp").set_index("timestamp")
    for column in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "taker_sell_quote_volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    delta_quote = frame["taker_buy_quote_volume"] - frame["taker_sell_quote_volume"]
    frame["flow15"] = delta_quote.rolling(3, min_periods=3).sum() / frame["quote_volume"].rolling(3, min_periods=3).sum().replace(0.0, np.nan)
    frame["momentum15_bps"] = frame["close"].pct_change(3) * 10000.0
    frame["momentum30_bps"] = frame["close"].pct_change(6) * 10000.0
    frame["momentum60_bps"] = frame["close"].pct_change(12) * 10000.0
    frame["prior_1h_low"] = frame["low"].shift(1).rolling(12, min_periods=12).min()

    metrics_path = ROOT / "data/futures_context" / f"{symbol}USDT_metrics_5m.parquet"
    metrics = pd.read_parquet(metrics_path, columns=["create_time", "sum_open_interest_value"])
    metrics["timestamp"] = pd.to_datetime(metrics["create_time"], utc=True, errors="coerce")
    metrics["oi"] = pd.to_numeric(metrics["sum_open_interest_value"], errors="coerce")
    metrics = metrics.dropna(subset=["timestamp", "oi"]).drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
    metrics["oi15_bps"] = metrics["oi"].pct_change(3) * 10000.0
    frame = frame.join(metrics[["oi15_bps"]], how="left")
    return frame, {
        "price_path": str(price_path.relative_to(ROOT)).replace("\\", "/"),
        "price_sha256": _sha256(price_path),
        "price_rows": int(len(frame)),
        "price_start": frame.index.min().isoformat(),
        "price_end": frame.index.max().isoformat(),
        "metrics_path": str(metrics_path.relative_to(ROOT)).replace("\\", "/"),
        "metrics_sha256": _sha256(metrics_path),
        "metrics_rows": int(len(metrics)),
        "metrics_start": metrics.index.min().isoformat(),
        "metrics_end": metrics.index.max().isoformat(),
    }


def _features(frame: pd.DataFrame, start: int, index: int, entry: float, anchored_pv: float, anchored_volume: float) -> dict[str, Any]:
    bar = frame.iloc[index]
    highs = frame["high"].to_numpy(dtype=float)
    path = highs[start : index + 1]
    peak_offset = int(np.flatnonzero(np.isclose(path, np.nanmax(path), rtol=0.0, atol=1e-12))[-1])
    bars_since_high = index - start - peak_offset
    peak_bps = _gross("LONG", entry, float(np.nanmax(path)))
    current_bps = _gross("LONG", entry, float(bar["close"]))
    avwap = anchored_pv / anchored_volume if anchored_volume > 0 else np.nan
    price15 = float(bar["momentum15_bps"])
    flow15 = float(bar["flow15"])
    oi15 = float(bar["oi15_bps"])
    structure_break = bool(np.isfinite(float(bar["prior_1h_low"])) and float(bar["close"]) < float(bar["prior_1h_low"]))
    below_avwap = bool(np.isfinite(avwap) and float(bar["close"]) < avwap)
    negative_flow = bool(np.isfinite(flow15) and flow15 < 0.0)
    adverse_oi = bool(np.isfinite(oi15) and np.isfinite(price15) and price15 < 0.0 and negative_flow and abs(oi15) >= 10.0)
    votes = {"structure_break": structure_break, "below_avwap": below_avwap, "negative_flow": negative_flow, "adverse_oi": adverse_oi}
    return {
        "current_bps": current_bps,
        "peak_bps": peak_bps,
        "giveback_bps": peak_bps - current_bps,
        "bars_since_high": bars_since_high,
        "momentum30_bps": float(bar["momentum30_bps"]),
        "momentum60_bps": float(bar["momentum60_bps"]),
        "avwap": avwap if np.isfinite(avwap) else None,
        "flow15": flow15 if np.isfinite(flow15) else None,
        "oi15_bps": oi15 if np.isfinite(oi15) else None,
        "votes": votes,
        "confirm_vote_count": int(sum(votes.values())),
    }


def _simulate(
    static_row: Mapping[str, Any],
    source_row: Mapping[str, Any],
    frame: pd.DataFrame,
    funding: tuple[np.ndarray, np.ndarray, dict[str, Any]],
    policy: FiveMinutePolicy,
) -> dict[str, Any]:
    entry = float(static_row["entry_price"])
    entry_time = pd.Timestamp(static_row["entry_time"])
    source_time = pd.Timestamp(static_row["source_exit_time"])
    static_time = pd.Timestamp(static_row["exit_time"])
    static_net = float(static_row["net_return_bps"])
    realizations = json.loads(str(static_row["realizations"]))
    final_reason = str(realizations[-1]["reason"])
    eligible = bool(str(static_row["extension_taken"]).lower() == "true" and final_reason == "EXTENDED_MAX_TIME")
    exit_time, exit_price, exit_reason = static_time, float(realizations[-1]["price"]), "STATIC_EXTENSION"
    armed = False
    confirmed = False
    confirm_streak = 0
    arm_count = 0
    traces: list[dict[str, Any]] = []
    stop = float(source_row["initial_stop_price"])

    if eligible:
        source_index = int(frame.index.searchsorted(source_time, side="left"))
        static_index = int(frame.index.searchsorted(static_time, side="left"))
        if source_index >= len(frame) or static_index >= len(frame):
            raise ValueError(f"5m coverage missing for {static_row['symbol']} {entry_time}")
        watcher_start = static_index if policy.post_static_only else source_index
        watcher_end = min(len(frame) - 1, static_index + policy.maximum_post_static_bars) if policy.post_static_only else static_index
        anchored_pv = 0.0
        anchored_volume = 0.0
        pending_exit = False
        for index in range(source_index, watcher_end + 1):
            bar = frame.iloc[index]
            typical = (float(bar["high"]) + float(bar["low"]) + float(bar["close"])) / 3.0
            volume = max(0.0, float(bar["quote_volume"]))
            anchored_pv += typical * volume
            anchored_volume += volume
            if index < watcher_start:
                continue
            if pending_exit:
                exit_time, exit_price, exit_reason = pd.Timestamp(frame.index[index]), float(bar["open"]), "FIVE_MINUTE_CONFIRMED_NEXT_OPEN"
                confirmed = True
                break
            if float(bar["low"]) <= stop:
                exit_time = pd.Timestamp(frame.index[index])
                exit_price = float(bar["open"]) if float(bar["open"]) < stop else stop
                exit_reason = "PROTECTIVE_STOP"
                break
            feat = _features(frame, source_index, index, entry, anchored_pv, anchored_volume)
            elapsed = index - watcher_start
            if policy.post_static_only and index == watcher_start:
                armed = bool(feat["current_bps"] >= 600.0 and feat["momentum60_bps"] >= 0.0 and feat["bars_since_high"] <= 12)
                arm_count += int(armed)
                if not armed:
                    break
            elif not armed and elapsed >= policy.minimum_age_bars:
                arm_votes = int(feat["giveback_bps"] >= policy.arm_giveback_bps)
                arm_votes += int(feat["bars_since_high"] >= policy.arm_stale_bars)
                arm_votes += int(feat["momentum30_bps"] < 0.0)
                hour_boundary = (index - source_index) % 12 == 0
                if policy.family == "hour_warning_5m_confirm":
                    armed = bool(hour_boundary and arm_votes >= 2)
                elif policy.family == "native_two_stage":
                    armed = bool(arm_votes >= 2)
                elif policy.family == "structure_break":
                    armed = bool(feat["giveback_bps"] >= policy.arm_giveback_bps)
                arm_count += int(armed)
            if armed:
                confirm_streak = confirm_streak + 1 if feat["confirm_vote_count"] >= policy.confirm_votes else 0
                traces.append({"time": frame.index[index].isoformat(), "streak": confirm_streak, **feat})
                if confirm_streak >= policy.confirm_consecutive_bars and index < watcher_end:
                    pending_exit = True
                    continue
                # A fresh high plus positive flow invalidates an unconfirmed warning.
                if feat["bars_since_high"] == 0 and (feat["flow15"] or 0.0) > 0.0 and not policy.post_static_only:
                    armed = False
                    confirm_streak = 0
            if index == watcher_end and policy.post_static_only and armed:
                exit_time, exit_price, exit_reason = pd.Timestamp(frame.index[index]), float(bar["close"]), "FIVE_MINUTE_MAX_EXTENSION"

    net = static_net
    if exit_time != static_time or exit_reason == "PROTECTIVE_STOP":
        net = _gross("LONG", entry, exit_price) + _funding_pnl_bps("LONG", entry_time, exit_time, funding) - BASE_COST_BPS
    return {
        "candidate_id": CANDIDATE_ID,
        "policy": policy.name,
        "family": policy.family,
        "symbol": static_row["symbol"],
        "side": "LONG",
        "entry_time": entry_time.isoformat(),
        "entry_price": entry,
        "source_exit_time": source_time.isoformat(),
        "static_exit_time": static_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "initial_stop_distance_bps": float(static_row["initial_stop_distance_bps"]),
        "guard_hypothesis": GUARD,
        "static_net_bps": static_net,
        "net_return_bps": float(net),
        "alpha_vs_static_bps": float(net - static_net),
        "eligible": eligible,
        "armed": arm_count > 0,
        "confirmed": confirmed,
        "arm_count": arm_count,
        "trace": json.dumps(traces, separators=(",", ":"), default=str),
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["entry_time", "symbol"], kind="stable").reset_index(drop=True)
    times = pd.to_datetime(ordered["entry_time"], utc=True)
    cutoff = times.min() + (times.max() - times.min()) * 0.70
    train, holdout = ordered[times < cutoff], ordered[times >= cutoff]
    folds = [float(ordered.iloc[idx]["alpha_vs_static_bps"].sum()) for idx in np.array_split(np.arange(len(ordered)), 6)]
    positive = ordered.loc[ordered["alpha_vs_static_bps"] > 0, "alpha_vs_static_bps"].sort_values(ascending=False)
    positive_total = float(positive.sum())
    return {
        "full": _summary(ordered),
        "train": _summary(train),
        "holdout": _summary(holdout),
        "alpha_vs_static_bps": float(ordered["alpha_vs_static_bps"].sum()),
        "train_alpha_vs_static_bps": float(train["alpha_vs_static_bps"].sum()),
        "holdout_alpha_vs_static_bps": float(holdout["alpha_vs_static_bps"].sum()),
        "positive_alpha_folds": int(sum(value > 1.0 for value in folds)),
        "fold_alpha_bps": folds,
        "eligible_count": int(ordered["eligible"].sum()),
        "armed_count": int(ordered["armed"].sum()),
        "confirmed_count": int(ordered["confirmed"].sum()),
        "top1_positive_contribution_pct": 100.0 * float(positive.iloc[:1].sum()) / positive_total if positive_total > 0 else None,
        "top3_positive_contribution_pct": 100.0 * float(positive.iloc[:3].sum()) / positive_total if positive_total > 0 else None,
    }


def run() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, str]:
    static = pd.read_csv(PROFIT_LEDGER)
    static = static[(static["candidate_id"] == CANDIDATE_ID) & (static["policy"] == STATIC_POLICY)].copy()
    static["entry_time"] = pd.to_datetime(static["entry_time"], utc=True)
    static["exit_time"] = pd.to_datetime(static["exit_time"], utc=True)
    static["source_exit_time"] = pd.to_datetime(static["source_exit_time"], utc=True)
    source = pd.read_csv(EXIT_LEDGER)
    source = source[(source["candidate_id"] == CANDIDATE_ID) & (source["hypothesis"] == GUARD)].copy()
    source["entry_time"] = pd.to_datetime(source["entry_time"], utc=True)
    source_lookup = {(str(row.symbol), pd.Timestamp(row.entry_time)): row._asdict() for row in source.itertuples(index=False)}
    frames, funding, data_meta = {}, {}, {}
    for symbol in ("BTC", "ETH", "SOL"):
        frames[symbol], data_meta[symbol] = _load_5m(symbol)
        funding[symbol] = _funding_lookup(symbol)
    rows, ledgers = [], []
    records = static.to_dict("records")
    for policy in _policies():
        ledger = pd.DataFrame(
            [
                _simulate(
                    row,
                    source_lookup[(str(row["symbol"]), pd.Timestamp(row["entry_time"]))],
                    frames[str(row["symbol"])],
                    funding[str(row["symbol"])],
                    policy,
                )
                for row in records
            ]
        )
        metrics = _evaluate(ledger)
        strict = bool(
            metrics["train_alpha_vs_static_bps"] > 1.0
            and metrics["holdout_alpha_vs_static_bps"] > 1.0
            and metrics["positive_alpha_folds"] >= 4
            and metrics["confirmed_count"] >= 5
            and (metrics["top1_positive_contribution_pct"] or 100.0) <= 50.0
        )
        rows.append({"policy": asdict(policy), "metrics": metrics, "strict_pass": strict})
        ledger["strict_pass"] = strict
        ledgers.append(ledger)
    passing_families = {
        family
        for family in {row["policy"]["family"] for row in rows}
        if sum(row["strict_pass"] for row in rows if row["policy"]["family"] == family) >= 2
    }
    for row in rows:
        row["family_robust_pass"] = bool(row["strict_pass"] and row["policy"]["family"] in passing_families)
    robust = [row for row in rows if row["family_robust_pass"]]
    selected = max(robust, key=lambda item: item["metrics"]["train_alpha_vs_static_bps"]) if robust else None
    report = {
        "schema_version": VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "research_only": True,
        "live_promotion": False,
        "candidate_id": CANDIDATE_ID,
        "contract": {
            "frozen_1h_strategy": True,
            "frozen_risk_guard": GUARD,
            "benchmark": STATIC_POLICY,
            "decision_timing": "closed 5m signal, next 5m open fill",
            "intrabar_priority": "protective stop first",
            "families": "four pre-registered mechanisms, two variants each; no broad grid",
            "selection": "train alpha ranks; holdout positive; >=4/6 folds; >=5 exits; top1<=50%; both family variants strict-pass",
        },
        "policy_count": len(rows),
        "strict_pass_count": int(sum(row["strict_pass"] for row in rows)),
        "family_robust_pass_count": len(robust),
        "selected": selected,
        "decision": "FIVE_MINUTE_DYNAMIC_EXIT_CANDIDATE" if selected else "KEEP_STATIC_EXTENSION",
        "results": rows,
        "data": data_meta,
        "inputs": {
            "profit_ledger": str(PROFIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "profit_ledger_sha256": _sha256(PROFIT_LEDGER),
            "exit_ledger": str(EXIT_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "exit_ledger_sha256": _sha256(EXIT_LEDGER),
        },
        "artifacts": {},
    }
    summary = pd.DataFrame(
        [
            {
                "policy": row["policy"]["name"],
                "family": row["policy"]["family"],
                "strict_pass": row["strict_pass"],
                "family_robust_pass": row["family_robust_pass"],
                **{key: value for key, value in row["metrics"].items() if not isinstance(value, (dict, list))},
            }
            for row in rows
        ]
    )
    lines = ["# Sideways LONG 5m dynamic profit exit", "", f"Decision: **{report['decision']}**", "", "Benchmark: `side_long_hard650 + extend18_ret600_stale3`.", ""]
    if selected:
        metrics = selected["metrics"]
        lines.extend(
            [
                f"Selected: **`{selected['policy']['name']}`**",
                "",
                f"- Alpha vs static: **{metrics['alpha_vs_static_bps']:,.1f} bps**",
                f"- Train / holdout: **{metrics['train_alpha_vs_static_bps']:,.1f} / {metrics['holdout_alpha_vs_static_bps']:,.1f} bps**",
                f"- Positive folds: **{metrics['positive_alpha_folds']}/6**",
                f"- Confirmed exits: **{metrics['confirmed_count']}**",
            ]
        )
    else:
        positive_both = [
            row
            for row in rows
            if row["metrics"]["train_alpha_vs_static_bps"] > 0.0
            and row["metrics"]["holdout_alpha_vs_static_bps"] > 0.0
        ]
        closest = max(positive_both, key=lambda item: item["metrics"]["alpha_vs_static_bps"]) if positive_both else max(
            rows, key=lambda item: item["metrics"]["train_alpha_vs_static_bps"]
        )
        metrics = closest["metrics"]
        lines.extend(
            [
                "No policy passed all gates.",
                "",
                f"Closest diagnostic: **`{closest['policy']['name']}`**",
                "",
                f"- Alpha vs static: **{metrics['alpha_vs_static_bps']:,.1f} bps**",
                f"- Train / holdout: **{metrics['train_alpha_vs_static_bps']:,.1f} / {metrics['holdout_alpha_vs_static_bps']:,.1f} bps**",
                f"- Positive folds: **{metrics['positive_alpha_folds']}/6**",
                f"- Armed / confirmed: **{metrics['armed_count']} / {metrics['confirmed_count']}**",
                f"- Top-1 contribution: **{metrics['top1_positive_contribution_pct']:,.1f}%**",
            ]
        )
    lines.extend(["", "No result modifies a bundle or promotes a strategy.", ""])
    return report, summary, pd.concat(ledgers, ignore_index=True), "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report, summary, ledger, markdown = run()
    paths = {"json": Path(args.save).resolve(), "csv": Path(args.csv).resolve(), "ledger": Path(args.ledger).resolve(), "markdown": Path(args.markdown).resolve()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths["csv"], index=False, encoding="utf-8-sig", float_format="%.12g")
    ledger.to_csv(paths["ledger"], index=False, encoding="utf-8-sig", float_format="%.12g")
    paths["markdown"].write_text(markdown, encoding="utf-8")
    report["artifacts"] = {key: str(path.relative_to(ROOT)).replace("\\", "/") for key, path in paths.items() if key != "json"}
    report["report_hash"] = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "selected": report["selected"] and report["selected"]["policy"]["name"], "strict_pass_count": report["strict_pass_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
