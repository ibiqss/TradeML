# -*- coding: utf-8 -*-
"""Causal separation of late-maturing LONG winners and true short transitions.

The frozen 69k parent is untouched.  This screen excludes late-profit-collapse
losers from the directional-failure target, enriches closed 5m checkpoints with
price acceptance and peer-relative strength, and evaluates a small preregistered
set of mechanism rules economically (saved loser bps vs harmed winner bps).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402


VERSION = "long_69k_late_maturity_short_transition_screen_v1"
REPORTS = ROOT / "analysis/reports"
TRADES = REPORTS / "long_69k_raw_parent_trade_autopsy_20260831.csv"
CHECKPOINTS = REPORTS / "long_69k_raw_parent_5m_checkpoints_20260901.csv"
REPORT = REPORTS / "long_69k_late_maturity_short_transition_screen_v1_20260901.json"
CSV = REPORTS / "long_69k_late_maturity_short_transition_screen_v1_20260901.csv"
FEATURE_CSV = REPORTS / "long_69k_late_maturity_short_transition_features_v1_20260901.csv"

HOURS = (12, 18, 24, 30, 36, 42)
LATE_MATURE = {"RECOVERY_WINNER", "LATE_CONTINUATION_WINNER"}
TRUE_FAILURE = {
    "NEVER_FOLLOWED_THROUGH",
    "EARLY_UPSIDE_EXHAUSTION",
    "MIXED_PATH_FAILURE",
    "RECOVERY_FAILED_AFTER_EARLY_MAE",
}


def _utc_naive(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _load_price(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frame = pd.read_parquet(
        ROOT / "data/historical" / f"{symbol}USDT_5m.parquet",
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    return frame.set_index("timestamp").sort_index().loc[start:end]


def _return_bps(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    first = float(frame["open"].iloc[0])
    last = float(frame["close"].iloc[-1])
    return (last / first - 1.0) * 10000.0 if first else float("nan")


def _enrich(checkpoints: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in checkpoints.loc[checkpoints["checkpoint_hour"].isin(HOURS)].to_dict(orient="records"):
        symbol = str(row["symbol"])
        decision = _utc_naive(row["decision_time"])
        entry = _utc_naive(row["entry_time"])
        frame = frames[symbol]
        history = frame.loc[(frame.index >= entry) & (frame.index < decision)]
        recent = frame.loc[(frame.index >= decision - pd.Timedelta(hours=6)) & (frame.index < decision)]
        if len(history) != int(row["checkpoint_hour"]) * 12 or len(recent) != 72:
            continue
        volume = pd.to_numeric(history["volume"], errors="coerce").fillna(0.0)
        typical = (history["high"].astype(float) + history["low"].astype(float) + history["close"].astype(float)) / 3.0
        avwap = float((typical * volume).sum() / volume.sum()) if volume.sum() > 0.0 else float(history["close"].mean())
        close = float(history["close"].iloc[-1])
        entry_price = close / (1.0 + float(row["close_return_bps"]) / 10000.0)
        recent_close = recent["close"].astype(float)
        recent_returns = recent_close.pct_change().dropna()
        gross_path = float(recent_returns.abs().sum())
        net_down = max(0.0, -float(recent_close.iloc[-1] / recent["open"].iloc[0] - 1.0))
        recent_high = float(recent["high"].max())
        recent_low = float(recent["low"].min())
        hourly = recent.resample("1h").agg({"high": "max", "low": "min", "close": "last"}).dropna()
        peer_returns = {
            peer: _return_bps(peer_frame.loc[(peer_frame.index >= decision - pd.Timedelta(hours=6)) & (peer_frame.index < decision)])
            for peer, peer_frame in frames.items()
        }
        market_median = float(np.nanmedian(list(peer_returns.values())))
        enriched = dict(row)
        enriched.update(
            {
                "close_vs_avwap_bps": (close / avwap - 1.0) * 10000.0 if avwap else None,
                "below_entry_fraction_6h": float((recent_close < entry_price).mean()),
                "downside_efficiency_6h": net_down / gross_path if gross_path > 0.0 else 0.0,
                "range_position_6h": (close - recent_low) / (recent_high - recent_low) if recent_high > recent_low else 0.5,
                "lower_high_count_6h": int((hourly["high"].diff() < 0.0).sum()),
                "lower_low_count_6h": int((hourly["low"].diff() < 0.0).sum()),
                "market_median_return_6h_bps": market_median,
                "relative_strength_6h_bps": float(row["return_6h_bps"]) - market_median,
                "peer_positive_count_6h": int(sum(value > 0.0 for value in peer_returns.values() if np.isfinite(value))),
            }
        )
        path = str(row["path_family"])
        enriched["transition_group"] = (
            "LATE_MATURE" if path in LATE_MATURE else "TRUE_DIRECTIONAL_FAILURE" if path in TRUE_FAILURE else "OTHER"
        )
        rows.append(enriched)
    return pd.DataFrame(rows).sort_values(["signal_time", "symbol", "checkpoint_hour"], kind="stable").reset_index(drop=True)


def _summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "n": int(len(values)),
        "net_bps": float(values.sum()),
        "pf": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "dd_bps": float(np.max(peaks[1:] - equity)) if len(values) else 0.0,
    }


def _period(frame: pd.DataFrame) -> dict[str, Any]:
    delta = frame["alt_bps"] - frame["base_bps"]
    win = frame["outcome"] == "WIN"
    loss = ~win
    fired = frame["fired"]
    target = frame["transition_group"] == "TRUE_DIRECTIONAL_FAILURE"
    late = frame["transition_group"] == "LATE_MATURE"
    saved = float(delta.loc[loss & (delta > 0.0)].sum())
    sacrificed = float(delta.loc[win & (delta < 0.0)].sum())
    return {
        "base": _summary(frame["base_bps"]),
        "alternative": _summary(frame["alt_bps"]),
        "delta_bps": float(delta.sum()),
        "triggers": int(fired.sum()),
        "true_failure_triggered": int((fired & target).sum()),
        "late_mature_triggered": int((fired & late).sum()),
        "loser_saved_bps": saved,
        "winner_sacrificed_bps": sacrificed,
        "saved_to_sacrificed": saved / abs(sacrificed) if sacrificed < 0.0 else None,
        "winner_improved_bps": float(delta.loc[win & (delta > 0.0)].sum()),
        "loser_harmed_bps": float(delta.loc[loss & (delta < 0.0)].sum()),
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    folds = [_period(ordered.iloc[index]) for index in np.array_split(np.arange(len(ordered)), 5)]
    return {
        "full": _period(ordered),
        "train": _period(ordered.iloc[:150]),
        "tune": _period(ordered.iloc[150:200]),
        "lockbox": _period(ordered.iloc[200:250]),
        "positive_folds": int(sum(fold["delta_bps"] > 0.0 for fold in folds)),
        "folds": folds,
        "by_symbol": {symbol: _period(group) for symbol, group in ordered.groupby("symbol", sort=True)},
    }


def _rules() -> dict[str, Callable[[pd.DataFrame], pd.Series]]:
    return {
        "below_entry_accept75": lambda f: f.below_entry_fraction_6h >= 0.75,
        "below_entry_accept90": lambda f: f.below_entry_fraction_6h >= 0.90,
        "below_entry_accept100": lambda f: f.below_entry_fraction_6h >= 0.999,
        "reclaim_failure_stale8h": lambda f: (f.below_entry_fraction_6h >= 0.90) & (f.bars_5m_since_high >= 96),
        "reclaim_failure_stale12h": lambda f: (f.below_entry_fraction_6h >= 0.90) & (f.bars_5m_since_high >= 144),
        "reclaim_failure_weak_breadth": lambda f: (f.below_entry_fraction_6h >= 0.90) & (f.peer_positive_count_6h <= 1),
        "reclaim_failure_sellflow": lambda f: (f.below_entry_fraction_6h >= 0.90) & (f.delta_ratio_6h < 0),
        "reclaim_failure_low_acceptance": lambda f: (f.below_entry_fraction_6h >= 0.90) & (f.range_position_6h <= 0.50),
        "reclaim_failure_avwap": lambda f: (f.below_entry_fraction_6h >= 0.90) & (f.close_vs_avwap_bps < 0),
        "new_short_basic": lambda f: (f.close_return_bps < 0) & (f.return_6h_bps < 0) & (f.delta_ratio_6h < 0) & (f.sum_open_interest_6h_change > 0),
        "new_short_relative": lambda f: (f.close_return_bps < 0) & (f.return_6h_bps < 0) & (f.delta_ratio_6h < 0) & (f.sum_open_interest_6h_change > 0) & (f.relative_strength_6h_bps < 0),
        "new_short_low_acceptance": lambda f: (f.close_return_bps < 0) & (f.delta_ratio_6h < 0) & (f.sum_open_interest_6h_change > 0) & (f.range_position_6h <= 0.40),
        "avwap_short_acceptance": lambda f: (f.close_vs_avwap_bps < 0) & (f.below_entry_fraction_6h >= 2 / 3) & (f.delta_ratio_6h < 0) & (f.sum_open_interest_6h_change > 0),
        "persistent_short_relative": lambda f: (f.close_vs_avwap_bps < 0) & (f.below_entry_fraction_6h >= 0.75) & (f.delta_ratio_6h < 0) & (f.relative_strength_6h_bps < 0),
        "structure_flow_relative": lambda f: (f.lower_high_count_6h >= 3) & (f.lower_low_count_6h >= 3) & (f.delta_ratio_6h < 0) & (f.relative_strength_6h_bps < 0),
        "directional_acceptance": lambda f: (f.close_vs_avwap_bps < 0) & (f.downside_efficiency_6h >= 0.25) & (f.range_position_6h <= 0.40) & (f.delta_ratio_6h < 0),
    }


def _separation(features: pd.DataFrame) -> dict[str, Any]:
    columns = [
        "close_return_bps", "return_6h_bps", "delta_ratio_6h", "sum_open_interest_6h_change",
        "close_vs_avwap_bps", "below_entry_fraction_6h", "downside_efficiency_6h",
        "range_position_6h", "lower_high_count_6h", "lower_low_count_6h",
        "relative_strength_6h_bps", "peer_positive_count_6h", "bars_5m_since_high",
    ]
    output: dict[str, Any] = {}
    for hour, group in features.groupby("checkpoint_hour", sort=True):
        late = group[group["transition_group"] == "LATE_MATURE"]
        failure = group[group["transition_group"] == "TRUE_DIRECTIONAL_FAILURE"]
        rows = []
        for column in columns:
            a = pd.to_numeric(late[column], errors="coerce").dropna()
            b = pd.to_numeric(failure[column], errors="coerce").dropna()
            pooled = pd.concat([a, b])
            scale = float(pooled.std(ddof=0))
            gap = float(b.median() - a.median())
            rows.append({
                "feature": column,
                "late_mature_median": float(a.median()),
                "true_failure_median": float(b.median()),
                "failure_minus_late_standardized_gap": gap / scale if scale > 0.0 else None,
            })
        rows.sort(key=lambda item: abs(item["failure_minus_late_standardized_gap"] or 0.0), reverse=True)
        output[str(int(hour))] = rows
    return output


def run() -> dict[str, Any]:
    trades = pd.read_csv(TRADES).sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    checkpoints = pd.read_csv(CHECKPOINTS)
    if len(trades) != 250 or not np.isclose(trades["source_net_bps"].sum(), 69255.74988684537, atol=1e-6):
        raise RuntimeError("Frozen parent mismatch")
    start = _utc_naive(trades["entry_time"].min()) - pd.Timedelta(hours=1)
    end = _utc_naive(trades["exit_time"].max()) + pd.Timedelta(hours=1)
    frames = {symbol: _load_price(symbol, start, end) for symbol in ("BTC", "ETH", "SOL")}
    features = _enrich(checkpoints, frames)
    features.to_csv(FEATURE_CSV, index=False, encoding="utf-8-sig", float_format="%.12g")

    base = trades[["trade_id", "symbol", "signal_time", "outcome", "path_family", "source_net_bps"]].copy()
    base["transition_group"] = np.where(base["path_family"].isin(LATE_MATURE), "LATE_MATURE", np.where(base["path_family"].isin(TRUE_FAILURE), "TRUE_DIRECTIONAL_FAILURE", "OTHER"))
    base = base.rename(columns={"source_net_bps": "base_bps"})
    results: list[dict[str, Any]] = []
    ledgers: list[pd.DataFrame] = []
    for hour in HOURS:
        snapshot = features[features["checkpoint_hour"] == hour].copy()
        for rule_name, rule in _rules().items():
            fired = snapshot.loc[rule(snapshot), ["trade_id", "next_open_net_bps"]].copy()
            ledger = base.merge(fired, on="trade_id", how="left")
            ledger["fired"] = ledger["next_open_net_bps"].notna()
            ledger["alt_bps"] = ledger["base_bps"]
            ledger.loc[ledger["fired"], "alt_bps"] = ledger.loc[ledger["fired"], "next_open_net_bps"]
            ledger.insert(0, "checkpoint_hour", hour)
            ledger.insert(0, "rule", rule_name)
            metrics = _evaluate(ledger)
            results.append({"name": f"h{hour}_{rule_name}", "hour": hour, "rule": rule_name, "metrics": metrics})
            ledgers.append(ledger)

    eligible = [
        result for result in results
        if result["metrics"]["train"]["delta_bps"] > 0.0
        and result["metrics"]["tune"]["delta_bps"] > 0.0
        and result["metrics"]["train"]["triggers"] >= 3
        and result["metrics"]["tune"]["triggers"] >= 1
    ]
    eligible.sort(
        key=lambda result: (
            min(result["metrics"]["train"]["delta_bps"], result["metrics"]["tune"]["delta_bps"]),
            result["metrics"]["train"]["saved_to_sacrificed"] or -np.inf,
        ),
        reverse=True,
    )
    selected = eligible[0] if eligible else None
    lockbox_pass = bool(
        selected
        and selected["metrics"]["lockbox"]["delta_bps"] > 0.0
        and (selected["metrics"]["lockbox"]["saved_to_sacrificed"] or 0.0) > 1.0
    )
    payload: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_LATE_MATURITY_VS_SHORT_TRANSITION",
        "research_only": True,
        "parent_core": {"trades": len(trades), "net_bps": float(trades["source_net_bps"].sum()), "status": "FROZEN"},
        "target_definition": {
            "late_mature": sorted(LATE_MATURE),
            "true_directional_failure": sorted(TRUE_FAILURE),
            "late_profit_collapse_excluded_from_directional_target": True,
        },
        "feature_rows": len(features),
        "separation": _separation(features),
        "results": results,
        "selected_pre_lockbox": selected,
        "selected_lockbox_pass": lockbox_pass,
        "decision": "RAW_SCHEDULER_REPLAY_REQUIRED" if lockbox_pass else "NO_ROBUST_SHORT_TRANSITION_GATE_YET",
        "artifacts": {
            "features": str(FEATURE_CSV.relative_to(ROOT)).replace("\\", "/"),
            "ledger": str(CSV.relative_to(ROOT)).replace("\\", "/"),
        },
    }
    pd.concat(ledgers, ignore_index=True).to_csv(CSV, index=False, encoding="utf-8-sig", float_format="%.12g")
    payload["report_hash"] = canonical_hash({**payload, "report_hash": None})
    REPORT.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "decision": result["decision"],
        "selected": result["selected_pre_lockbox"],
        "top_full": sorted(
            [
                {
                    "name": item["name"],
                    "full_delta": item["metrics"]["full"]["delta_bps"],
                    "train": item["metrics"]["train"]["delta_bps"],
                    "tune": item["metrics"]["tune"]["delta_bps"],
                    "lockbox": item["metrics"]["lockbox"]["delta_bps"],
                    "triggers": item["metrics"]["full"]["triggers"],
                    "saved_ratio": item["metrics"]["full"]["saved_to_sacrificed"],
                }
                for item in result["results"]
            ],
            key=lambda item: item["full_delta"],
            reverse=True,
        )[:10],
    }, indent=2, ensure_ascii=False, default=str))
