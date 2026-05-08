# -*- coding: utf-8 -*-
"""Falsify research signals against forward movement and random null baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.hypothesis_lab import RESEARCH_RISK_PER_TRADE, summarize_result  # noqa: E402
from analysis.mtf_context_lab import MTF_VARIANTS, apply_mtf_gate  # noqa: E402
from analysis.multi_timeframe_context import add_mtf_context  # noqa: E402
from analysis.playbook_validation_lab import VALIDATION_RULES, generate_rule_signals  # noqa: E402
from analysis.scoring import build_pipeline_backtest  # noqa: E402
from analysis.task_indicator_lab import EXIT_PROFILES, TASK_SPECS, _load_references, build_task_indicator_frame, generate_task_signals  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


HORIZONS = (4, 8, 16, 32, 48)
REGIME_COLUMNS = ("market_type", "volatility_bucket", "mtf_trend_alignment", "mtf_no_trade", "side")
MIN_SIGNAL_SAMPLE = 30
MIN_EDGE_SAMPLE = 50
MIN_REGIME_SAMPLE = 30


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _numeric(value: Any, default: float = 0.0) -> float:
    if value == "inf":
        return 999.0
    try:
        numeric = float(value)
    except Exception:
        return default
    return numeric if np.isfinite(numeric) else default


def _signals_dict(signals: pd.Series) -> dict[Any, str]:
    return {ts: sig for ts, sig in signals.dropna().items() if isinstance(sig, str) and sig in {"LONG", "SHORT"}}


def _run_backtest(df: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any]) -> dict[str, Any]:
    signals_dict = _signals_dict(signals)
    if len(signals_dict) < 3:
        return {"error": "not_enough_signals", "signal_count": len(signals_dict)}
    bt = build_pipeline_backtest(exit_params, risk_per_trade=RESEARCH_RISK_PER_TRADE)
    bt._external_signals = signals_dict
    result = bt.run(df)
    if result is None:
        return {"error": "backtest_none", "signal_count": len(signals_dict)}
    if isinstance(result, dict) and "error" in result:
        return {"error": result["error"], "signal_count": len(signals_dict)}
    return result


def _realized_summary(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, exit_profile: str) -> dict[str, Any]:
    summary = summarize_result(_run_backtest(df, signals, EXIT_PROFILES[exit_profile]), len(df), features)
    if "trades" in summary:
        summary = {k: v for k, v in summary.items() if k != "trades"}
    return summary


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _summary_without_trades(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if k != "trades"}


def _report_realized_lookup() -> dict[str, dict[str, Any]]:
    """Reuse existing realized reports so falsification stays forward-focused."""

    lookup: dict[str, dict[str, Any]] = {}
    task_report = _load_json(ROOT / "analysis" / "task_indicator_report.json")
    for item in task_report.get("hypotheses", []):
        name = str(item.get("name", ""))
        profile = str(item.get("best_exit_profile", "baseline"))
        summary = next((row.get("summary", {}) for row in item.get("exit_profiles", []) if row.get("profile") == profile), {})
        if name and summary:
            lookup[f"task::{name}::S5"] = _summary_without_trades(summary)

    validation_report = _load_json(ROOT / "analysis" / "playbook_validation_report.json")
    for item in validation_report.get("rule_results", []):
        rule_id = str(item.get("id", ""))
        summary = item.get("validation", {})
        if rule_id and summary:
            lookup[f"validation_rule::{rule_id}"] = _summary_without_trades(summary)

    mtf_report = _load_json(ROOT / "analysis" / "mtf_context_report.json")
    for item in mtf_report.get("rule_results", []):
        rule_id = str(item.get("id", ""))
        for variant in item.get("variants", []):
            mode = str(variant.get("mode", ""))
            summary = variant.get("validation", {})
            if rule_id and mode and summary:
                lookup[f"mtf::{rule_id}::{mode}"] = _summary_without_trades(summary)
    return lookup


def _task_exit_profiles() -> dict[str, str]:
    path = ROOT / "analysis" / "task_indicator_report.json"
    if not path.exists():
        return {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {str(item.get("name")): str(item.get("best_exit_profile", "baseline")) for item in report.get("hypotheses", [])}


def collect_signal_sets(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    """Collect current research-stack signal families without legacy GA/combo signals."""

    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    refs = _load_references(data_dir)
    features = build_task_indicator_frame(df, refs)
    features = add_mtf_context(features, df)
    task_profiles = _task_exit_profiles()

    signal_sets: dict[str, dict[str, Any]] = {}
    for spec in TASK_SPECS:
        key = f"task::{spec.name}::S5"
        signal_sets[key] = {
            "family": "task",
            "name": key,
            "source": spec.name,
            "exit_profile": task_profiles.get(spec.name, "baseline"),
            "signals": generate_task_signals(features, spec, stage="S5"),
        }

    for rule in VALIDATION_RULES:
        base = generate_rule_signals(features, rule)
        key = f"validation_rule::{rule['id']}"
        signal_sets[key] = {
            "family": "validation_rule",
            "name": key,
            "source": rule["id"],
            "exit_profile": "trend_runner",
            "signals": base,
        }
        for mode in MTF_VARIANTS:
            mtf_key = f"mtf::{rule['id']}::{mode}"
            signal_sets[mtf_key] = {
                "family": "mtf",
                "name": mtf_key,
                "source": rule["id"],
                "mode": mode,
                "exit_profile": "trend_runner",
                "signals": apply_mtf_gate(base, features, mode),
            }

    return {"df": df, "features": features, "signal_sets": signal_sets}


def _event_frame(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, horizons: tuple[int, ...]) -> pd.DataFrame:
    max_horizon = max(horizons)
    rows: list[dict[str, Any]] = []
    index = df.index
    active = signals.dropna()
    locs = index.get_indexer(active.index)
    for (ts, side), signal_loc in zip(active.items(), locs):
        if side not in {"LONG", "SHORT"} or signal_loc < 0:
            continue
        entry_loc = signal_loc + 1
        if entry_loc + max_horizon >= len(df):
            continue
        entry_ts = index[entry_loc]
        entry_price = float(df["open"].iloc[entry_loc])
        if entry_price <= 0 or not np.isfinite(entry_price):
            continue
        row: dict[str, Any] = {
            "signal_time": ts,
            "entry_time": entry_ts,
            "side": side,
            "entry_price": entry_price,
        }
        feature_row = features.loc[ts] if ts in features.index else pd.Series(dtype=object)
        for col in ("market_type", "volatility_bucket", "mtf_trend_alignment", "mtf_no_trade"):
            row[col] = feature_row.get(col, np.nan)
        for horizon in horizons:
            end_loc = entry_loc + int(horizon)
            segment = df.iloc[entry_loc : end_loc + 1]
            future_close = float(df["close"].iloc[end_loc])
            if side == "LONG":
                forward = (future_close / entry_price - 1.0) * 10000.0
                mfe = (float(segment["high"].max()) / entry_price - 1.0) * 10000.0
                mae = (1.0 - float(segment["low"].min()) / entry_price) * 10000.0
            else:
                forward = (entry_price / future_close - 1.0) * 10000.0
                mfe = (1.0 - float(segment["low"].min()) / entry_price) * 10000.0
                mae = (float(segment["high"].max()) / entry_price - 1.0) * 10000.0
            row[f"forward_bps_{horizon}"] = _round(forward)
            row[f"mfe_bps_{horizon}"] = _round(max(0.0, mfe))
            row[f"mae_bps_{horizon}"] = _round(max(0.0, mae))
        rows.append(row)
    return pd.DataFrame(rows)


def _profit_factor_from_returns(values: pd.Series) -> float | str:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    wins = vals[vals > 0]
    losses = vals[vals < 0]
    gross_profit = float(wins.sum()) if not wins.empty else 0.0
    gross_loss = abs(float(losses.sum())) if not losses.empty else 0.0
    if gross_loss == 0 and gross_profit > 0:
        return "inf"
    if gross_loss == 0:
        return 0.0
    return _round(gross_profit / gross_loss)


def _metric_summary(forward: np.ndarray, mfe: np.ndarray, mae: np.ndarray) -> dict[str, Any]:
    if len(forward) == 0:
        return {
            "mean_forward_bps": 0.0,
            "median_forward_bps": 0.0,
            "profit_factor": 0.0,
            "hit_rate": 0.0,
            "favorable_gt_adverse_rate": 0.0,
            "avg_mfe_bps": 0.0,
            "avg_mae_bps": 0.0,
            "mfe_mae_ratio": 0.0,
        }
    forward = forward[np.isfinite(forward)]
    mfe = mfe[np.isfinite(mfe)]
    mae = mae[np.isfinite(mae)]
    return {
        "mean_forward_bps": _round(np.mean(forward)) if len(forward) else 0.0,
        "median_forward_bps": _round(np.median(forward)) if len(forward) else 0.0,
        "profit_factor": _profit_factor_from_returns(pd.Series(forward)),
        "hit_rate": _round(float(np.mean(forward > 0) * 100.0)) if len(forward) else 0.0,
        "favorable_gt_adverse_rate": _round(float(np.mean(mfe > mae) * 100.0)) if len(mfe) and len(mae) else 0.0,
        "avg_mfe_bps": _round(np.mean(mfe)) if len(mfe) else 0.0,
        "avg_mae_bps": _round(np.mean(mae)) if len(mae) else 0.0,
        "mfe_mae_ratio": _round(float(np.mean(mfe) / np.mean(mae))) if len(mfe) and len(mae) and float(np.mean(mae)) > 0 else 999.0,
    }


def _summarize_events(events: pd.DataFrame, horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    if events.empty:
        return {"sample": 0, "side_counts": {}, "horizons": {}}
    out: dict[str, Any] = {
        "sample": int(len(events)),
        "side_counts": {str(k): int(v) for k, v in events["side"].value_counts().to_dict().items()},
        "horizons": {},
    }
    for horizon in horizons:
        fwd = pd.to_numeric(events[f"forward_bps_{horizon}"], errors="coerce").to_numpy(dtype=float)
        mfe = pd.to_numeric(events[f"mfe_bps_{horizon}"], errors="coerce").to_numpy(dtype=float)
        mae = pd.to_numeric(events[f"mae_bps_{horizon}"], errors="coerce").to_numpy(dtype=float)
        out["horizons"][str(horizon)] = _metric_summary(fwd, mfe, mae)
    return out


def _regime_splits(events: pd.DataFrame, horizons: tuple[int, ...]) -> dict[str, Any]:
    splits: dict[str, Any] = {}
    if events.empty:
        return splits
    for col in REGIME_COLUMNS:
        if col not in events.columns:
            continue
        rows = []
        for value, group in events.groupby(col, dropna=False, sort=True):
            summary = _summarize_events(group, horizons)
            rows.append({"bucket": str(value), "decision": "INSUFFICIENT_SAMPLE" if int(summary.get("sample", 0) or 0) < MIN_REGIME_SAMPLE else "MEASURED", **summary})
        splits[col] = rows
    return splits


def analyze_forward_excursions(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    """Measure directional forward returns and excursions from next-bar open."""

    events = _event_frame(df, features, signals, tuple(horizons))
    summary = _summarize_events(events, tuple(horizons))
    return {
        "contract": {"signal_time": "closed_15m_bar", "entry": "next_bar_open"},
        "events": events,
        "summary": summary,
        "by_regime": _regime_splits(events, tuple(horizons)),
    }


def _future_extreme(series: pd.Series, horizon: int, reducer: str) -> pd.Series:
    shifted = series.shift(-1)
    rolled = shifted.rolling(horizon + 1, min_periods=horizon + 1)
    if reducer == "max":
        return rolled.max().shift(-horizon)
    return rolled.min().shift(-horizon)


def _precompute_directional_metrics(df: pd.DataFrame, horizons: tuple[int, ...]) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    entry = df["open"].shift(-1).astype(float)
    out: dict[str, dict[int, dict[str, np.ndarray]]] = {"LONG": {}, "SHORT": {}}
    for horizon in horizons:
        future_close = df["close"].shift(-(1 + horizon)).astype(float)
        future_high = _future_extreme(df["high"].astype(float), int(horizon), "max")
        future_low = _future_extreme(df["low"].astype(float), int(horizon), "min")
        long_forward = (future_close / entry - 1.0) * 10000.0
        short_forward = (entry / future_close - 1.0) * 10000.0
        long_mfe = (future_high / entry - 1.0).clip(lower=0.0) * 10000.0
        long_mae = (1.0 - future_low / entry).clip(lower=0.0) * 10000.0
        short_mfe = (1.0 - future_low / entry).clip(lower=0.0) * 10000.0
        short_mae = (future_high / entry - 1.0).clip(lower=0.0) * 10000.0
        out["LONG"][int(horizon)] = {
            "forward": long_forward.to_numpy(dtype=float),
            "mfe": long_mfe.to_numpy(dtype=float),
            "mae": long_mae.to_numpy(dtype=float),
        }
        out["SHORT"][int(horizon)] = {
            "forward": short_forward.to_numpy(dtype=float),
            "mfe": short_mfe.to_numpy(dtype=float),
            "mae": short_mae.to_numpy(dtype=float),
        }
    return out


def _summarize_positions(
    positions_by_side: dict[str, np.ndarray],
    metrics: dict[str, dict[int, dict[str, np.ndarray]]],
    horizons: tuple[int, ...],
) -> dict[str, Any]:
    sample = int(sum(len(pos) for pos in positions_by_side.values()))
    out = {
        "sample": sample,
        "side_counts": {side: int(len(pos)) for side, pos in positions_by_side.items() if len(pos)},
        "horizons": {},
    }
    for horizon in horizons:
        forward_parts = []
        mfe_parts = []
        mae_parts = []
        for side, positions in positions_by_side.items():
            if len(positions) == 0:
                continue
            side_metrics = metrics[side][int(horizon)]
            forward_parts.append(side_metrics["forward"][positions])
            mfe_parts.append(side_metrics["mfe"][positions])
            mae_parts.append(side_metrics["mae"][positions])
        forward = np.concatenate(forward_parts) if forward_parts else np.array([], dtype=float)
        mfe = np.concatenate(mfe_parts) if mfe_parts else np.array([], dtype=float)
        mae = np.concatenate(mae_parts) if mae_parts else np.array([], dtype=float)
        out["horizons"][str(horizon)] = _metric_summary(forward, mfe, mae)
    return out


def _null_one_run(
    rng: np.random.Generator,
    df: pd.DataFrame,
    events: pd.DataFrame,
    horizons: tuple[int, ...],
    metrics: dict[str, dict[int, dict[str, np.ndarray]]],
) -> dict[str, Any]:
    max_signal_loc = len(df) - max(horizons) - 1
    if len(events) == 0 or max_signal_loc < len(events):
        return _summarize_events(pd.DataFrame(), horizons)
    side_counts = events["side"].value_counts().to_dict()
    chosen = rng.choice(np.arange(max_signal_loc), size=len(events), replace=False)
    positions_by_side: dict[str, np.ndarray] = {}
    cursor = 0
    for side, count in side_counts.items():
        positions_by_side[str(side)] = chosen[cursor : cursor + int(count)]
        cursor += int(count)
    return _summarize_positions(positions_by_side, metrics, horizons)


def run_null_baselines(
    df: pd.DataFrame,
    signals: pd.Series,
    seed: int = 42,
    null_runs: int = 300,
    *,
    features: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, Any]:
    """Run random timestamp nulls preserving signal count and side mix."""

    features = features if features is not None else pd.DataFrame(index=df.index)
    real_events = _event_frame(df, features, signals, tuple(horizons))
    metrics = _precompute_directional_metrics(df, tuple(horizons))
    rng = np.random.default_rng(int(seed))
    runs = [_null_one_run(rng, df, real_events, tuple(horizons), metrics) for _ in range(int(null_runs))]
    distribution: dict[str, Any] = {}
    for horizon in horizons:
        key = str(horizon)
        rows = [run.get("horizons", {}).get(key, {}) for run in runs]
        distribution[key] = {}
        for metric in ["mean_forward_bps", "mfe_mae_ratio", "hit_rate"]:
            values = np.array([_numeric(row.get(metric), np.nan) for row in rows], dtype=float)
            values = values[np.isfinite(values)]
            distribution[key][metric] = {
                "p50": _round(np.percentile(values, 50)) if len(values) else 0.0,
                "p75": _round(np.percentile(values, 75)) if len(values) else 0.0,
                "p90": _round(np.percentile(values, 90)) if len(values) else 0.0,
                "p95": _round(np.percentile(values, 95)) if len(values) else 0.0,
            }
    return {
        "runs": int(null_runs),
        "seed": int(seed),
        "sample": int(len(real_events)),
        "side_counts": {str(k): int(v) for k, v in real_events["side"].value_counts().to_dict().items()} if not real_events.empty else {},
        "distribution": distribution,
    }


def _beats_null_p(summary: dict[str, Any], nulls: dict[str, Any], horizon: int, percentile: str) -> bool:
    h = summary.get("horizons", {}).get(str(horizon), {})
    n = nulls.get("distribution", {}).get(str(horizon), {})
    return (
        _numeric(h.get("mean_forward_bps")) > _numeric(n.get("mean_forward_bps", {}).get(percentile))
        and _numeric(h.get("mfe_mae_ratio")) > _numeric(n.get("mfe_mae_ratio", {}).get(percentile))
    )


def _best_regime_edge(forward: dict[str, Any], nulls: dict[str, Any]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for split_name, buckets in forward.get("by_regime", {}).items():
        for bucket in buckets:
            sample = int(bucket.get("sample", 0) or 0)
            h = bucket.get("horizons", {}).get("16", {})
            if sample < MIN_REGIME_SAMPLE:
                continue
            if _numeric(h.get("mean_forward_bps")) > _numeric(nulls.get("distribution", {}).get("16", {}).get("mean_forward_bps", {}).get("p90")) and _numeric(h.get("mfe_mae_ratio")) > 1.15:
                candidate = {"split": split_name, "bucket": bucket.get("bucket"), "sample": sample, "horizon_16": h}
                if best is None or _numeric(h.get("mean_forward_bps")) > _numeric(best.get("horizon_16", {}).get("mean_forward_bps")):
                    best = candidate
    return best


def classify_signal_family(forward: dict[str, Any], nulls: dict[str, Any], realized: dict[str, Any]) -> str:
    sample = int(forward.get("summary", {}).get("sample", 0) or 0)
    if sample < MIN_SIGNAL_SAMPLE:
        return "INSUFFICIENT_SAMPLE"
    h16 = forward.get("summary", {}).get("horizons", {}).get("16", {})
    global_edge = sample >= MIN_EDGE_SAMPLE and _beats_null_p(forward.get("summary", {}), nulls, 16, "p90") and _numeric(h16.get("mfe_mae_ratio")) > 1.15
    realized_bad = "error" in realized or _numeric(realized.get("profit_factor")) < 1.0 or _numeric(realized.get("total_pnl_pct")) < 0
    if global_edge and realized_bad:
        return "EXIT_PROBLEM"
    if global_edge:
        return "SIGNAL_HAS_EDGE"
    if _best_regime_edge(forward, nulls) is not None:
        return "REGIME_ONLY_EDGE"
    if _numeric(h16.get("mfe_mae_ratio")) <= 1.0 or not _beats_null_p(forward.get("summary", {}), nulls, 16, "p75"):
        return "KILL_SIGNAL_FAMILY" if realized_bad else "NO_EDGE_RANDOM_LIKE"
    return "NO_EDGE_RANDOM_LIKE"


def _json_safe_forward(forward: dict[str, Any]) -> dict[str, Any]:
    return {
        "contract": forward["contract"],
        "summary": forward["summary"],
        "by_regime": forward["by_regime"],
    }


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    null_runs: int = 300,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    collected = collect_signal_sets(symbol, data_dir)
    df = collected["df"]
    features = collected["features"]
    realized_lookup = _report_realized_lookup()
    results: list[dict[str, Any]] = []
    for name, payload in collected["signal_sets"].items():
        signals = payload["signals"]
        forward = analyze_forward_excursions(df, features, signals, HORIZONS)
        nulls = run_null_baselines(df, signals, seed=seed, null_runs=null_runs, features=features, horizons=HORIZONS)
        realized = realized_lookup.get(name)
        if realized is None:
            realized = _realized_summary(df, features, signals, str(payload.get("exit_profile", "baseline")))
        decision = classify_signal_family(forward, nulls, realized)
        results.append(
            {
                "name": name,
                "family": payload.get("family"),
                "source": payload.get("source"),
                "mode": payload.get("mode"),
                "exit_profile": payload.get("exit_profile"),
                "decision": decision,
                "forward": _json_safe_forward(forward),
                "null_baseline": nulls,
                "realized": realized,
                "best_regime_edge": _best_regime_edge(forward, nulls),
            }
        )
    decision_counts = {str(k): int(v) for k, v in pd.Series([row["decision"] for row in results]).value_counts().to_dict().items()}
    ranking = sorted(
        results,
        key=lambda row: (
            {"SIGNAL_HAS_EDGE": 4, "EXIT_PROBLEM": 3, "REGIME_ONLY_EDGE": 2, "NO_EDGE_RANDOM_LIKE": 1, "KILL_SIGNAL_FAMILY": 0, "INSUFFICIENT_SAMPLE": -1}.get(row["decision"], -1),
            _numeric(row["forward"]["summary"].get("horizons", {}).get("16", {}).get("mean_forward_bps")),
            _numeric(row["forward"]["summary"].get("horizons", {}).get("16", {}).get("mfe_mae_ratio")),
        ),
        reverse=True,
    )
    return {
        "schema_version": "signal_falsification_lab_v1",
        "report": "SOL_SIGNAL_FALSIFICATION_LAB_V1",
        "generated_at_utc": utc_run_id("signal_falsification_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "contract": {"signal_time": "closed_15m_bar", "entry": "next_bar_open", "legacy_combo_scope": False},
        "params": {"null_runs": int(null_runs), "seed": int(seed), "horizons": list(HORIZONS)},
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "signal_families": results,
        "decision_counts": decision_counts,
        "ranking": [row["name"] for row in ranking],
    }


def summarize_falsification_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "decision_counts": report.get("decision_counts"),
        "top": report.get("ranking", [])[:5],
        "signal_families": len(report.get("signal_families", [])),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | decisions={report['decision_counts']}")
    for name in report.get("ranking", [])[:10]:
        row = next(item for item in report["signal_families"] if item["name"] == name)
        h16 = row["forward"]["summary"].get("horizons", {}).get("16", {})
        print(
            f"  {name}: {row['decision']} sample={row['forward']['summary'].get('sample')} "
            f"fwd16={h16.get('mean_forward_bps')}bps ratio={h16.get('mfe_mae_ratio')} "
            f"realized_pf={row['realized'].get('profit_factor', row['realized'].get('error'))}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Falsify SOL research-stack signals against null baselines")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--null-runs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", default="analysis/signal_falsification_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, null_runs=args.null_runs, seed=args.seed)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("signal_falsification_lab", args.symbol, "15m"),
            run_type="signal_falsification_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/signal_falsification_lab.py",
            params={"symbol": args.symbol.upper(), "null_runs": int(args.null_runs), "seed": int(args.seed)},
            result=summarize_falsification_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
