# -*- coding: utf-8 -*-
"""S4 Hurst-trend robustness envelope lab.

This lab diagnoses the cliff-edge / Monte Carlo failure of S4_hurst_trend and
tests only minimal veto guards. It is not an optimizer and never writes strategy
candidates, approved strategies, or live config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.liquid_alpha_lab import _event_rows, _summarize_events, random_walk_p_value  # noqa: E402
from analysis.robustness_metrics import (  # noqa: E402
    cliff_edge_score,
    monte_carlo_ruin_score,
    parameter_neighborhood_score,
    walk_forward_decay_score,
)
from analysis.strategy_probe_lab import apply_probe_variant, collect_probe_signals  # noqa: E402


TARGET_VARIANT = "S4_hurst_trend"
ATTRIBUTION_COLUMNS = (
    "side",
    "session_label",
    "market_type",
    "volatility_bucket",
    "mtf_trend_alignment",
    "nearest_liquidity_side",
    "nearest_liquidity_level_type",
    "hurst_bucket",
    "range_expansion_bucket",
    "rvol_bucket",
    "risk_bucket",
    "cluster_bucket",
)


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _feature_at_events(events: pd.DataFrame, features: pd.DataFrame, col: str, default: Any = "unknown") -> pd.Series:
    if events.empty or col not in features.columns:
        return pd.Series(default, index=events.index)
    indexed = features.reindex(pd.to_datetime(events["signal_time"]))
    return indexed[col].reset_index(drop=True).reindex(events.index).fillna(default)


def _bucket_numeric(series: pd.Series, cuts: list[float], labels: list[str]) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    out = pd.Series("unknown", index=series.index, dtype=object)
    for idx, value in values.items():
        if not np.isfinite(value):
            continue
        for cut, label in zip(cuts, labels):
            if value < cut:
                out.loc[idx] = label
                break
        else:
            out.loc[idx] = labels[-1]
    return out


def _cluster_bucket(signal_times: pd.Series, max_gap_bars: int = 4) -> pd.Series:
    if signal_times.empty:
        return pd.Series(dtype=object)
    times = pd.to_datetime(signal_times).reset_index(drop=True)
    gaps = times.diff().dt.total_seconds().div(15 * 60).fillna(9999)
    cluster_id = (gaps > int(max_gap_bars)).cumsum()
    cluster_sizes = cluster_id.map(cluster_id.value_counts())
    out = pd.Series("single", index=signal_times.index, dtype=object)
    out.loc[cluster_sizes.to_numpy() >= 2] = "clustered"
    out.loc[cluster_sizes.to_numpy() >= 4] = "dense_cluster"
    return out


def enrich_events(events: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    if out.empty:
        return out
    for col in [
        "session_label",
        "market_type",
        "volatility_bucket",
        "mtf_trend_alignment",
        "nearest_liquidity_side",
        "nearest_liquidity_level_type",
    ]:
        out[col] = _feature_at_events(out, features, col)
    out["hurst_value"] = pd.to_numeric(_feature_at_events(out, features, "hurst_96", np.nan), errors="coerce")
    out["range_expansion_ratio"] = pd.to_numeric(_feature_at_events(out, features, "range_expansion_ratio", np.nan), errors="coerce")
    out["rvol_20"] = pd.to_numeric(_feature_at_events(out, features, "rvol_20", np.nan), errors="coerce")
    out["hurst_bucket"] = _bucket_numeric(out["hurst_value"], [0.58, 0.65, 0.75], ["trend_low", "trend_mid", "trend_high", "trend_extreme"])
    out["range_expansion_bucket"] = _bucket_numeric(out["range_expansion_ratio"], [1.0, 1.5, 2.0], ["compressed", "normal", "expanded", "shock"])
    out["rvol_bucket"] = _bucket_numeric(out["rvol_20"], [1.0, 1.5, 2.5], ["dry", "normal", "active", "surge"])
    out["risk_bucket"] = _bucket_numeric(pd.to_numeric(out["risk_bps"], errors="coerce"), [80, 160, 260], ["tight", "normal", "wide", "very_wide"])
    out["cluster_bucket"] = _cluster_bucket(out["signal_time"])
    return out


def _toxicity_score(summary: dict[str, Any], sample: int) -> float:
    expectancy = float(summary.get("stress_expectancy_r", 0.0) or 0.0)
    p75_mae = float(summary.get("p75_mae_r", 0.0) or 0.0)
    near_stop = float(summary.get("near_stop_rate", 0.0) or 0.0) / 100.0
    sample_weight = min(1.0, sample / 20.0)
    return _round(sample_weight * (max(0.0, -expectancy) + 0.35 * max(0.0, p75_mae - 1.0) + 0.25 * near_stop))


def bucket_attribution(events: pd.DataFrame, min_bucket_sample: int = 8) -> dict[str, list[dict[str, Any]]]:
    attribution: dict[str, list[dict[str, Any]]] = {}
    if events.empty:
        return attribution
    for col in ATTRIBUTION_COLUMNS:
        if col not in events.columns:
            continue
        rows: list[dict[str, Any]] = []
        for bucket, group in events.groupby(col, dropna=False, sort=True):
            summary = _summarize_events(group)
            cliff = cliff_edge_score(group)
            row = {
                "bucket": str(bucket),
                "sample": int(len(group)),
                "share": _round(len(group) / len(events)),
                "expectancy_r": summary.get("expectancy_r"),
                "stress_expectancy_r": summary.get("stress_expectancy_r"),
                "profit_factor": summary.get("profit_factor"),
                "p75_mae_r": cliff.get("p75_mae_r"),
                "near_stop_rate": cliff.get("near_stop_rate"),
                "decision": "MEASURED" if len(group) >= int(min_bucket_sample) else "NOISY",
            }
            row["toxicity_score"] = _toxicity_score(row, len(group))
            rows.append(row)
        attribution[col] = sorted(rows, key=lambda item: (item["toxicity_score"], item["sample"]), reverse=True)
    return attribution


def _veto_mask(events: pd.DataFrame, name: str) -> pd.Series:
    if name == "drop_dense_clusters":
        return events.get("cluster_bucket", pd.Series("", index=events.index)).ne("dense_cluster")
    if name == "drop_very_wide_risk":
        return events.get("risk_bucket", pd.Series("", index=events.index)).ne("very_wide")
    if name == "drop_shock_range":
        return events.get("range_expansion_bucket", pd.Series("", index=events.index)).ne("shock")
    if name == "short_only":
        return events.get("side", pd.Series("", index=events.index)).eq("SHORT")
    if name == "drop_late_us":
        return events.get("session_label", pd.Series("", index=events.index)).ne("late_us")
    raise ValueError(f"unknown veto: {name}")


def candidate_veto_names() -> list[str]:
    return ["drop_dense_clusters", "drop_very_wide_risk", "drop_shock_range", "short_only", "drop_late_us"]


def _signals_from_event_times(signals: pd.Series, allowed_times: set[pd.Timestamp]) -> pd.Series:
    out = signals.copy()
    out.loc[~out.index.isin(allowed_times)] = np.nan
    return out


def evaluate_veto_candidate(
    df: pd.DataFrame,
    features: pd.DataFrame,
    base_signals: pd.Series,
    enriched_events: pd.DataFrame,
    name: str,
    *,
    mc_sims: int = 1000,
    p_sims: int = 2000,
) -> dict[str, Any]:
    keep = _veto_mask(enriched_events, name)
    allowed_times = set(pd.to_datetime(enriched_events.loc[keep, "signal_time"]))
    signals = _signals_from_event_times(base_signals, allowed_times)
    events = enrich_events(_event_rows(df, features, signals), features)
    summary = _summarize_events(events)
    cliff = cliff_edge_score(events)
    mc = monte_carlo_ruin_score(events, n_sims=mc_sims)
    wf = walk_forward_decay_score(events)
    significance = random_walk_p_value(events, n_sims=p_sims)
    return {
        "name": name,
        "signals": {"total": int(signals.notna().sum()), "long": int((signals == "LONG").sum()), "short": int((signals == "SHORT").sum())},
        "sample": int(len(events)),
        "removed": int(len(enriched_events) - len(events)),
        "removed_rate": _round(1.0 - (len(events) / len(enriched_events))) if len(enriched_events) else 0.0,
        "summary": summary,
        "cliff_edge": cliff,
        "monte_carlo_ruin": mc,
        "walk_forward_decay": wf,
        "statistical_significance": significance,
        "stress_expectancy_r": summary.get("stress_expectancy_r", 0.0),
        "decision": classify_veto_result(summary, cliff, mc, wf, significance),
    }


def classify_veto_result(summary: dict[str, Any], cliff: dict[str, Any], mc: dict[str, Any], wf: dict[str, Any], significance: dict[str, Any]) -> str:
    sample = int(summary.get("sample", 0) or 0)
    if sample < 80:
        return "REJECT_SAMPLE_LOSS"
    if float(summary.get("stress_expectancy_r", 0.0) or 0.0) <= 0:
        return "REJECT_STRESS_NEGATIVE"
    if significance.get("decision") != "SIGNIFICANT":
        return "REJECT_NOT_SIGNIFICANT"
    if cliff.get("decision") == "PASS" and mc.get("decision") == "PASS" and wf.get("decision") == "PASS":
        return "CONTROLLED_RETEST"
    if cliff.get("decision") == "PASS" or mc.get("decision") == "PASS":
        return "IMPROVED_RESEARCH_MORE"
    return "REJECT_NO_ROBUSTNESS_GAIN"


def _best_veto(vetoes: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not vetoes:
        return None
    rank = {"CONTROLLED_RETEST": 4, "IMPROVED_RESEARCH_MORE": 3, "REJECT_NO_ROBUSTNESS_GAIN": 2, "REJECT_NOT_SIGNIFICANT": 1, "REJECT_STRESS_NEGATIVE": 0, "REJECT_SAMPLE_LOSS": -1}
    return sorted(
        vetoes,
        key=lambda row: (
            rank.get(str(row.get("decision")), -1),
            float(row.get("stress_expectancy_r", 0.0) or 0.0),
            -float(row.get("removed_rate", 0.0) or 0.0),
        ),
        reverse=True,
    )[0]


def final_decision(base: dict[str, Any], best: dict[str, Any] | None, neighborhood: dict[str, Any]) -> str:
    if best is None:
        return "NO_ACTIONABLE_VETO"
    if best.get("decision") == "CONTROLLED_RETEST" and neighborhood.get("decision") == "PASS":
        return "CONTROLLED_RETEST"
    if best.get("decision") in {"CONTROLLED_RETEST", "IMPROVED_RESEARCH_MORE"}:
        return "RESEARCH_MORE_ROBUSTNESS"
    if base.get("monte_carlo_ruin", {}).get("decision") == "FAIL" and base.get("cliff_edge", {}).get("decision") == "FAIL":
        return "KEEP_DIAGNOSING_CLIFF"
    return "NO_ROBUSTNESS_IMPROVEMENT"


def collect_s4_events(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    collected = collect_probe_signals(symbol, data_dir)
    df = collected["df"]
    features = collected["features"]
    base = collected["base_signals"]
    signals = apply_probe_variant(base, features, TARGET_VARIANT)
    events = enrich_events(_event_rows(df, features, signals), features)
    return {"df": df, "features": features, "signals": signals, "events": events}


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    mc_sims: int = 1000,
    p_sims: int = 2000,
) -> dict[str, Any]:
    collected = collect_s4_events(symbol, data_dir)
    df = collected["df"]
    features = collected["features"]
    signals = collected["signals"]
    events = collected["events"]

    base_summary = _summarize_events(events)
    base = {
        "summary": base_summary,
        "cliff_edge": cliff_edge_score(events),
        "monte_carlo_ruin": monte_carlo_ruin_score(events, n_sims=mc_sims),
        "walk_forward_decay": walk_forward_decay_score(events),
        "statistical_significance": random_walk_p_value(events, n_sims=p_sims),
    }
    attribution = bucket_attribution(events)
    vetoes = [evaluate_veto_candidate(df, features, signals, events, name, mc_sims=mc_sims, p_sims=p_sims) for name in candidate_veto_names()]
    neighborhood = parameter_neighborhood_score(
        [
            {
                "sample": row["sample"],
                "stress_expectancy_r": row["summary"].get("stress_expectancy_r", 0.0),
            }
            for row in vetoes
        ]
    )
    best = _best_veto(vetoes)
    return {
        "schema_version": "probe_robustness_envelope_v1",
        "report": "SOL_S4_HURST_TREND_ROBUSTNESS_ENVELOPE_V1",
        "generated_at_utc": utc_run_id("s4_hurst_trend_robustness", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "target_variant": TARGET_VARIANT,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "legacy_combo_scope": False,
        "contract": {"scope": "diagnose_and_minimal_veto_only", "candidate_file": False, "live_config": False, "approved_strategy": False},
        "params": {"mc_sims": int(mc_sims), "p_sims": int(p_sims), "candidate_vetoes": candidate_veto_names()},
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "base": base,
        "attribution": attribution,
        "candidate_vetoes": vetoes,
        "neighborhood": neighborhood,
        "best_veto": best,
        "decision": final_decision(base, best, neighborhood),
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "target_variant": report.get("target_variant"),
        "decision": report.get("decision"),
        "base_sample": report.get("base", {}).get("summary", {}).get("sample"),
        "best_veto": (report.get("best_veto") or {}).get("name"),
        "best_veto_decision": (report.get("best_veto") or {}).get("decision"),
    }


def print_summary(report: dict[str, Any]) -> None:
    base = report["base"]["summary"]
    print(
        f"{report['report']} | {report['symbol']} | decision={report['decision']} "
        f"base_sample={base.get('sample')} stress={base.get('stress_expectancy_r')}R"
    )
    best = report.get("best_veto") or {}
    print(f"  best_veto={best.get('name')} decision={best.get('decision')} sample={best.get('sample')} stress={best.get('stress_expectancy_r')}")
    for item in report.get("candidate_vetoes", []):
        print(f"  {item['name']}: {item['decision']} sample={item['sample']} stress={item['summary'].get('stress_expectancy_r')} cliff={item['cliff_edge'].get('decision')} mc={item['monte_carlo_ruin'].get('decision')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose S4 Hurst-trend robustness and minimal veto guards")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--mc-sims", type=int, default=1000)
    parser.add_argument("--p-sims", type=int, default=2000)
    parser.add_argument("--save", default="analysis/reports/s4_hurst_trend_robustness_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, mc_sims=args.mc_sims, p_sims=args.p_sims)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("s4_hurst_trend_robustness", args.symbol, "15m"),
            run_type="probe_robustness_envelope",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probe_robustness_envelope.py",
            params={"symbol": args.symbol.upper(), "mc_sims": int(args.mc_sims), "p_sims": int(args.p_sims)},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
