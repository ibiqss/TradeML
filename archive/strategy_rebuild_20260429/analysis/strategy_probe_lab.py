# -*- coding: utf-8 -*-
"""Regime-conditioned strategy probe lab for SOL 15m research.

This is not a strategy generator. It takes the only current anomaly with a
surviving clue (`btc_beta_reaction`) and falsifies progressively stricter probe
variants under extreme-volatility conditions.
"""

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
from analysis.liquid_alpha_lab import (  # noqa: E402
    _engineering_decision,
    _event_rows,
    _summarize_events,
    add_hurst_regime,
    analyze_path_quality,
    analyze_walk_forward,
    random_walk_p_value,
    run_monte_carlo_on_events,
)
from analysis.raw_price_anomaly_lab import build_anomaly_frame, detect_btc_beta_reaction, detect_liquidity_sweep_reclaim  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


PROBE_VARIANTS = (
    "S0_beta_raw",
    "S1_extreme_vol",
    "S2_extreme_no_compression",
    "S3_liquidity_confirmed",
    "S4_hurst_trend",
    "S5_mtf_aligned",
    "S6_corr_rs_strict",
)


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _empty_signals(index: pd.Index) -> pd.Series:
    return pd.Series(np.nan, index=index, dtype=object)


def build_probe_frame(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> pd.DataFrame:
    """Build the context frame for btc-beta strategy probes."""

    return add_hurst_regime(build_anomaly_frame(symbol, data_dir))


def _compression_mask(features: pd.DataFrame) -> pd.Series:
    idx = features.index
    market_type = features.get("market_type", pd.Series("", index=idx)).fillna("").astype(str)
    atr_rank = pd.to_numeric(features.get("atr_pct_rank_200", pd.Series(np.nan, index=idx)), errors="coerce")
    range_expansion = pd.to_numeric(features.get("range_expansion_ratio", pd.Series(np.nan, index=idx)), errors="coerce")
    rvol = pd.to_numeric(features.get("rvol_20", pd.Series(np.nan, index=idx)), errors="coerce")
    return market_type.eq("squeeze") | ((atr_rank <= 0.25) & (range_expansion <= 0.90) & (rvol <= 0.90))


def _extreme_vol_mask(features: pd.DataFrame) -> pd.Series:
    idx = features.index
    volatility_bucket = features.get("volatility_bucket", pd.Series("", index=idx)).fillna("").astype(str)
    atr_bucket = features.get("atr_regime_bucket", pd.Series("", index=idx)).fillna("").astype(str)
    btc_vol = pd.to_numeric(features.get("btc_vol_rank", pd.Series(np.nan, index=idx)), errors="coerce")
    range_expansion = pd.to_numeric(features.get("range_expansion_ratio", pd.Series(np.nan, index=idx)), errors="coerce")
    rvol = pd.to_numeric(features.get("rvol_20", pd.Series(np.nan, index=idx)), errors="coerce")
    return volatility_bucket.eq("extreme") | atr_bucket.eq("extreme") | ((btc_vol >= 0.90) & ((range_expansion >= 1.50) | (rvol >= 1.50)))


def _recent_same_side_confirmation(base: pd.Series, confirmation: pd.Series, window: int = 12) -> pd.Series:
    out = pd.Series(False, index=base.index)
    last_seen: dict[str, int] = {}
    for pos, side in enumerate(confirmation):
        if side in {"LONG", "SHORT"}:
            last_seen[str(side)] = pos
        base_side = base.iloc[pos]
        if base_side in {"LONG", "SHORT"}:
            confirm_pos = last_seen.get(str(base_side))
            out.iloc[pos] = confirm_pos is not None and 0 <= pos - confirm_pos <= int(window)
    return out


def _liquidity_confirmation_mask(features: pd.DataFrame, base: pd.Series) -> pd.Series:
    sweep = detect_liquidity_sweep_reclaim(features, reclaim_bars=3)
    recent_sweep = _recent_same_side_confirmation(base, sweep, window=12)
    near_level = features.get("near_liquidity_level", pd.Series(False, index=features.index)).fillna(False).astype(bool)
    return recent_sweep | near_level


def _mtf_alignment_mask(features: pd.DataFrame, signals: pd.Series) -> pd.Series:
    alignment = features.get("mtf_trend_alignment", pd.Series("neutral", index=features.index)).fillna("neutral").astype(str)
    return ((signals == "LONG") & alignment.eq("bullish")) | ((signals == "SHORT") & alignment.eq("bearish"))


def _corr_rs_mask(features: pd.DataFrame, signals: pd.Series) -> pd.Series:
    corr = pd.to_numeric(features.get("corr_btc_96", pd.Series(np.nan, index=features.index)), errors="coerce")
    rs = pd.to_numeric(features.get("sol_vs_btc_rs_96", pd.Series(np.nan, index=features.index)), errors="coerce")
    strong_corr = corr >= 0.40
    strong_dislocation = rs <= -0.005
    return strong_corr & strong_dislocation & signals.isin(["LONG", "SHORT"])


def apply_probe_variant(base_signals: pd.Series, features: pd.DataFrame, variant: str) -> pd.Series:
    """Apply a fixed probe variant without ever creating new signals."""

    if variant not in PROBE_VARIANTS:
        raise ValueError(f"unknown probe variant: {variant}")
    out = base_signals.copy()
    if variant == "S0_beta_raw":
        return out

    out.loc[~_extreme_vol_mask(features)] = np.nan
    if variant == "S1_extreme_vol":
        return out

    out.loc[_compression_mask(features)] = np.nan
    if variant == "S2_extreme_no_compression":
        return out

    out.loc[~_liquidity_confirmation_mask(features, out)] = np.nan
    if variant == "S3_liquidity_confirmed":
        return out

    out.loc[~features.get("hurst_regime", pd.Series("neutral", index=features.index)).eq("trend")] = np.nan
    if variant == "S4_hurst_trend":
        return out

    out.loc[~_mtf_alignment_mask(features, out)] = np.nan
    if variant == "S5_mtf_aligned":
        return out

    out.loc[~_corr_rs_mask(features, out)] = np.nan
    return out


def collect_probe_signals(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    features = build_probe_frame(symbol, data_dir)
    base = detect_btc_beta_reaction(features)
    variants = {variant: apply_probe_variant(base, features, variant) for variant in PROBE_VARIANTS}
    return {"df": df, "features": features, "base_signals": base, "variants": variants}


def _evaluate_events(events: pd.DataFrame, *, mc_sims: int = 1000, p_sims: int = 2000) -> dict[str, Any]:
    full = _summarize_events(events)
    walk_forward = analyze_walk_forward(events)
    monte_carlo = run_monte_carlo_on_events(events, n_sims=mc_sims)
    path_quality = analyze_path_quality(events)
    significance = random_walk_p_value(events, n_sims=p_sims)
    decision = _engineering_decision(
        full=full,
        holdout=full,
        walk_forward=walk_forward,
        monte_carlo=monte_carlo,
        path_quality=path_quality,
        significance=significance,
    )
    return {
        "full": full,
        "walk_forward": walk_forward,
        "monte_carlo": monte_carlo,
        "path_quality": path_quality,
        "statistical_significance": significance,
        "decision": decision,
    }


def evaluate_probe_variants(
    df: pd.DataFrame,
    features: pd.DataFrame,
    variants: dict[str, pd.Series],
    *,
    mc_sims: int = 1000,
    p_sims: int = 2000,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    previous_count: int | None = None
    for variant in PROBE_VARIANTS:
        signals = variants[variant]
        events = _event_rows(df, features, signals)
        evaluation = _evaluate_events(events, mc_sims=mc_sims, p_sims=p_sims)
        count = int(signals.notna().sum())
        rows.append(
            {
                "variant": variant,
                "signals": {"total": count, "long": int((signals == "LONG").sum()), "short": int((signals == "SHORT").sum())},
                "signal_reduction_from_previous": _round(1.0 - (count / previous_count)) if previous_count else 0.0,
                **evaluation,
            }
        )
        previous_count = count
    return rows


def _rank_key(row: dict[str, Any]) -> tuple[int, float, float]:
    decision_rank = {
        "LIMITED_SUCCESS": 6,
        "RESEARCH_MORE": 5,
        "REJECT_PATH_FRAGILITY": 4,
        "REJECT_MONTE_CARLO_RISK": 3,
        "REJECT_WFA_CONFIDENCE_GAP": 2,
        "REJECT_NOT_STATISTICALLY_SIGNIFICANT": 1,
        "REJECT_INSUFFICIENT_SAMPLE": 0,
    }
    full = row.get("full", {})
    return (
        decision_rank.get(str(row.get("decision")), -1),
        float(full.get("stress_expectancy_r", 0.0) or 0.0),
        float(full.get("expectancy_r", 0.0) or 0.0),
    )


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    mc_sims: int = 1000,
    p_sims: int = 2000,
) -> dict[str, Any]:
    collected = collect_probe_signals(symbol, data_dir)
    df = collected["df"]
    features = collected["features"]
    results = evaluate_probe_variants(df, features, collected["variants"], mc_sims=mc_sims, p_sims=p_sims)
    ranked = sorted(results, key=_rank_key, reverse=True)
    return {
        "schema_version": "strategy_probe_lab_v1",
        "report": "SOL_REGIME_CONDITIONED_STRATEGY_PROBE_LAB_V1",
        "generated_at_utc": utc_run_id("strategy_probe_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "legacy_combo_scope": False,
        "base_anomaly": "btc_beta_reaction",
        "probe_contract": {
            "scope": "falsification_only",
            "candidate_file": False,
            "live_config": False,
            "approved_strategy": False,
        },
        "rules": {
            "regime": "extreme volatility only after S1",
            "compression": "hard veto after S2",
            "liquidity": "confirmation/veto only, not primary alpha",
            "ablation": list(PROBE_VARIANTS),
            "graduation_gate": "stress expectancy positive, WFA pass, MC pass, p-value < 0.05, path not cliff-edge",
        },
        "params": {"mc_sims": int(mc_sims), "p_sims": int(p_sims)},
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "probe_results": results,
        "ranking": [row["variant"] for row in ranked],
        "decision_counts": {str(k): int(v) for k, v in pd.Series([row["decision"] for row in results]).value_counts().to_dict().items()},
    }


def summarize_probe_report(report: dict[str, Any]) -> dict[str, Any]:
    top = report.get("ranking", [])[:1]
    best = next((row for row in report.get("probe_results", []) if top and row.get("variant") == top[0]), {})
    return {
        "report": report.get("report"),
        "decision_counts": report.get("decision_counts"),
        "top": top,
        "top_decision": best.get("decision"),
        "top_signals": best.get("signals"),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | decisions={report['decision_counts']}")
    for variant in report["ranking"]:
        row = next(item for item in report["probe_results"] if item["variant"] == variant)
        full = row["full"]
        print(
            f"  {variant}: {row['decision']} signals={row['signals']['total']} "
            f"exp={full.get('expectancy_r')}R stress={full.get('stress_expectancy_r')}R "
            f"pf={full.get('profit_factor')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL regime-conditioned btc-beta strategy probe lab")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--mc-sims", type=int, default=1000)
    parser.add_argument("--p-sims", type=int, default=2000)
    parser.add_argument("--save", default="analysis/reports/strategy_probe_report.json")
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
            run_id=utc_run_id("strategy_probe_lab", args.symbol, "15m"),
            run_type="strategy_probe_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/strategy_probe_lab.py",
            params={"symbol": args.symbol.upper(), "mc_sims": int(args.mc_sims), "p_sims": int(args.p_sims)},
            result=summarize_probe_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
