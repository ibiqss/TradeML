# -*- coding: utf-8 -*-
"""Deep test for the single S4B short-only robustness candidate.

S4B is not a strategy candidate. It is the current best minimal guard from the
S4 robustness envelope: keep only the SHORT side of S4_hurst_trend and test
whether the remaining edge survives path, block-bootstrap, WFA, and negative
controls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.liquid_alpha_lab import _event_rows, _summarize_events, random_walk_p_value  # noqa: E402
from analysis.probe_robustness_envelope import bucket_attribution, enrich_events  # noqa: E402
from analysis.robustness_metrics import cliff_edge_score, max_drawdown_from_returns, monte_carlo_ruin_score, walk_forward_decay_score  # noqa: E402
from analysis.strategy_probe_lab import apply_probe_variant, collect_probe_signals  # noqa: E402


S4B_NAME = "S4B_hurst_trend_short_only"
S4_SOURCE_VARIANT = "S4_hurst_trend"


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _short_only(signals: pd.Series) -> pd.Series:
    out = signals.copy()
    out.loc[out != "SHORT"] = np.nan
    return out


def collect_s4b_events(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    collected = collect_probe_signals(symbol, data_dir)
    df = collected["df"]
    features = collected["features"]
    s4 = apply_probe_variant(collected["base_signals"], features, S4_SOURCE_VARIANT)
    s4b = _short_only(s4)
    events = enrich_events(_event_rows(df, features, s4b), features)
    return {"df": df, "features": features, "signals": s4b, "events": events}


def block_bootstrap_score(
    events: pd.DataFrame,
    *,
    block_size: int = 5,
    n_sims: int = 1000,
    seed: int = 42,
    risk_pct: float = 1.0,
) -> dict[str, Any]:
    returns = pd.to_numeric(events.get("stress_outcome_r_48", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(returns) == 0:
        return {"sample": 0, "decision": "INSUFFICIENT_SAMPLE"}
    block_size = max(1, int(block_size))
    blocks = [returns[start : start + block_size] for start in range(0, len(returns), block_size) if len(returns[start : start + block_size])]
    rng = np.random.default_rng(int(seed))
    totals = np.empty(int(n_sims), dtype=float)
    drawdowns = np.empty(int(n_sims), dtype=float)
    for idx in range(int(n_sims)):
        sampled: list[np.ndarray] = []
        while sum(len(block) for block in sampled) < len(returns):
            sampled.append(blocks[int(rng.integers(0, len(blocks)))])
        path = np.concatenate(sampled)[: len(returns)]
        totals[idx] = float(np.sum(path))
        drawdowns[idx] = max_drawdown_from_returns(path, risk_pct=risk_pct)
    p5 = float(np.percentile(totals, 5))
    p95_dd = float(np.percentile(drawdowns, 95))
    profitable = float(np.mean(totals > 0.0) * 100.0)
    return {
        "sample": int(len(returns)),
        "block_size": int(block_size),
        "simulations": int(n_sims),
        "seed": int(seed),
        "p5_total_r": _round(p5),
        "median_total_r": _round(np.percentile(totals, 50)),
        "p95_max_drawdown_pct": _round(p95_dd),
        "profitable_rate": _round(profitable),
        "decision": "PASS" if p5 > 0 and profitable >= 75.0 and p95_dd < 50.0 else "FAIL",
    }


def shifted_signal_negative_controls(
    df: pd.DataFrame,
    features: pd.DataFrame,
    signals: pd.Series,
    shifts: tuple[int, ...] = (1, 2, 4),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    values = signals.to_numpy(dtype=object)
    index = signals.index
    for shift in shifts:
        shifted = pd.Series(np.nan, index=index, dtype=object)
        for pos, side in enumerate(values):
            target = pos + int(shift)
            if side == "SHORT" and target < len(shifted):
                shifted.iloc[target] = "SHORT"
        events = enrich_events(_event_rows(df, features, shifted), features)
        summary = _summarize_events(events)
        significance = random_walk_p_value(events, n_sims=1000)
        rows.append(
            {
                "shift_bars": int(shift),
                "signals": int(shifted.notna().sum()),
                "summary": summary,
                "statistical_significance": significance,
            }
        )
    return rows


def timing_specificity(base_summary: dict[str, Any], controls: list[dict[str, Any]]) -> dict[str, Any]:
    base_stress = float(base_summary.get("stress_expectancy_r", 0.0) or 0.0)
    if not controls:
        return {"decision": "NO_CONTROLS"}
    control_stress = [float(row.get("summary", {}).get("stress_expectancy_r", 0.0) or 0.0) for row in controls]
    max_control = max(control_stress)
    ratio = max_control / base_stress if base_stress > 0 else 999.0
    decision = "PASS" if base_stress > 0 and ratio < 0.75 else "FAIL"
    return {
        "base_stress_expectancy_r": _round(base_stress),
        "max_shifted_control_stress_expectancy_r": _round(max_control),
        "control_to_base_ratio": _round(ratio),
        "decision": decision,
    }


def final_decision(metrics: dict[str, Any]) -> str:
    summary = metrics["summary"]
    sample = int(summary.get("sample", 0) or 0)
    if sample < 80:
        return "REJECT_SAMPLE_LOSS"
    if float(summary.get("stress_expectancy_r", 0.0) or 0.0) <= 0:
        return "REJECT_STRESS_NEGATIVE"
    if metrics["statistical_significance"].get("decision") != "SIGNIFICANT":
        return "REJECT_NOT_SIGNIFICANT"
    if metrics["timing_specificity"].get("decision") != "PASS":
        return "REJECT_TIMING_NOT_SPECIFIC"
    if metrics["cliff_edge"].get("decision") == "PASS" and metrics["monte_carlo"].get("decision") == "PASS" and metrics["block_bootstrap"].get("decision") == "PASS" and metrics["walk_forward"].get("decision") == "PASS":
        return "CONTROLLED_RETEST"
    if metrics["cliff_edge"].get("decision") == "PASS" and metrics["block_bootstrap"].get("decision") == "PASS":
        return "RESEARCH_MORE_WFA_MC"
    if metrics["cliff_edge"].get("decision") == "PASS":
        return "RESEARCH_MORE_LEFT_TAIL"
    return "REJECT_PATH_FRAGILITY"


def build_report(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    *,
    mc_sims: int = 1000,
    block_sims: int = 1000,
) -> dict[str, Any]:
    collected = collect_s4b_events(symbol, data_dir)
    df = collected["df"]
    features = collected["features"]
    signals = collected["signals"]
    events = collected["events"]

    summary = _summarize_events(events)
    controls = shifted_signal_negative_controls(df, features, signals)
    result_metrics = {
        "summary": summary,
        "cliff_edge": cliff_edge_score(events),
        "monte_carlo": monte_carlo_ruin_score(events, n_sims=mc_sims),
        "block_bootstrap": block_bootstrap_score(events, n_sims=block_sims),
        "walk_forward": walk_forward_decay_score(events),
        "statistical_significance": random_walk_p_value(events),
        "negative_controls": controls,
        "timing_specificity": timing_specificity(summary, controls),
    }
    decision = final_decision(result_metrics)
    return {
        "schema_version": "s4b_short_only_deep_test_v1",
        "report": "SOL_S4B_HURST_TREND_SHORT_ONLY_DEEP_TEST_V1",
        "generated_at_utc": utc_run_id("s4b_short_only_deep_test", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "target_variant": S4B_NAME,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "legacy_combo_scope": False,
        "contract": {"scope": "single_variant_deep_test_only", "candidate_file": False, "live_config": False, "approved_strategy": False},
        "params": {"mc_sims": int(mc_sims), "block_sims": int(block_sims), "negative_control_shifts": [1, 2, 4]},
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "signals": {"total": int(signals.notna().sum()), "short": int((signals == "SHORT").sum())},
        "metrics": result_metrics,
        "attribution": bucket_attribution(events),
        "decision": decision,
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "target_variant": report.get("target_variant"),
        "decision": report.get("decision"),
        "signals": report.get("signals"),
        "summary": report.get("metrics", {}).get("summary"),
    }


def print_summary(report: dict[str, Any]) -> None:
    metrics = report["metrics"]
    summary = metrics["summary"]
    print(
        f"{report['report']} | {report['symbol']} | decision={report['decision']} "
        f"signals={report['signals']['total']} stress={summary.get('stress_expectancy_r')}R"
    )
    print(
        f"  cliff={metrics['cliff_edge'].get('decision')} mc={metrics['monte_carlo'].get('decision')} "
        f"block={metrics['block_bootstrap'].get('decision')} wf={metrics['walk_forward'].get('decision')} "
        f"timing={metrics['timing_specificity'].get('decision')}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S4B short-only deep robustness test")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--mc-sims", type=int, default=1000)
    parser.add_argument("--block-sims", type=int, default=1000)
    parser.add_argument("--save", default="analysis/reports/s4b_short_only_deep_test_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, mc_sims=args.mc_sims, block_sims=args.block_sims)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("s4b_short_only_deep_test", args.symbol, "15m"),
            run_type="s4b_short_only_deep_test",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/s4b_short_only_deep_test.py",
            params={"symbol": args.symbol.upper(), "mc_sims": int(args.mc_sims), "block_sims": int(args.block_sims)},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
