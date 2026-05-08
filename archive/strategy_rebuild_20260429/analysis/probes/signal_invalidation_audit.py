# -*- coding: utf-8 -*-
"""Signal identity audit for S4/S4B research probes.

This lab decides whether S4/S4B carry entry-timing edge or only identify a
tradable-looking regime. It is research-only and never writes live/candidate
strategy artifacts.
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
from analysis.liquid_alpha_lab import _event_rows, _summarize_events  # noqa: E402
from analysis.probe_robustness_envelope import enrich_events  # noqa: E402
from analysis.robustness_metrics import monte_carlo_ruin_score, walk_forward_decay_score  # noqa: E402
from analysis.strategy_probe_lab import apply_probe_variant, collect_probe_signals  # noqa: E402


S4_NAME = "S4_hurst_trend"
S4B_NAME = "S4B_hurst_trend_short_only"
DEFAULT_HORIZONS = (1, 2, 4, 8, 16, 32, 48)
MATCH_BUCKETS = {
    "random_in_regime": (
        ("hurst_regime", "market_type", "volatility_bucket", "mtf_trend_alignment", "session_label"),
        ("hurst_regime", "volatility_bucket", "session_label"),
        ("hurst_regime", "session_label"),
        ("session_label",),
    ),
    "random_in_session": (("session_label",),),
    "random_global_eligible": ((),),
}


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


def _short_only(signals: pd.Series) -> pd.Series:
    out = signals.copy()
    out.loc[out != "SHORT"] = np.nan
    return out


def _eligible_index(index: pd.Index, max_horizon: int = 48) -> pd.Index:
    keep = max(0, len(index) - int(max_horizon) - 1)
    return index[:keep]


def _signal_counts(signals: pd.Series) -> dict[str, int]:
    return {
        "total": int(signals.notna().sum()),
        "long": int((signals == "LONG").sum()),
        "short": int((signals == "SHORT").sum()),
    }


def collect_target_signal_sets(symbol: str = "SOL", data_dir: str | Path = "data/historical") -> dict[str, Any]:
    collected = collect_probe_signals(symbol, data_dir)
    features = collected["features"]
    s4 = apply_probe_variant(collected["base_signals"], features, S4_NAME)
    s4b = _short_only(s4)
    return {
        "df": collected["df"],
        "features": features,
        "signals": {
            S4_NAME: s4,
            S4B_NAME: s4b,
        },
    }


def build_shifted_controls(signals: pd.Series, shifts: tuple[int, ...] = (1, 2, 4, 8)) -> dict[str, pd.Series]:
    controls: dict[str, pd.Series] = {}
    values = signals.to_numpy(dtype=object)
    index = signals.index
    for shift in shifts:
        shifted = _empty_signals(index)
        for pos, side in enumerate(values):
            target = pos + int(shift)
            if side in {"LONG", "SHORT"} and target < len(shifted):
                shifted.iloc[target] = side
        controls[f"shift_plus_{int(shift)}"] = shifted
    return controls


def _bucket_frame(features: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(index=features.index)
    for col in ["hurst_regime", "market_type", "volatility_bucket", "mtf_trend_alignment", "session_label"]:
        frame[col] = features.get(col, pd.Series("missing", index=features.index)).fillna("missing").astype(str)
    return frame


def _key_for(row: pd.Series, cols: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(row[col]) for col in cols)


def _sampler_maps(
    features: pd.DataFrame,
    signals: pd.Series,
    bucket_specs: tuple[tuple[str, ...], ...],
) -> tuple[pd.DataFrame, list[tuple[tuple[str, ...], dict[tuple[str, ...], list[pd.Timestamp]]]]]:
    buckets = _bucket_frame(features)
    eligible = set(pd.Timestamp(ts) for ts in _eligible_index(features.index))
    banned = set(pd.Timestamp(ts) for ts in signals.dropna().index)
    maps: list[tuple[tuple[str, ...], dict[tuple[str, ...], list[pd.Timestamp]]]] = []
    eligible_mask = buckets.index.isin(eligible) & ~buckets.index.isin(banned)
    for cols in bucket_specs:
        grouped: dict[tuple[str, ...], list[pd.Timestamp]] = {}
        subset = buckets.loc[eligible_mask]
        if cols:
            for key, group in subset.groupby(list(cols), sort=False, dropna=False):
                normalized = key if isinstance(key, tuple) else (key,)
                grouped[tuple(str(item) for item in normalized)] = [pd.Timestamp(ts) for ts in group.index]
        else:
            grouped[("__global__",)] = [pd.Timestamp(ts) for ts in subset.index]
        maps.append((cols, grouped))
    return buckets, maps


def _sample_matching_side(
    *,
    buckets: pd.DataFrame,
    sampler_maps: list[tuple[tuple[str, ...], dict[tuple[str, ...], list[pd.Timestamp]]]],
    active_time: pd.Timestamp,
    used_times: set[pd.Timestamp],
    rng: np.random.Generator,
) -> tuple[pd.Timestamp | None, str]:
    active_row = buckets.loc[active_time]
    for level, (cols, grouped) in enumerate(sampler_maps):
        key = _key_for(active_row, cols) if cols else ("__global__",)
        candidates = grouped.get(key, [])
        if candidates:
            for _ in range(20):
                selected = candidates[int(rng.integers(0, len(candidates)))]
                if selected not in used_times:
                    return selected, f"level_{level}:{'+'.join(cols) if cols else 'global'}"
            choices = [ts for ts in candidates if ts not in used_times]
            if choices:
                selected = choices[int(rng.integers(0, len(choices)))]
                return selected, f"level_{level}:{'+'.join(cols) if cols else 'global'}"
    return None, "no_match"


def _random_control_run(
    features: pd.DataFrame,
    signals: pd.Series,
    buckets: pd.DataFrame,
    sampler_maps: list[tuple[tuple[str, ...], dict[tuple[str, ...], list[pd.Timestamp]]]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    out = _empty_signals(features.index)
    used: set[pd.Timestamp] = set()
    fallback_levels: dict[str, int] = {}
    dropped = 0
    for ts, side in signals.dropna().items():
        if side not in {"LONG", "SHORT"} or ts not in buckets.index:
            continue
        selected, fallback = _sample_matching_side(
            buckets=buckets,
            sampler_maps=sampler_maps,
            active_time=pd.Timestamp(ts),
            used_times=used,
            rng=rng,
        )
        fallback_levels[fallback] = fallback_levels.get(fallback, 0) + 1
        if selected is None:
            dropped += 1
            continue
        out.loc[selected] = side
        used.add(selected)
    return {"signals": out, "fallback_levels": fallback_levels, "dropped": int(dropped)}


def build_matched_random_controls(features: pd.DataFrame, signals: pd.Series, runs: int = 300, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    controls: dict[str, Any] = {}
    for name, bucket_specs in MATCH_BUCKETS.items():
        buckets, maps = _sampler_maps(features, signals, bucket_specs)
        controls[name] = {"runs": [_random_control_run(features, signals, buckets, maps, rng) for _ in range(int(runs))]}
    return controls


def analyze_fixed_horizon_returns(
    df: pd.DataFrame,
    signals: pd.Series,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    active = signals.dropna()
    locs = df.index.get_indexer(active.index)
    for horizon in horizons:
        values: list[float] = []
        long_values: list[float] = []
        short_values: list[float] = []
        for (_, side), signal_loc in zip(active.items(), locs):
            entry_loc = signal_loc + 1
            exit_loc = entry_loc + int(horizon)
            if side not in {"LONG", "SHORT"} or signal_loc < 0 or exit_loc >= len(df):
                continue
            entry = float(df["open"].iloc[entry_loc])
            exit_price = float(df["close"].iloc[exit_loc])
            if not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_price):
                continue
            bps = (exit_price - entry) / entry * 10000.0
            if side == "SHORT":
                bps *= -1.0
                short_values.append(bps)
            else:
                long_values.append(bps)
            values.append(bps)
        series = pd.Series(values, dtype=float)
        rows[str(int(horizon))] = {
            "sample": int(len(series)),
            "avg_return_bps": _round(series.mean()) if len(series) else 0.0,
            "median_return_bps": _round(series.median()) if len(series) else 0.0,
            "hit_rate": _round(float((series > 0).mean() * 100.0)) if len(series) else 0.0,
            "long_avg_return_bps": _round(pd.Series(long_values, dtype=float).mean()) if long_values else 0.0,
            "short_avg_return_bps": _round(pd.Series(short_values, dtype=float).mean()) if short_values else 0.0,
        }
    return rows


def _build_event_lookup(df: pd.DataFrame, features: pd.DataFrame, signal_sets: list[pd.Series]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for side in ("LONG", "SHORT"):
        side_times: set[pd.Timestamp] = set()
        for signals in signal_sets:
            active = signals[signals == side]
            side_times.update(pd.Timestamp(ts) for ts in active.index)
        if not side_times:
            continue
        signals = _empty_signals(df.index)
        valid_times = [ts for ts in side_times if ts in signals.index]
        signals.loc[valid_times] = side
        events = _event_rows(df, features, signals)
        if not events.empty:
            frames.append(events)
    if not frames:
        return pd.DataFrame()
    lookup = pd.concat(frames, ignore_index=True)
    lookup["signal_time"] = pd.to_datetime(lookup["signal_time"])
    lookup["side"] = lookup["side"].astype(str)
    return lookup.set_index(["signal_time", "side"], drop=False).sort_index()


def _events_from_lookup(event_lookup: pd.DataFrame, signals: pd.Series) -> pd.DataFrame:
    if event_lookup.empty or signals.dropna().empty:
        return pd.DataFrame()
    active = signals.dropna()
    keys = pd.MultiIndex.from_arrays([pd.to_datetime(active.index), active.astype(str).to_numpy()], names=["signal_time", "side"])
    existing = keys.intersection(event_lookup.index)
    if len(existing) == 0:
        return pd.DataFrame()
    return event_lookup.loc[existing].copy().reset_index(drop=True)


def _evaluate_series(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, event_lookup: pd.DataFrame | None = None) -> dict[str, Any]:
    events = _events_from_lookup(event_lookup, signals) if event_lookup is not None else _event_rows(df, features, signals)
    events = enrich_events(events, features)
    summary = _summarize_events(events)
    return {
        "signals": _signal_counts(signals),
        "events": int(len(events)),
        "summary": summary,
        "monte_carlo": monte_carlo_ruin_score(events, n_sims=300),
        "walk_forward": walk_forward_decay_score(events),
        "fixed_horizon_forward": analyze_fixed_horizon_returns(df, signals),
    }


def _control_distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"runs": 0, "p50": 0.0, "p90": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=float)
    return {
        "runs": int(len(arr)),
        "mean": _round(arr.mean()),
        "p50": _round(np.percentile(arr, 50)),
        "p75": _round(np.percentile(arr, 75)),
        "p90": _round(np.percentile(arr, 90)),
        "max": _round(arr.max()),
    }


def _summarize_shifted_controls(df: pd.DataFrame, features: pd.DataFrame, controls: dict[str, pd.Series], event_lookup: pd.DataFrame | None = None) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for name, series in controls.items():
        evaluation = _evaluate_series(df, features, series, event_lookup)
        rows[name] = {
            "signals": evaluation["signals"],
            "summary": evaluation["summary"],
            "fixed_horizon_forward": evaluation["fixed_horizon_forward"],
        }
    return rows


def _summarize_random_controls(df: pd.DataFrame, features: pd.DataFrame, controls: dict[str, Any], event_lookup: pd.DataFrame | None = None) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, payload in controls.items():
        stress_values: list[float] = []
        expectancy_values: list[float] = []
        samples: list[int] = []
        fallback_totals: dict[str, int] = {}
        dropped = 0
        for run in payload.get("runs", []):
            events = _events_from_lookup(event_lookup, run["signals"]) if event_lookup is not None else _event_rows(df, features, run["signals"])
            summary = _summarize_events(events)
            stress_values.append(float(summary.get("stress_expectancy_r", 0.0) or 0.0))
            expectancy_values.append(float(summary.get("expectancy_r", 0.0) or 0.0))
            samples.append(int(summary.get("sample", 0) or 0))
            dropped += int(run.get("dropped", 0) or 0)
            for key, value in run.get("fallback_levels", {}).items():
                fallback_totals[key] = fallback_totals.get(key, 0) + int(value)
        output[name] = {
            "runs": int(len(payload.get("runs", []))),
            "stress_expectancy_r": _control_distribution(stress_values),
            "expectancy_r": _control_distribution(expectancy_values),
            "sample": _control_distribution([float(x) for x in samples]),
            "fallback_levels": fallback_totals,
            "dropped_signals": int(dropped),
        }
    return output


def _lift_vs_controls(base: dict[str, Any], shifted: dict[str, Any], randoms: dict[str, Any]) -> dict[str, Any]:
    base_stress = float(base.get("summary", {}).get("stress_expectancy_r", 0.0) or 0.0)
    shifted_values = [float(row.get("summary", {}).get("stress_expectancy_r", 0.0) or 0.0) for row in shifted.values()]
    shifted_p90 = float(np.percentile(shifted_values, 90)) if shifted_values else 0.0
    matched_p90 = max((float(row.get("stress_expectancy_r", {}).get("p90", 0.0) or 0.0) for row in randoms.values()), default=0.0)
    matched_p50 = max((float(row.get("stress_expectancy_r", {}).get("p50", 0.0) or 0.0) for row in randoms.values()), default=0.0)
    return {
        "base_stress_expectancy_r": _round(base_stress),
        "shifted_control_p90_stress_expectancy_r": _round(shifted_p90),
        "matched_random_p50_stress_expectancy_r": _round(matched_p50),
        "matched_random_p90_stress_expectancy_r": _round(matched_p90),
        "beats_shifted_p90": bool(base_stress > shifted_p90),
        "beats_matched_random_p90": bool(base_stress > matched_p90),
        "beats_matched_random_p50": bool(base_stress > matched_p50),
    }


def evaluate_signal_identity(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, controls: dict[str, Any]) -> dict[str, Any]:
    signal_sets = [signals, *controls.get("shifted", {}).values()]
    for payload in controls.get("matched_random", {}).values():
        signal_sets.extend(run["signals"] for run in payload.get("runs", []))
    event_lookup = _build_event_lookup(df, features, signal_sets)
    base = _evaluate_series(df, features, signals, event_lookup)
    shifted = _summarize_shifted_controls(df, features, controls.get("shifted", {}), event_lookup)
    randoms = _summarize_random_controls(df, features, controls.get("matched_random", {}), event_lookup)
    lift = _lift_vs_controls(base, shifted, randoms)
    result = {
        "base_metrics": base,
        "shifted_controls": shifted,
        "matched_random_controls": randoms,
        "fixed_horizon_forward": base["fixed_horizon_forward"],
        "lift_vs_controls": lift,
    }
    result["classification"] = classify_identity(result)
    result["recommendation"] = _recommendation(result["classification"])
    return result


def classify_identity(result: dict[str, Any]) -> str:
    base = result.get("base_metrics", {})
    summary = base.get("summary", {})
    sample = int(summary.get("sample", 0) or 0)
    stress = float(summary.get("stress_expectancy_r", 0.0) or 0.0)
    lift = result.get("lift_vs_controls", {})
    wf = base.get("walk_forward", {})
    final_retention = float(wf.get("final_retention", 0.0) or 0.0)
    fixed_16 = float(result.get("fixed_horizon_forward", {}).get("16", {}).get("avg_return_bps", 0.0) or 0.0)

    if sample < 50 or stress <= 0:
        return "INVALIDATED"
    if not lift.get("beats_matched_random_p50", False):
        return "INVALIDATED"
    if lift.get("beats_shifted_p90", False) and lift.get("beats_matched_random_p90", False) and sample >= 80 and (wf.get("decision") == "PASS" or final_retention >= 0.50):
        return "TIMING_EDGE"
    if fixed_16 <= 0 and stress > 0 and lift.get("beats_matched_random_p50", False):
        return "EXIT_RULE_EDGE"
    if stress > 0:
        return "REGIME_ONLY_EDGE"
    return "INVALIDATED"


def _recommendation(classification: str) -> str:
    if classification == "TIMING_EDGE":
        return "Keep as research-worthy timing signal; require separate validation before any candidate work."
    if classification == "REGIME_ONLY_EDGE":
        return "Demote to context/regime feature; do not trade as entry trigger."
    if classification == "EXIT_RULE_EDGE":
        return "Do not optimize entries; isolate exit/stop geometry in a separate research sprint."
    return "Archive this branch as an entry signal and stop probing it as a strategy."


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical", null_runs: int = 300) -> dict[str, Any]:
    collected = collect_target_signal_sets(symbol, data_dir)
    df = collected["df"]
    features = collected["features"]
    families: dict[str, Any] = {}
    for name, signals in collected["signals"].items():
        controls = {
            "shifted": build_shifted_controls(signals),
            "matched_random": build_matched_random_controls(features, signals, runs=null_runs),
        }
        families[name] = evaluate_signal_identity(df, features, signals, controls)

    return {
        "schema_version": "signal_invalidation_audit_v1",
        "report": "SOL_SIGNAL_INVALIDATION_AND_REGIME_EVENT_STUDY_V1",
        "generated_at_utc": utc_run_id("signal_invalidation_audit", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "legacy_combo_scope": False,
        "contract": {"scope": "signal_identity_audit_only", "candidate_file": False, "live_config": False, "approved_strategy": False},
        "params": {"null_runs": int(null_runs), "shifted_controls": [1, 2, 4, 8], "horizons": list(DEFAULT_HORIZONS)},
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "signal_families": families,
        "classification": {name: payload.get("classification") for name, payload in families.items()},
        "recommendation": {name: payload.get("recommendation") for name, payload in families.items()},
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "classification": report.get("classification"),
        "recommendation": report.get("recommendation"),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | classifications={report['classification']}")
    for name, payload in report["signal_families"].items():
        base = payload["base_metrics"]["summary"]
        lift = payload["lift_vs_controls"]
        print(
            f"  {name}: {payload['classification']} sample={base.get('sample')} "
            f"stress={base.get('stress_expectancy_r')}R shifted_p90={lift.get('shifted_control_p90_stress_expectancy_r')} "
            f"matched_p90={lift.get('matched_random_p90_stress_expectancy_r')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL S4/S4B signal invalidation audit")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--null-runs", type=int, default=300)
    parser.add_argument("--save", default="analysis/reports/signal_invalidation_audit_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, null_runs=args.null_runs)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("signal_invalidation_audit", args.symbol, "15m"),
            run_type="signal_invalidation_audit",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/probes/signal_invalidation_audit.py",
            params={"symbol": args.symbol.upper(), "null_runs": int(args.null_runs)},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
