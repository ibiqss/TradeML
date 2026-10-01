# -*- coding: utf-8 -*-
"""Exact controls for the selected 48h loss-cluster overlay.

This is deliberately a validator, not a selector or promoter.  The 55k entry
gates and the expanded per-symbol extension mix are frozen; the only new
behavior is the event-time circuit breaker from
``long_50k_combo_circuit_breaker_search``.  It writes a research report only.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    BEST_MIX,
    COMBO_DEFAULT,
    BreakerSpec,
    _build_events,
    _extension_mix,
    _period,
    _stats,
    apply_breaker,
)
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events  # noqa: E402
from analysis.strategy_factory.long_50k_combo_extension_probe import _policy  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames, _summary  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402
from analysis.strategy_factory.research_experiment import _monte_carlo  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_circuit_breaker_validation_730d_20260829.json"
SPEC = BreakerSpec(name="global_loss2_pause48h", scope="global", loss_streak=2, cooldown_hours=48)
SHIFTS = (-4, -1, 1, 4)


def _shift_mask(mask: np.ndarray, shift: int) -> np.ndarray:
    out = np.zeros(len(mask), dtype=bool)
    indices = np.flatnonzero(mask) + int(shift)
    indices = indices[(indices >= 0) & (indices < len(mask))]
    out[indices] = True
    return out


def _prepare_masks(combo_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(combo_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    masks = _choice_masks(frames, source)
    selected = combo["results"][0]
    for gate in selected.get("gates", []):
        _apply(masks, arrays, gate)
    return source, combo, masks, frames


def _split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    n = len(ordered)
    cut1, cut2 = int(n * 0.60), int(n * 0.80)
    splits = {"train": ordered[:cut1], "tune": ordered[cut1:cut2], "lockbox": ordered[cut2:]}
    return {name: {"trade_count": len(part), "summary": _stats(part, max(pd.Timestamp(r["signal_time"]) for r in ordered))["full"] if part else None} for name, part in splits.items()}


def _shift_controls(frames: dict[str, pd.DataFrame], masks: dict[str, np.ndarray], extensions: str) -> dict[str, Any]:
    """Shift one symbol's frozen signal stream and reapply the breaker."""
    out: dict[str, Any] = {}
    actual_rows, _ = _policy(frames, masks, _extension_mix(extensions))
    actual, _ = apply_breaker(actual_rows, SPEC)
    for symbol in SYMBOLS:
        by_shift: dict[str, Any] = {}
        for shift in SHIFTS:
            shifted_masks = {s: masks[s].copy() for s in SYMBOLS}
            shifted_masks[symbol] = _shift_mask(masks[symbol], shift)
            rows, _ = _policy(frames, shifted_masks, _extension_mix(extensions))
            accepted, diag = apply_breaker(rows, SPEC)
            symbol_accepted = [row for row in accepted if str(row["symbol"]) == symbol]
            by_shift[str(shift)] = {
                "net_return_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in symbol_accepted)),
                "trade_count": int(len(symbol_accepted)),
                "skipped_trades": int(diag["skipped_trades"]),
            }
        actual_net = float(sum(float(row.get("net_return_bps", 0.0)) for row in actual if str(row["symbol"]) == symbol))
        out[symbol] = {
            "actual_net_bps": actual_net,
            "shifted": by_shift,
            "better_or_equal_shifts": [int(key) for key, value in by_shift.items() if float(value["net_return_bps"]) >= actual_net],
        }
    return out


def _latency_controls(
    frames: dict[str, pd.DataFrame],
    masks: dict[str, np.ndarray],
    extension_mix: str,
    canonical_net_bps: float,
    end: pd.Timestamp,
) -> dict[str, Any]:
    """Rebuild extension decisions for each latency, rather than reusing
    the 4-bar event rows.  This closes the common false-control shortcut.
    """
    extensions = _extension_mix(extension_mix)
    by_latency: dict[str, Any] = {}
    for latency in (0, 1, 2, 4):
        base, alternatives, contexts = _make_events(frames, masks, latency_bars=latency)
        rows = _multiscope_rows(base, alternatives, contexts, extensions)
        accepted, diagnostics = apply_breaker(rows, SPEC)
        summary = _stats(accepted, end)
        by_latency[str(latency)] = {
            "full": summary["full"],
            "recent_120d": summary["recent_120d"],
            "holdout_219d": summary["holdout_219d"],
            "walk_forward_recent_120d": summary["walk_forward_recent_120d"],
            "skipped_trades": int(diagnostics["skipped_trades"]),
            "better_than_canonical_full": bool(latency != 4 and float(summary["full"]["net_return_bps"]) > float(canonical_net_bps)),
        }
    better = [key for key, value in by_latency.items() if value["better_than_canonical_full"]]
    return {
        "canonical_latency_bars": 4,
        "by_latency": by_latency,
        "better_than_canonical": [int(value) for value in better],
        "status": "PASS" if not better else "FAIL",
    }


def _random_timing_control(
    frames: dict[str, pd.DataFrame],
    masks: dict[str, np.ndarray],
    extension_mix: str,
    reference_rows: list[dict[str, Any]],
    actual_net_bps: float,
    runs: int,
) -> dict[str, Any]:
    """Compare the fixed signal stream with random event timing.

    The universe is built once from every fourth closed candle, then the same
    per-symbol event counts are sampled without replacement.  Extension
    decisions and the loss breaker are replayed for each random sample, so the
    control does not compare unlike return columns or leak final outcomes into
    the real stream.
    """
    universe_masks: dict[str, np.ndarray] = {}
    for symbol, frame in frames.items():
        mask = np.zeros(len(frame), dtype=bool)
        stop = max(0, len(frame) - 48 - 5)
        mask[np.arange(0, stop, 4, dtype=int)] = True
        universe_masks[symbol] = mask
    universe_base, universe_alternatives, universe_contexts = _make_events(
        frames,
        universe_masks,
        latency_bars=4,
        horizons=(48, 96),
    )
    extensions = _extension_mix(extension_mix)
    universe_by_symbol = {
        symbol: [row for row in universe_base if str(row["symbol"]) == symbol]
        for symbol in SYMBOLS
    }
    target_counts = {
        symbol: int(sum(1 for row in reference_rows if str(row["symbol"]) == symbol))
        for symbol in SYMBOLS
    }
    rng = np.random.default_rng(20260829)
    values: list[float] = []
    accepted_counts: list[int] = []
    for _ in range(max(100, int(runs))):
        sampled: list[dict[str, Any]] = []
        for symbol in SYMBOLS:
            pool = universe_by_symbol[symbol]
            count = min(target_counts[symbol], len(pool))
            if count:
                picks = rng.choice(len(pool), size=count, replace=False)
                sampled.extend(pool[int(index)] for index in np.asarray(picks).reshape(-1))
        random_policy = _multiscope_rows(sampled, universe_alternatives, universe_contexts, extensions)
        accepted, _ = apply_breaker(random_policy, SPEC)
        values.append(float(sum(float(row.get("net_return_bps", 0.0)) for row in accepted)))
        accepted_counts.append(int(len(accepted)))
    p90 = float(np.percentile(values, 90)) if values else None
    return {
        "status": "PASS" if p90 is not None and float(actual_net_bps) > p90 else "FAIL",
        "actual_net_bps": float(actual_net_bps),
        "p90_random_net_bps": p90,
        "p50_random_net_bps": float(np.percentile(values, 50)) if values else None,
        "random_min_net_bps": float(np.min(values)) if values else None,
        "random_max_net_bps": float(np.max(values)) if values else None,
        "runs": int(max(100, int(runs))),
        "seed": 20260829,
        "sampling": "every-fourth-candle-universe; per-symbol count matched to canonical pre-breaker events",
        "random_accepted_trade_count_p50": float(np.percentile(accepted_counts, 50)) if accepted_counts else None,
    }


def _independent_schedule_parity(
    rows: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Recompute fixed-entry/fixed-close returns without the replay helper."""
    mismatches: list[dict[str, Any]] = []
    independent_total = 0.0
    declared_total = 0.0
    for row in rows:
        symbol = str(row["symbol"])
        frame = frames[symbol]
        entry_index = int(row["entry_index"])
        exit_index = int(row["exit_index"])
        if entry_index < 0 or exit_index >= len(frame) or exit_index < entry_index:
            mismatches.append({"symbol": symbol, "signal_index": row.get("signal_index"), "kind": "index_out_of_bounds"})
            continue
        entry = float(frame.iloc[entry_index]["open"])
        close = float(frame.iloc[exit_index]["close"])
        gross = (close - entry) / entry * 10000.0
        fees = float(row.get("fees_bps", 0.0))
        slippage = float(row.get("slippage_bps", 0.0))
        stress = float(row.get("stress_bps", 0.0))
        independent_net = gross - fees - slippage - stress
        independent_total += independent_net
        declared_total += float(row.get("net_return_bps", 0.0))
        if abs(gross - float(row.get("gross_return_bps", 0.0))) > 1e-8 or abs(independent_net - float(row.get("net_return_bps", 0.0))) > 1e-8:
            mismatches.append({
                "symbol": symbol,
                "signal_index": int(row.get("signal_index", -1)),
                "kind": "return_mismatch",
                "independent_gross_bps": gross,
                "declared_gross_bps": float(row.get("gross_return_bps", 0.0)),
                "independent_net_bps": independent_net,
                "declared_net_bps": float(row.get("net_return_bps", 0.0)),
            })
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "trade_count": int(len(rows)),
        "independent_net_bps": float(independent_total),
        "declared_net_bps": float(declared_total),
        "difference_bps": float(independent_total - declared_total),
        "mismatch_count": int(len(mismatches)),
        "mismatches": mismatches[:20],
        "engine": "independent_fixed_schedule_arithmetic",
        "scope": "same accepted signal/entry/exit indices; no parameter re-optimization",
    }


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, random_runs: int = 1000, extension_mix: str = BEST_MIX) -> dict[str, Any]:
    base_rows, stress_rows = _build_events(combo_path, extension_mix)
    base_rows.sort(key=lambda row: str(row["signal_time"]))
    stress_rows.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base_rows)
    base_accepted, diagnostics = apply_breaker(base_rows, SPEC)
    stress_accepted, stress_diagnostics = apply_breaker(stress_rows, SPEC)
    stats = _stats(base_accepted, end)
    stats["stress"] = _summary(stress_accepted)
    recent = _period(base_accepted, end, 120)
    stats["monte_carlo_recent_120d"] = _monte_carlo(recent, runs=max(100, int(random_runs)), seed=20260829)
    _, combo, masks, frames = _prepare_masks(combo_path)
    independent_parity = {
        "base": _independent_schedule_parity(base_accepted, frames),
        "stress": _independent_schedule_parity(stress_accepted, frames),
    }
    independent_parity["status"] = "PASS" if all(value["status"] == "PASS" for value in independent_parity.values() if isinstance(value, dict)) else "FAIL"
    latency_controls = _latency_controls(
        frames,
        masks,
        extension_mix,
        float(stats["full"]["net_return_bps"]),
        end,
    )
    random_timing = _random_timing_control(
        frames,
        masks,
        extension_mix,
        base_rows,
        float(stats["full"]["net_return_bps"]),
        max(100, int(random_runs)),
    )
    shifted = _shift_controls(frames, masks, extension_mix)
    shifted_failures = {symbol: value["better_or_equal_shifts"] for symbol, value in shifted.items() if value["better_or_equal_shifts"]}
    chronological = _split_stats(base_accepted)
    baseline_chronological = _split_stats(base_rows)
    gates = {
        "contract": "PASS",
        "full_target_60k_70k": "PASS" if 60000.0 <= float(stats["full"]["net_return_bps"]) <= 70000.0 else "FAIL",
        "full_pf": "PASS" if stats["full"].get("profit_factor") is not None and float(stats["full"]["profit_factor"]) >= 1.2 else "FAIL",
        "recent_positive": "PASS" if float(stats["recent_120d"]["net_return_bps"]) > 0 else "FAIL",
        "holdout_positive": "PASS" if float(stats["holdout_219d"]["net_return_bps"]) > 0 else "FAIL",
        "stress_positive": "PASS" if float(stats["stress"]["net_return_bps"]) > 0 else "FAIL",
        "walk_forward_recent": stats["walk_forward_recent_120d"],
        "monte_carlo_recent": stats["monte_carlo_recent_120d"],
        "shifted": "PASS" if not shifted_failures else "FAIL",
        "latency": latency_controls["status"],
        "random_timing": random_timing["status"],
        "independent_engine_parity": independent_parity["status"],
    }
    failures = [key for key, value in gates.items() if value == "FAIL" or (isinstance(value, dict) and value.get("status") == "FAIL")]
    report = {
        "schema_version": "long_50k_combo_circuit_breaker_validation_v1",
        "report": "LONG_50K_COMBO_CIRCUIT_BREAKER_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {
            "baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"),
            "combo_hash": combo.get("report_hash"),
            "extension_mix": extension_mix,
        },
        "risk_overlay": {"name": SPEC.name, "scope": SPEC.scope, "loss_streak": SPEC.loss_streak, "cooldown_hours": SPEC.cooldown_hours, "outcome_availability": "exit_time"},
        "full": stats["full"],
        "recent_120d": stats["recent_120d"],
        "holdout_219d": stats["holdout_219d"],
        "stress": stats["stress"],
        "walk_forward_recent_120d": stats["walk_forward_recent_120d"],
        "monte_carlo_recent_120d": stats["monte_carlo_recent_120d"],
        "chronological_splits": {"candidate": chronological, "unfiltered_fixed_mix": baseline_chronological},
        "diagnostics": diagnostics,
        "stress_diagnostics": stress_diagnostics,
        "shifted_controls": shifted,
        "shifted_failures": shifted_failures,
        "latency_controls": latency_controls,
        "random_timing_control": random_timing,
        "independent_engine_parity": independent_parity,
        "gates": gates,
        "hard_failures": failures,
        "status": "RESEARCH_MORE" if failures else "VALIDATION_PASS_RESEARCH_ONLY",
        "interpretation": "The selected breaker is a causal loss-cluster overlay on a frozen exploratory alpha mix. It is not a quality pass, does not repair shifted controls, and cannot be promoted without independent engine parity and fresh forward evidence.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--extension-mix", default=BEST_MIX)
    args = parser.parse_args()
    result = run(combo_path=Path(args.combo), save_path=Path(args.save), random_runs=max(100, int(args.random_runs)), extension_mix=str(args.extension_mix))
    for key in ("full", "recent_120d", "holdout_219d", "stress", "walk_forward_recent_120d", "monte_carlo_recent_120d", "gates", "hard_failures"):
        print(key.upper(), result[key])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
