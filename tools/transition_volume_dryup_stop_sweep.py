# -*- coding: utf-8 -*-
"""Research-only stop sweep for the standalone Transition LONG mechanism.

The signal set is deliberately frozen to the screen's first-hit-per-episode
policy.  Only the exit spec changes, so any difference is attributable to
protection rather than to a different signal sample.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.research_experiment import (
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)
from tools import transition_episode_long_search as base
from tools.transition_long_independent_mechanism_screen_v3 import _families, _positions, _prepare


MECHANISM = "volume_dryup_reaccel"


def _signals(frames: dict[str, pd.DataFrame], window: int, scope_days: int):
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    out: dict[str, pd.Series] = {}
    prepared: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        pf = _prepare(frame.copy())
        raw = _families()[MECHANISM][1](pf).fillna(False).astype(bool)
        raw &= pf.attrs["_contract_regime_table"]["regime_id"].reindex(pf.index).eq("TRANSITION")
        positions = _positions(pf, raw, int(window), start, end)
        selected = pd.Series(False, index=pf.index)
        if positions:
            selected.iloc[positions] = True
        out[symbol] = selected
        prepared[symbol] = pf
    return prepared, out, start, end


def _spec(profile: ExecutionProfile, exit_spec: ExitSpec, scope_days: int, random_runs: int) -> ExperimentSpec:
    return ExperimentSpec(
        experiment_id=f"transition_volume_dryup_stop_{exit_spec.name}",
        candidate_id="TRANSITION_V3_VOLUME_DRYUP_REACCEL",
        candidate_version="v3-stop-sweep",
        sleeve="transition_long_research",
        side="LONG",
        timeframe="1h",
        regime_id="TRANSITION",
        symbols=base.SYMBOLS,
        execution_profile=profile,
        exit_spec=exit_spec,
        data_snapshot_id=canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in profile._frames.items()}) if hasattr(profile, "_frames") else "",
        context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in base.SYMBOLS}),
        holdout_days=round(scope_days * 0.30),
        recent_days=120,
        random_runs=max(10, int(random_runs)),
        random_seed=20260902,
        latency_grid=(0, 1, 2, 4),
    )


def run(scope_days: int = 1800, window: int = 36, horizon: int = 432, random_runs: int = 50) -> dict:
    frames = base._load_frames(base.SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    prepared, signals, start, end = _signals(frames, window, scope_days)
    # Attach the exact input snapshot outside the immutable ExecutionProfile.
    snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in prepared.items()})
    variants: list[tuple[str, ExitSpec]] = [("baseline", ExitSpec(f"fixed_{horizon}", int(horizon)))]
    for stop in (400, 500, 650, 700, 850, 1000, 1200, 1500, 2000):
        variants.append((f"hard_{stop}", ExitSpec(f"hard_{stop}", int(horizon), hard_stop_bps=float(stop))))
    # A causal ladder is included as a separate diagnostic, not selected by
    # this script.  It shows whether winners can be protected after genuine
    # favorable excursion without imposing a stop at entry.
    variants.extend(
        [
            ("ladder_700", ExitSpec("ladder_700", int(horizon), hard_stop_bps=700.0, mfe_stop_steps=((300.0, -350.0), (600.0, -100.0), (900.0, 150.0)))),
            ("ladder_1000", ExitSpec("ladder_1000", int(horizon), hard_stop_bps=1000.0, mfe_stop_steps=((300.0, -500.0), (600.0, -150.0), (900.0, 150.0)))),
        ]
    )
    rows_out: list[dict] = []
    reports: dict[str, dict] = {}
    for label, exit_spec in variants:
        profile = ExecutionProfile(
            profile_id=f"transition_v3_{MECHANISM}_w{window}_h{horizon}_{label}_v1",
            timeframe="1h",
            horizon_bars=int(horizon),
            fee_bps_per_side=5.0,
            slippage_bps_per_side=5.0,
            stress_bps=40.0,
            leverage=1.0,
            sizing_mode="fixed_notional",
            required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        )
        spec = ExperimentSpec(
            experiment_id=f"transition_volume_dryup_stop_{label}",
            candidate_id="TRANSITION_V3_VOLUME_DRYUP_REACCEL",
            candidate_version="v3-stop-sweep",
            sleeve="transition_long_research",
            side="LONG",
            timeframe="1h",
            regime_id="TRANSITION",
            symbols=base.SYMBOLS,
            execution_profile=profile,
            exit_spec=exit_spec,
            data_snapshot_id=snapshot,
            context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in base.SYMBOLS}),
            holdout_days=round(scope_days * 0.30),
            recent_days=120,
            random_runs=max(10, int(random_runs)),
            random_seed=20260902,
            latency_grid=(0, 1, 2, 4),
        )
        result = evaluate_experiment(prepared, signals, spec)
        result["stop_variant"] = label
        reports[label] = result
        pooled = result.get("pooled", {})
        full = pooled.get("full", {})
        recent = pooled.get("recent_120d", {})
        hold = pooled.get("holdout", {})
        stress = pooled.get("stress", {})
        rows_out.append({
            "variant": label,
            "stop_spec": exit_spec.to_dict(),
            "trades": full.get("trade_count"),
            "net_bps": full.get("net_return_bps"),
            "gross_bps": full.get("gross_return_bps"),
            "pf": full.get("pf"),
            "max_dd_bps": full.get("max_dd_bps"),
            "recent_120d_bps": recent.get("net_return_bps"),
            "holdout_bps": hold.get("net_return_bps"),
            "stress_bps": stress.get("net_return_bps"),
            "gates": result.get("gates"),
        })
    return {
        "schema_version": "transition_volume_dryup_stop_sweep_v1",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "mechanism": MECHANISM,
        "scope": {"scope_days": scope_days, "window_bars": window, "horizon_bars": horizon, "start": start.isoformat(), "end": end.isoformat()},
        "policy": "same frozen signal set; only causal exit specification varies",
        "rows": rows_out,
        "reports": reports,
        "report_hash": canonical_hash(rows_out),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scope-days", type=int, default=1800)
    p.add_argument("--window", type=int, default=36)
    p.add_argument("--horizon", type=int, default=432)
    p.add_argument("--random-runs", type=int, default=50)
    p.add_argument("--save", default="analysis/reports/transition_volume_dryup_stop_sweep_1800d_20260902.json")
    a = p.parse_args()
    report = run(max(180, a.scope_days), max(1, a.window), max(24, a.horizon), max(10, a.random_runs))
    path = save_report(report, a.save)
    print(f"Saved: {path}")
    for row in report["rows"]:
        print(row["variant"], "tr", row["trades"], "net", round(row["net_bps"] or 0), "pf", round(row["pf"], 3) if row["pf"] is not None else None, "dd", round(row["max_dd_bps"] or 0), "hold", round(row["holdout_bps"] or 0), "recent", round(row["recent_120d_bps"] or 0), "stress", round(row["stress_bps"] or 0))


if __name__ == "__main__":
    main()
