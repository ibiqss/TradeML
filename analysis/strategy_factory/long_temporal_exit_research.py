# -*- coding: utf-8 -*-
"""Exit/risk research on the strongest causal temporal LONG candidate.

Entry predicates are frozen from the temporal expansion report.  Only
executable, causal exits are varied and every result is replayed through the
same canonical contract.  This report never modifies a candidate registry or
creates a shadow bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_temporal_context_research import (  # noqa: E402
    BASE_CONFIG,
    REPORT_VERSION as ENTRY_REPORT_VERSION,
    SYMBOLS,
    HORIZON_BARS,
    _profile,
    _temporal_mask,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import _mask_from_config  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


REPORT_VERSION = "long_temporal_exit_research_v1"
ENTRY_REPORT = ROOT / "analysis" / "reports" / "long_temporal_expansion_research_730d_20260828.json"


def _entry_config() -> tuple[dict[str, Any], dict[str, Any], str]:
    if ENTRY_REPORT.exists():
        report = json.loads(ENTRY_REPORT.read_text(encoding="utf-8"))
        if report.get("results"):
            m = report["results"][0]["mechanism_research"]
            return m["base_config"], m["rule"], report.get("report_hash", "")
    # Reproducible fallback if a report is moved; this is the exact strongest
    # configuration printed by the temporal research run.
    return BASE_CONFIG, {"name": "r48_0.05_r72_0.05_r96_0.06_rng_0.90", "return24_max": None, "return48_max": 0.05, "return72_max": 0.05, "return96_max": 0.06, "prior_range48_max": 0.90, "prior_shift": 3}, "fallback"


def _exit_grid() -> list[ExitSpec]:
    return [
        ExitSpec("fixed_48_baseline", HORIZON_BARS),
        ExitSpec("hard_sl_300", HORIZON_BARS, hard_stop_bps=300.0),
        ExitSpec("hard_sl_500", HORIZON_BARS, hard_stop_bps=500.0),
        ExitSpec("hard_sl_700", HORIZON_BARS, hard_stop_bps=700.0),
        ExitSpec("hard_sl_900", HORIZON_BARS, hard_stop_bps=900.0),
        ExitSpec("hard_sl_700_ladder", HORIZON_BARS, hard_stop_bps=700.0, mfe_stop_steps=((200.0, -300.0), (300.0, -100.0), (400.0, 50.0), (600.0, 150.0))),
        ExitSpec("hard_sl_700_ladder_stale8", HORIZON_BARS, hard_stop_bps=700.0, mfe_stop_steps=((200.0, -300.0), (300.0, -100.0), (400.0, 50.0), (600.0, 150.0)), stale_high_tighten_bars=8),
        ExitSpec("hard_sl_700_ladder_age12", HORIZON_BARS, hard_stop_bps=700.0, mfe_stop_steps=((200.0, -300.0), (300.0, -100.0), (400.0, 50.0), (600.0, 150.0)), mfe_step_max_trigger_age_bars=12),
        ExitSpec("hard_sl_700_be150", HORIZON_BARS, hard_stop_bps=700.0, break_even_trigger_bps=150.0),
        ExitSpec("hard_sl_700_lock200", HORIZON_BARS, hard_stop_bps=700.0, profit_lock_trigger_bps=300.0, profit_lock_bps=100.0),
    ]


def run(*, scope_days: int = 730, random_runs: int = 50) -> dict[str, Any]:
    config, rule, entry_hash = _entry_config()
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(x.index.max() for x in frames.values()); scope_start = scope_end - pd.Timedelta(days=scope_days)
    # Use the same scope regime semantics as the entry report.
    from analysis.strategy_factory.long_alpha_mechanism_grid_research import _scope_frames, REGIME
    _scope_frames(frames, scope_start)
    snapshot = canonical_hash({s: str(frames[s].index.max()) for s in SYMBOLS})
    results: list[dict[str, Any]] = []
    for idx, exit_spec in enumerate(_exit_grid(), 1):
        signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            sig = _temporal_mask(frame, _mask_from_config(frame, config), rule)
            sig.loc[sig.index < scope_start] = False; signals[symbol] = sig
        latency = 4
        spec = ExperimentSpec(
            experiment_id=f"long_temporal_exit_{idx:02d}_{scope_days}d", candidate_id="LONG_TEMPORAL_EXIT", candidate_version=REPORT_VERSION,
            sleeve="regime_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS,
            execution_profile=_profile(latency), exit_spec=exit_spec, data_snapshot_id=snapshot,
            context_snapshot_id=canonical_hash({s: "all_context" for s in SYMBOLS}), base_latency_bars=latency,
            latency_grid=(0, 1, 2, 4), holdout_days=max(1, round(scope_days * .30)), random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": "temporal_entry_exit_grid", "entry_base_config": config, "entry_rule": rule, "entry_report_hash": entry_hash, "exit_spec": exit_spec.to_dict(), "exit_grid_index": idx, "research_only": True}
        results.append(result)
    return {"schema_version": REPORT_VERSION, "report": "LONG_TEMPORAL_EXIT_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat()}, "execution_contract": {"horizon_bars": HORIZON_BARS, "entry_latency_bars": 4, "raw_alpha_is_unlevered": True, "same_entry_for_all_exits": True, "no_future_path_features_in_entry": True}, "results": results, "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--random-runs", type=int, default=50); p.add_argument("--save", default="analysis/reports/long_temporal_exit_research_730d_20260828.json"); a = p.parse_args()
    report = run(scope_days=max(180, a.scope_days), random_runs=max(10, a.random_runs)); save_report(report, a.save)
    for r in report["results"]:
        f, h, st = r["pooled"]["full"], r["pooled"]["holdout"], r["pooled"]["stress"]; print(f"{r['mechanism_research']['exit_spec']['name']} n={f['trade_count']} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} recent={r['pooled']['recent_120d']['net_return_bps']:.1f} hold={h['net_return_bps']:.1f} stress={st['net_return_bps']:.1f} status={r['status']} hard={r['hard_failures']}")
    print(f"Saved: {a.save}")


if __name__ == "__main__":
    main()
