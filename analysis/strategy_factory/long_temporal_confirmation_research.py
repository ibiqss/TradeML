# -*- coding: utf-8 -*-
"""Confirmation-gate research for the causal temporal LONG entry.

This study keeps the temporal entry rule fixed and tests whether the recent
loss cluster is distinguishable at signal time by candle close location,
open-interest direction and funding state.  All predicates are from closed
bars.  Exact canonical replay is used for every variant; no registry or
shadow bundle is touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS, REGIME, SYMBOLS, _mask_from_config, _profile, _scope_frames,
)
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec, ExitSpec, evaluate_experiment, save_report,
)


REPORT_VERSION = "long_temporal_confirmation_research_v1"
BASE_CONFIG = {"range_floor": 0.55, "ret_floor": 0.0, "ema_gate": True, "slope_floor": 0.0, "flow_floor": 0.0, "rvol_floor": 1.0, "peer_floor": 0.0, "candle": "mild_upper_failure", "vol": "expansion", "context": "none", "family": "relaxed_structure_vol"}


def _rules() -> list[dict]:
    out = []
    for rng_name, rng in (("range90", .90), ("range80", .80)):
        base = {"name": f"{rng_name}_none", "temporal": {"return48_max": .05, "return72_max": .05, "return96_max": .06, "prior_range48_max": rng, "prior_shift": 3}, "gates": []}; out.append(base)
        for name, gates in (("loc45", ["loc45"]), ("loc50", ["loc50"]), ("loc55", ["loc55"]), ("oi6pos", ["oi6pos"]), ("oi24pos", ["oi24pos"]), ("fundpos", ["fundpos"]), ("loc45_oi6pos", ["loc45", "oi6pos"]), ("loc45_oi24pos", ["loc45", "oi24pos"]), ("loc50_oi6pos", ["loc50", "oi6pos"]), ("loc45_oi6_oi24", ["loc45", "oi6pos", "oi24pos"]), ("loc50_fundpos", ["loc50", "fundpos"])):
            out.append({"name": f"{rng_name}_{name}", "temporal": dict(base["temporal"]), "gates": gates})
    return out


def _confirm_mask(frame: pd.DataFrame, signal: pd.Series, gates: list[str]) -> pd.Series:
    out = signal.copy().astype(bool)
    if "loc45" in gates: out &= pd.to_numeric(frame["close_location"], errors="coerce") >= .45
    if "loc50" in gates: out &= pd.to_numeric(frame["close_location"], errors="coerce") >= .50
    if "loc55" in gates: out &= pd.to_numeric(frame["close_location"], errors="coerce") >= .55
    if "oi6pos" in gates: out &= pd.to_numeric(frame["oi_pct_6"], errors="coerce") >= 0.0
    if "oi24pos" in gates: out &= pd.to_numeric(frame["oi_pct_24"], errors="coerce") >= 0.0
    if "fundpos" in gates: out &= pd.to_numeric(frame["funding_z_48"], errors="coerce") >= 0.0
    return out.fillna(False).astype(bool)


def run(*, scope_days: int = 730, random_runs: int = 40) -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(x.index.max() for x in frames.values()); scope_start = scope_end - pd.Timedelta(days=scope_days); _scope_frames(frames, scope_start); snapshot = canonical_hash({s: str(frames[s].index.max()) for s in SYMBOLS})
    results = []
    for idx, rule in enumerate(_rules(), 1):
        signals = {}
        for symbol, frame in frames.items():
            sig = _temporal_mask(frame, _mask_from_config(frame, BASE_CONFIG), rule["temporal"]); sig = _confirm_mask(frame, sig, rule["gates"]); sig.loc[sig.index < scope_start] = False; signals[symbol] = sig
        spec = ExperimentSpec(experiment_id=f"long_temporal_confirmation_{idx:02d}_{scope_days}d", candidate_id="LONG_TEMPORAL_CONFIRMATION", candidate_version=REPORT_VERSION, sleeve="regime_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(4), exit_spec=ExitSpec("fixed_48", HORIZON_BARS), data_snapshot_id=snapshot, context_snapshot_id=canonical_hash({s: "all_context" for s in SYMBOLS}), base_latency_bars=4, latency_grid=(0, 1, 2, 4), holdout_days=max(1, round(scope_days * .30)), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "temporal_entry_confirmation", "base_config": BASE_CONFIG, "rule": rule, "research_only": True}; results.append(result)
    return {"schema_version": REPORT_VERSION, "report": "LONG_TEMPORAL_CONFIRMATION_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat()}, "execution_contract": {"horizon_bars": HORIZON_BARS, "entry_latency_bars": 4, "base_and_stress_separate": True, "raw_alpha_is_unlevered": True, "no_future_path_features": True}, "results": results, "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--random-runs", type=int, default=40); p.add_argument("--save", default="analysis/reports/long_temporal_confirmation_research_730d_20260828.json"); a = p.parse_args(); report = run(scope_days=max(180, a.scope_days), random_runs=max(10, a.random_runs)); save_report(report, a.save)
    for r in report["results"]:
        m, f = r["mechanism_research"], r["pooled"]["full"]; print(f"{m['rule']['name']} n={f['trade_count']} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} recent={r['pooled']['recent_120d']['net_return_bps']:.1f} hold={r['pooled']['holdout']['net_return_bps']:.1f} stress={r['pooled']['stress']['net_return_bps']:.1f} wf={r['walk_forward']['positive_windows']}/6 mc={r['monte_carlo']['p05_final_bps']:.1f} status={r['status']} hard={r['hard_failures']}")
    print(f"Saved: {a.save}")


if __name__ == "__main__": main()
