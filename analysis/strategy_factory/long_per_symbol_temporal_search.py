# -*- coding: utf-8 -*-
"""Research-only per-symbol temporal rule search.

The common rule search can hide a useful edge when BTC, ETH and SOL have
different continuation clocks.  This screen first ranks closed-candle rules
per symbol on development+validation data, then exact-replays the best
combination with the canonical execution contract.  It never writes a
strategy candidate or shadow bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS,
    REGIME,
    SYMBOLS,
    _candidate_configs,
    _feature_arrays,
    _mask_array,
    _mask_from_config,
    _profile,
    _scope_frames,
)
from analysis.strategy_factory.long_broad_temporal_search import (  # noqa: E402
    _approx_non_overlapping,
    _rules,
)
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


REPORT_VERSION = "long_per_symbol_temporal_search_v1"


def _top_base_configs() -> list[dict[str, Any]]:
    """Use causal bases that survived a prior screen plus the known baseline."""
    configs = _candidate_configs()
    wanted = []
    for range_floor in (0.50, 0.55):
        for slope_floor in (-0.005, 0.0):
            for flow_floor in (-0.02, 0.0):
                wanted.append({
                    "range_floor": range_floor,
                    "ret_floor": 0.0,
                    "ema_gate": True,
                    "slope_floor": slope_floor,
                    "flow_floor": flow_floor,
                    "rvol_floor": 1.0,
                    "peer_floor": 0.0,
                    "candle": "mild_upper_failure",
                    "vol": "expansion",
                    "context": "none",
                    "family": "relaxed_structure_vol",
                })
    # The base-only screen is deliberately a separate artifact: it lets this
    # search test coin-specific mechanism families without selecting on the
    # final test segment.  Keep a small fallback so the module remains
    # reproducible if that optional report is absent.
    path = ROOT / "analysis" / "reports" / "long_per_symbol_base_screen_730d_20260828.json"
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            for rows in doc.get("ranked", {}).values():
                for row in rows[:40]:
                    cfg = row.get("base_config")
                    if isinstance(cfg, dict):
                        wanted.append(cfg)
        except Exception:
            pass
    unique = {json.dumps(x, sort_keys=True): x for x in wanted}
    return list(unique.values())


def _temporal_rules() -> list[dict[str, Any]]:
    base = _rules()
    out: list[dict[str, Any]] = []
    # The old grid used shift=3 only.  A symbol-specific clock may require a
    # one/two/six/twelve-bar lag, so vary only this causal alignment dimension.
    for rule in base:
        for shift in (0, 1, 2, 3, 6, 12):
            x = dict(rule)
            x["prior_shift"] = shift
            x["name"] = f"{rule['name']}_shift{shift}"
            out.append(x)
    return list({json.dumps(x, sort_keys=True): x for x in out}.values())


def _temporal_arrays(frame: pd.DataFrame, shift: int) -> dict[str, np.ndarray]:
    close = pd.to_numeric(frame["close"], errors="coerce")
    return {
        "return48": close.pct_change(48).to_numpy(dtype=float),
        "return72": close.pct_change(72).to_numpy(dtype=float),
        "return96": close.pct_change(96).to_numpy(dtype=float),
        "prior_range48": pd.to_numeric(frame["range_position48"], errors="coerce").shift(int(shift)).to_numpy(dtype=float),
    }


def _apply_rule(base: np.ndarray, values: dict[str, np.ndarray], rule: dict[str, Any]) -> np.ndarray:
    mask = base.copy()
    for key in ("return48", "return72", "return96"):
        cap = rule.get(f"{key}_max")
        if cap is not None:
            mask &= np.isfinite(values[key]) & (values[key] <= float(cap))
    cap = rule.get("prior_range48_max")
    if cap is not None:
        mask &= np.isfinite(values["prior_range48"]) & (values["prior_range48"] <= float(cap))
    return mask


def _split_score(values: np.ndarray, times: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    valid = np.isfinite(values)
    span = end - start
    d1, d2 = start + span * 0.60, start + span * 0.80
    groups = {
        "development": valid & (times >= start) & (times < d1),
        "validation": valid & (times >= d1) & (times < d2),
        "test": valid & (times >= d2) & (times <= end),
        "full": valid & (times >= start) & (times <= end),
    }
    out: dict[str, Any] = {}
    for name, mask in groups.items():
        x = values[mask]
        pos, neg = float(x[x > 0].sum()) if len(x) else 0.0, float(-x[x < 0].sum()) if len(x) else 0.0
        out[name] = {"trade_count": int(len(x)), "net_return_bps": float(x.sum()) if len(x) else 0.0, "pf": float(pos / neg) if neg else (float("inf") if pos else None)}
    return out


def _exact_combination(frames: dict[str, pd.DataFrame], choices: dict[str, dict[str, Any]], scope_start: pd.Timestamp, snapshot: str, random_runs: int) -> dict[str, Any]:
    signals = {}
    for symbol, choice in choices.items():
        frame = frames[symbol]
        sig = _mask_from_config(frame, choice["base_config"])
        rule = choice["rule"]
        values = _temporal_arrays(frame, int(rule.get("prior_shift", 3)))
        arr = sig.to_numpy(dtype=bool)
        arr = _apply_rule(arr, values, rule)
        s = pd.Series(arr, index=frame.index).astype(bool)
        s.loc[s.index < scope_start] = False
        signals[symbol] = s
    spec = ExperimentSpec(
        experiment_id="long_per_symbol_temporal_exact",
        candidate_id="LONG_PER_SYMBOL_TEMPORAL",
        candidate_version=REPORT_VERSION,
        sleeve="regime_long_research",
        side="LONG",
        timeframe="1h",
        regime_id=REGIME,
        symbols=SYMBOLS,
        execution_profile=_profile(4),
        exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
        data_snapshot_id=snapshot,
        context_snapshot_id=canonical_hash({s: "all_context" for s in SYMBOLS}),
        base_latency_bars=4,
        latency_grid=(0, 1, 2, 4),
        holdout_days=219,
        random_runs=max(10, int(random_runs)),
    )
    result = evaluate_experiment(frames, signals, spec)
    result["mechanism_research"] = {"family": "per_symbol_temporal_rule", "choices": choices, "selection": "development_plus_validation_approx_then_exact", "research_only": True}
    return result


def run(scope_days: int = 730, per_symbol_top: int = 12, combo_top: int = 30, random_runs: int = 30, base_top: int = 12) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    end = pd.Timestamp(scope_end)
    all_bases = _top_base_configs()
    # Restrict each symbol to its own strongest base-only families.  This is
    # materially cheaper than evaluating the union for every coin and avoids
    # letting BTC-only mechanisms consume the ETH/SOL search budget.
    bases_by_symbol: dict[str, list[dict[str, Any]]] = {}
    base_screen_path = ROOT / "analysis" / "reports" / "long_per_symbol_base_screen_730d_20260828.json"
    if base_screen_path.exists():
        try:
            screen_doc = json.loads(base_screen_path.read_text(encoding="utf-8"))
            for symbol in SYMBOLS:
                rows = screen_doc.get("ranked", {}).get(symbol, [])
                selected = [row.get("base_config") for row in rows[:max(1, int(base_top))] if isinstance(row.get("base_config"), dict)]
                bases_by_symbol[symbol] = list({json.dumps(x, sort_keys=True): x for x in selected}.values())
        except Exception:
            bases_by_symbol = {}
    for symbol in SYMBOLS:
        if not bases_by_symbol.get(symbol):
            bases_by_symbol[symbol] = all_bases
    rules = _temporal_rules()
    ranked: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        frame = frames[symbol]
        arrays = _feature_arrays(frame)
        times = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
        closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
        candidates: list[dict[str, Any]] = []
        for base in bases_by_symbol[symbol]:
            base_mask = _mask_array(arrays, base)
            for rule in rules:
                values = _temporal_arrays(frame, int(rule.get("prior_shift", 3)))
                mask = _apply_rule(base_mask, values, rule)
                returns = _approx_non_overlapping(mask, closes, opens)
                split = _split_score(returns, times, pd.Timestamp(scope_start), end)
                if split["development"]["trade_count"] >= 12 and split["validation"]["trade_count"] >= 5:
                    candidates.append({"symbol": symbol, "base_config": base, "rule": rule, "screen": split, "selection_score": split["development"]["net_return_bps"] + split["validation"]["net_return_bps"]})
        candidates.sort(key=lambda x: (x["selection_score"], x["screen"]["validation"]["net_return_bps"]), reverse=True)
        ranked[symbol] = candidates[:max(1, int(per_symbol_top))]
    combinations = []
    for combo in product(*(ranked[s] for s in SYMBOLS)):
        choices = {x["symbol"]: x for x in combo}
        screen = {s: choices[s]["screen"] for s in SYMBOLS}
        score = sum(screen[s]["development"]["net_return_bps"] + screen[s]["validation"]["net_return_bps"] for s in SYMBOLS)
        combinations.append({"choices": choices, "screen": screen, "selection_score": score})
    combinations.sort(key=lambda x: x["selection_score"], reverse=True)
    snapshot = canonical_hash({s: str(frames[s].index.max()) for s in SYMBOLS})
    exact = []
    for item in combinations[:max(1, int(combo_top))]:
        result = _exact_combination(frames, item["choices"], scope_start, snapshot, random_runs)
        exact.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "LONG_PER_SYMBOL_TEMPORAL_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "chronological_split": {"development": 0.60, "validation": 0.20, "test": 0.20}},
        "search": {"base_count": {s: len(bases_by_symbol[s]) for s in SYMBOLS}, "rule_count": len(rules), "per_symbol_candidates": {s: ranked[s] for s in SYMBOLS}, "combination_count": len(combinations), "combination_screen_top": combinations[:combo_top]},
        "results": exact,
        "report_hash": canonical_hash({"scope_end": scope_end.isoformat(), "ranked": ranked, "exact": exact}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--per-symbol-top", type=int, default=12)
    parser.add_argument("--combo-top", type=int, default=30)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--base-top", type=int, default=12)
    parser.add_argument("--save", default="analysis/reports/long_per_symbol_temporal_search_730d_20260828.json")
    args = parser.parse_args()
    report = run(args.scope_days, args.per_symbol_top, args.combo_top, args.random_runs, args.base_top)
    save_report(report, args.save)
    for rank, result in enumerate(sorted(report["results"], key=lambda x: x["pooled"]["full"]["net_return_bps"], reverse=True), 1):
        m, f = result["mechanism_research"], result["pooled"]["full"]
        print(f"rank={rank} net={f['net_return_bps']:.1f} pf={f['pf'] or 0:.3f} dd={f['max_dd_bps']:.1f} n={f['trade_count']} hard={result['hard_failures']} choices={m['choices']}")
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
