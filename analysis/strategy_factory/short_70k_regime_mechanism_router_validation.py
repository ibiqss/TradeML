# -*- coding: utf-8 -*-
"""Canonical-control validation for a train-selected regime router.

The router itself is exploratory selection.  This adapter replays the chosen
family/horizon for each symbol through the shared contract evaluator so the
same closed-candle entry, costs, stress, latency, random-timing, Monte Carlo
and walk-forward controls are visible before any promotion discussion.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_regime_mechanism_router import (  # noqa: E402
    _merge_frames,
)
from analysis.strategy_factory.short_70k_wide_breadth_screen import (  # noqa: E402
    _families as _breadth_families,
)
from analysis.strategy_factory.short_70k_sideways_context_router import (  # noqa: E402
    _gate_mask,
)
from analysis.strategy_factory.short_70k_wide_universe_contract_search import (  # noqa: E402
    _families as _wide_families,
)


def _signal_for(frame: pd.DataFrame, breadth_frame: pd.DataFrame, source: str, family: str) -> pd.Series:
    if source == "wide_ohlcv_oi":
        for item in _wide_families():
            if item.name == family:
                return item.signal(frame).fillna(False).astype(bool)
    if source == "breadth_relative_strength":
        families = _breadth_families(breadth_frame)
        if family in families:
            return families[family].fillna(False).astype(bool)
    raise KeyError(f"unknown selected family: {source}:{family}")


def _profile(horizon: int, symbol: str) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_router_validation_{symbol.lower()}_h{int(horizon)}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "oi"),
        entry_latency_bars=0,
    )


def _validate_symbol(
    symbol: str,
    frame: pd.DataFrame,
    breadth_frame: pd.DataFrame,
    selected: list[dict[str, Any]],
    regime: str,
    scope_days: int,
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
    gate: str = "all",
) -> list[dict[str, Any]]:
    # The router's k=1 artifact has one selected pair per symbol.  If a future
    # k>1 artifact is supplied, validate each pair independently rather than
    # silently pretending different horizons share one execution contract.
    outputs: list[dict[str, Any]] = []
    regime_table = classify_regimes(frame, timeframe="1h")
    frame.attrs["_contract_regime_table"] = regime_table
    for choice in selected:
        family = str(choice["family"])
        # The wide-regime router predates the combined router and omits an
        # explicit source/horizon_1h field.  Treat its selections as the wide
        # OHLCV+OI family without changing the underlying signal.
        source = str(choice.get("source", "wide_ohlcv_oi"))
        horizon = int(choice.get("horizon_1h", choice.get("horizon_bars")))
        signal = _signal_for(frame, breadth_frame, source, family)
        if gate != "all":
            signal = signal & _gate_mask(gate, frame, breadth_frame, frame["close"].pct_change(24)).fillna(False)
        # The evaluator receives the complete warm-up frame.  Apply the
        # router's declared scope explicitly so historical warm-up signals do
        # not inflate validation beyond the selection window.
        signal = signal & (frame.index >= scope_start) & (frame.index < scope_end)
        profile = _profile(horizon, symbol)
        spec = ExperimentSpec(
            experiment_id=f"short_70k_router_validation_{symbol.lower()}_{source}_{family}_h{horizon}",
            candidate_id="SHORT_70K_REGIME_MECHANISM_ROUTER",
            candidate_version="short_70k_regime_mechanism_router_v1",
            sleeve="regime_short_research",
            side="SHORT",
            timeframe="1h",
            regime_id=regime,
            symbols=(symbol,),
            execution_profile=profile,
            exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
            data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()}}),
            context_snapshot_id=canonical_hash({symbol: {"source": "historical_metrics_5m_resampled", "features": source}}),
            recent_days=120,
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=250,
            random_seed=20260901,
            base_latency_bars=0,
            latency_grid=(0, 1, 2, 4),
        )
        result = evaluate_experiment({symbol: frame}, {symbol: signal}, spec)
        compact = dict(result)
        # Keep the canonical trade rows out of the persisted per-symbol
        # payload, but pass them to the caller for an exact global-window
        # aggregation.  The evaluator's per-symbol ``recent``/``holdout``
        # anchors on that symbol's last signal; the router contract instead
        # needs one shared lockbox boundary across all symbols.
        compact["_trades_for_aggregation"] = result.get("trades") or []
        compact.pop("trades", None)
        per_symbol = compact.get("per_symbol")
        if isinstance(per_symbol, dict):
            compact["per_symbol"] = {key: {k: v for k, v in value.items() if k != "trades"} for key, value in per_symbol.items() if isinstance(value, dict)}
        compact["selection"] = choice
        outputs.append(compact)
    return outputs


def run(*, router_report: str, scope_days: int = 730) -> dict[str, Any]:
    router_path = Path(router_report)
    router = json.loads(router_path.read_text(encoding="utf-8"))
    router_scope = router.get("scope") or {}
    regimes = router_scope.get("regimes") or []
    regime = str(router_scope.get("regime") or (regimes[0] if len(regimes) == 1 else "SIDEWAYS_LOWVOL")).upper()
    scope_start = pd.Timestamp(router_scope.get("scope_start"))
    scope_end = pd.Timestamp(router_scope.get("scope_end"))
    wide, breadth = _merge_frames()
    validations: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    selected_by_symbol = router.get("selected_by_symbol") or {}
    # The earlier wide-regime screen nests the same selections under
    # results_by_regime[REGIME].  Normalise that legacy shape here so its
    # canonical replay is comparable to the combined router.
    if not selected_by_symbol:
        selected_by_symbol = ((router.get("results_by_regime") or {}).get(regime) or {}).get("selected_by_symbol") or {}
    gate = str(router.get("gate") or "all")
    if not selected_by_symbol:
        gate_block = (router.get("results_by_gate") or {}).get(gate) or {}
        selected_by_symbol = gate_block.get("selected_by_symbol") or {}
    for symbol, frame in wide.items():
        selected = (selected_by_symbol.get(symbol) or {}).get("selected") or []
        if isinstance(selected, dict):
            selected = [selected]
        if not selected:
            validations[symbol] = []
            continue
        rows = _validate_symbol(symbol, frame, breadth[symbol], selected, regime, scope_days, scope_start, scope_end, gate)
        validations[symbol] = rows
        for row in rows:
            all_rows.extend(row.pop("_trades_for_aggregation", []) or [])
    # Rebuild the pooled windows from the actual canonical trade rows using a
    # single global boundary.  This avoids treating a quiet symbol's last
    # signal as the end of the experiment and accidentally shifting its
    # holdout window into a different regime.
    all_rows.sort(key=lambda row: str(row.get("signal_time", "")))
    global_end = scope_end
    recent_start = global_end - pd.Timedelta(days=120)
    holdout_marker = router_scope.get("calibration_end") or router_scope.get("train_end")
    holdout_start = pd.Timestamp(holdout_marker) if holdout_marker else global_end - pd.Timedelta(days=max(1, int(round(scope_days * 0.30))))
    full_rows = all_rows
    recent_rows = [row for row in all_rows if recent_start <= pd.Timestamp(row["signal_time"]) < global_end]
    holdout_rows = [row for row in all_rows if holdout_start <= pd.Timestamp(row["signal_time"]) < global_end]
    pooled_summary: dict[str, Any] = {
        "full": summarize_rows(full_rows),
        "recent_120d": summarize_rows(recent_rows),
        "holdout": summarize_rows(holdout_rows),
    }
    # Stress summaries are already produced by the canonical evaluator for
    # each selected symbol.  Keep them aggregated separately; they are not
    # mixed into the base trade rows.
    stress_summaries = [
        (item.get("pooled") or {}).get("stress")
        for rows in validations.values()
        for item in rows
        if isinstance((item.get("pooled") or {}).get("stress"), dict)
    ]
    if stress_summaries:
        pooled_summary["stress"] = {
            "trade_count": sum(int(item.get("trade_count", item.get("trades", 0)) or 0) for item in stress_summaries),
            "net_return_bps": sum(float(item.get("net_return_bps", item.get("net_bps", 0.0)) or 0.0) for item in stress_summaries),
        }
    gate_statuses = []
    for rows in validations.values():
        for item in rows:
            gates = item.get("gates") or {}
            gate_statuses.extend(str(value.get("status")) for value in gates.values() if isinstance(value, dict) and value.get("status"))
    failed = sum(1 for status in gate_statuses if status == "FAIL")
    return {
        "schema_version": "short_70k_regime_mechanism_router_validation_v1",
        "report": "SHORT_70K_REGIME_MECHANISM_ROUTER_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "router_report": str(router_path),
        "scope": {"regime": regime, "scope_days": int(scope_days), "control_engine": "contract_native_replay_v1"},
        "pooled": pooled_summary,
        "validation_status": "RESEARCH_MORE" if failed else "CONTROL_REVIEW_REQUIRED",
        "failed_gate_count": failed,
        "per_symbol": validations,
        "notes": [
            "Router selection is train-only; this validation does not re-select parameters.",
            "Each symbol/family/horizon is validated independently so different horizons cannot be hidden under one profile.",
            "An exploratory router is not shadow-ready or live-eligible without a follow-up immutable bundle and safety review.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-report", default="analysis/reports/short_70k_regime_mechanism_router_sideways_k1_1h_730d_20260901.json")
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/short_70k_regime_mechanism_router_validation_sideways_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(router_report=args.router_report, scope_days=max(60, int(args.scope_days)))
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {target}")
    print("regime", report["scope"]["regime"], "pooled", report["pooled"], "status", report["validation_status"], "failed_gates", report["failed_gate_count"])


if __name__ == "__main__":
    main()
