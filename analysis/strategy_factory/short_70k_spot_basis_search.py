# -*- coding: utf-8 -*-
"""Bounded SHORT search using the full-history spot/perpetual basis layer.

The futures impulse core is frozen.  This lab asks whether a causal
spot-versus-perpetual state adds information that is not already in OHLCV,
flow, OI and funding: a premium/discount, a basis rollover, or a
spot/perpetual return divergence.  Spot archives cover the target 730-day
window (2024-08 through 2026-08), so the result is comparable with the other
730-day SHORT studies.  It is research-only and cannot create candidates,
bundles or runtime state.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZONS = (48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _join_spot(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach closed-hour spot observations and derived basis features."""

    root = Path("data/spot_historical")
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        path = root / f"{symbol}USDT_1h.parquet"
        if not path.exists():
            raise FileNotFoundError(f"spot archive missing: {path}")
        spot = pd.read_parquet(path)
        timestamp_column = "timestamp" if "timestamp" in spot.columns else "create_time"
        spot[timestamp_column] = pd.to_datetime(spot[timestamp_column], utc=True)
        spot = spot.set_index(timestamp_column).sort_index()
        spot_close = pd.to_numeric(spot["close"], errors="coerce").rename("spot_close")
        spot_volume = pd.to_numeric(spot.get("quote_volume"), errors="coerce")
        spot_taker = pd.to_numeric(spot.get("taker_buy_quote_volume"), errors="coerce")
        value = frame.join(spot_close, how="left")
        if spot_volume is not None and spot_taker is not None:
            value["spot_taker_buy_ratio"] = (spot_taker / spot_volume.replace(0.0, np.nan)).reindex(value.index)
        else:
            value["spot_taker_buy_ratio"] = np.nan
        value["basis_bps"] = ((value["close"] / value["spot_close"]) - 1.0) * 10000.0
        value["basis_change6"] = value["basis_bps"].diff(6)
        value["basis_change24"] = value["basis_bps"].diff(24)
        basis_mean = value["basis_bps"].shift(1).rolling(240, min_periods=120).mean()
        basis_std = value["basis_bps"].shift(1).rolling(240, min_periods=120).std()
        value["basis_z240"] = (value["basis_bps"] - basis_mean) / basis_std.replace(0.0, np.nan)
        value["spot_return24"] = value["spot_close"].pct_change(24)
        value["futures_return24"] = value["close"].pct_change(24)
        value["spot_basis_ready"] = value[["spot_close", "basis_bps"]].notna().all(axis=1)

        # Joins drop DataFrame.attrs.  Restore the frozen regime partition and
        # source lineage so adding spot context cannot silently rescore the
        # pre-scope or relabel the canonical SIDEWAYS_LOWVOL universe.
        regime_table = frame.attrs.get("_contract_regime_table")
        if isinstance(regime_table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = regime_table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        value.attrs["spot_source"] = str(path)
        out[symbol] = value
    return out


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    # Use the last hour with a spot observation as the as-of boundary.  This
    # prevents the final futures-only hours from entering a spot-context run.
    end = min(frame["spot_close"].dropna().index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < start, "regime_id"] = "OUT_OF_SCOPE"
            scoped.loc[scoped.index > end, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, end


def _impulse(f: pd.DataFrame) -> pd.Series:
    return (
        (f["range_position48"] <= 0.40)
        & (f["return24"] <= 0.00)
        & (f["close"] < f["ema24"])
        & (f["flow_delta"] <= -0.05)
        & (f["rvol20"] >= 1.20)
        & (f["compression_ratio96"] <= 1.00)
        & (f["efficiency_96"] >= 0.08)
        & (f["shock_ratio"] >= 1.00)
        & (f["atr_rank_240"] <= 0.65)
        & (f["peer_basket_return_24"] <= 0.0)
        & f["spot_basis_ready"]
    )


def _families() -> tuple[Hypothesis, ...]:
    return (
        Hypothesis("impulse_basis_premium", "Downside impulse while perpetual futures trade at a positive premium to spot (crowded long inventory).", lambda f: _impulse(f) & (f["basis_bps"] >= 5.0)),
        Hypothesis("impulse_basis_rising", "Downside impulse with a six-hour expansion in the futures premium.", lambda f: _impulse(f) & (f["basis_change6"] >= 5.0)),
        Hypothesis("impulse_basis_rollover", "Positive premium rolls over during a downside impulse, consistent with leveraged-long unwind.", lambda f: _impulse(f) & (f["basis_bps"] >= 5.0) & (f["basis_change6"] <= -5.0)),
        Hypothesis("impulse_basis_z_high", "Downside impulse at an unusually high causal basis percentile/z-score.", lambda f: _impulse(f) & (f["basis_z240"] >= 1.0)),
        Hypothesis("impulse_perp_leads_down", "Perpetual return is at least 25 bps weaker than spot, separating perp-led selling.", lambda f: _impulse(f) & ((f["futures_return24"] - f["spot_return24"]) <= -0.0025)),
        Hypothesis("impulse_spot_leads_down", "Spot return is at least 25 bps weaker than perpetuals, identifying spot-led acceptance.", lambda f: _impulse(f) & ((f["spot_return24"] - f["futures_return24"]) <= -0.0025)),
        Hypothesis("impulse_spot_taker_selling", "Downside impulse with spot taker-buy share at or below 48%.", lambda f: _impulse(f) & (f["spot_taker_buy_ratio"] <= 0.48)),
        Hypothesis("impulse_basis_discount", "Downside impulse while perpetuals are at a discount to spot; a contrarian crowded-short control.", lambda f: _impulse(f) & (f["basis_bps"] <= -5.0)),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_spot_basis_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "spot_basis"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _join_spot(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat(), "spot_source": f.attrs.get("spot_source")} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "spot_source": f.attrs.get("spot_source"), "spot_end": f["spot_close"].dropna().index.max().isoformat()} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for family in _families():
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_spot_basis_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_SPOT_BASIS_RESEARCH",
                candidate_version="short_70k_spot_basis_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=REGIME,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            signals = {symbol: family.signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": family.name,
                "description": family.description,
                "regime": REGIME,
                "horizon_bars": horizon,
                "selection": "pre_registered_spot_perp_basis_context_set",
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": "short_70k_spot_basis_search_v1",
        "report": "SHORT_70K_SPOT_BASIS_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "spot_basis_asof": "closed signal candle", "no_promotion": True},
        "context_lineage": {"source_dir": "data/spot_historical", "symbols": list(SYMBOLS), "features": ["spot_close", "basis_bps", "basis_change6", "basis_change24", "basis_z240", "spot_return24", "futures_return24", "spot_taker_buy_ratio"]},
        "families": [{"name": f.name, "description": f.description} for f in _families()],
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_spot_basis_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
