# -*- coding: utf-8 -*-
"""Research-only hardening matrix for the two SIDEWAYS_LOWVOL candidates.

This module deliberately does not promote a strategy, mutate a registry, or
write a live/shadow pointer.  It evaluates the two already identified causal
families under one contract so that a timing/context repair cannot be
confused with a new alpha search:

* LONG: lower sell-absorption sweep and reclaim;
* SHORT: relative-strength fade with peer-basket confirmation.

All signals are observed on a closed 1h candle and enter on the next open.
The report uses a 730-day scope with the last 30% (219 days) as holdout and a
10x execution profile.  Alpha summaries remain unlevered bps; margin bps are
added as an explicit projection in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd

# Allow the research-only module to be executed directly from the repository
# root as documented in the project guide.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import (
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HOLDOUT_DAYS = 219
TIMEFRAME = "1h"
REGIME = "SIDEWAYS_LOWVOL"
LEVERAGE = 10.0


def _bool(value: pd.Series) -> pd.Series:
    return value.fillna(False).astype(bool)


def _sell_absorption_setup(frame: pd.DataFrame) -> pd.Series:
    """The frozen lower-sweep/large-sell event, without future information."""

    return _bool(
        (frame["session"] != "Asia")
        & (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
        & (frame["large_delta_ratio_10k"] < -0.03)
        & (
            ((frame["low"] < frame["low20_prev"]) & (frame["close"] > frame["low20_prev"]))
            | ((frame["low"] < frame["low50_prev"]) & (frame["close"] > frame["low50_prev"]))
            | ((frame["low"] < frame["prev_low"]) & (frame["close"] > frame["prev_low"]))
        )
        & (frame["close_location"] >= 0.55)
    )


def _relative_strength_setup(frame: pd.DataFrame) -> pd.Series:
    """The frozen leading-coin fade event, with peer basket context."""

    return _bool(
        (frame["relative_strength_24"] >= 0.006)
        & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
        & (frame["peer_basket_return_24"] < 0.0)
        & (frame["close"] < frame["ema12"])
        & (frame["flow_delta"] <= 0.0)
    )


def _stable_lowvol(frame: pd.DataFrame) -> pd.Series:
    """Require the signal candle and two prior closed candles in the regime."""

    regime = frame.attrs.get("_contract_regime_table")
    if not isinstance(regime, pd.DataFrame) or "regime_id" not in regime:
        return pd.Series(False, index=frame.index)
    labels = regime["regime_id"].reindex(frame.index)
    return _bool(
        (labels == REGIME)
        & (labels.shift(1) == REGIME)
        & (labels.shift(2) == REGIME)
    )


def _signals(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, dict[str, pd.Series]]]:
    """Return pre-registered base and causal context variants."""

    output: dict[str, dict[str, dict[str, pd.Series]]] = {"LONG": {}, "SHORT": {}}
    for symbol, frame in frames.items():
        long_setup = _sell_absorption_setup(frame)
        # The setup is only an alert.  A later closed candle must show upward
        # progress and improving flow before the next-open entry.
        long_confirm = _bool(
            long_setup.shift(1)
            & (frame["close"] > frame["close"].shift(1))
            & (frame["flow_delta"] > frame["flow_delta"].shift(1))
            & (frame["close_location"] >= 0.55)
        )
        output["LONG"].setdefault("sell_absorption_base", {})[symbol] = long_setup
        output["LONG"].setdefault("sell_absorption_causal_confirm1", {})[symbol] = long_confirm
        output["LONG"].setdefault("sell_absorption_stable_causal", {})[symbol] = _bool(long_confirm & _stable_lowvol(frame))
        # A stricter but still mechanism-consistent variant asks for flow to
        # be negative on the confirmation candle, while not requiring OI.
        output["LONG"].setdefault("sell_absorption_flow_confirm", {})[symbol] = _bool(
            long_confirm & (frame["flow_delta"] <= -0.01)
        )
        # Historical OI is now available from Binance metrics.  This is the
        # explicit capitulation-context test for the same lower-sweep setup;
        # it is not a replacement mechanism and NaN OI simply yields no event.
        output["LONG"].setdefault("sell_absorption_oi_capitulation", {})[symbol] = _bool(
            long_setup & (frame["oi_pct_6"] <= -0.01)
        )

        short_setup = _relative_strength_setup(frame)
        short_confirm = _bool(
            short_setup.shift(1)
            & (frame["close"] <= frame["close"].shift(1))
            & (frame["flow_delta"] <= 0.0)
            & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
        )
        output["SHORT"].setdefault("relative_strength_base", {})[symbol] = short_setup
        output["SHORT"].setdefault("relative_strength_causal_confirm1", {})[symbol] = short_confirm
        output["SHORT"].setdefault("relative_strength_stable_causal", {})[symbol] = _bool(short_confirm & _stable_lowvol(frame))
        # Negative flow strengthening is a causal continuation of the same
        # relative-fade mechanism, not a new threshold search.
        output["SHORT"].setdefault("relative_strength_flow_confirm", {})[symbol] = _bool(
            short_confirm & (frame["flow_delta"] < frame["flow_delta"].shift(1))
        )
        # A leading coin fading while OI is not contracting and funding is not
        # negative is the crowding variant of the same relative-fade setup.
        output["SHORT"].setdefault("relative_strength_oi_crowding", {})[symbol] = _bool(
            short_setup & (frame["oi_pct_6"] >= 0.0) & (frame["funding_z_48"] >= 0.0)
        )
    return output


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_hardening_v1",
        timeframe=TIMEFRAME,
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _spec(candidate_id: str, side: str, variant: str, exit_spec: ExitSpec, frames: dict[str, pd.DataFrame]) -> ExperimentSpec:
    snapshots = {}
    context_snapshots = {}
    for symbol, frame in frames.items():
        digest = hashlib.sha256(
            pd.util.hash_pandas_object(frame[["open", "high", "low", "close"]], index=True).to_numpy().tobytes()
        ).hexdigest()
        snapshots[symbol] = digest
        context_columns = [
            column
            for column in (
                "flow_delta",
                "agg_large_sell_quote_10k",
                "agg_large_buy_quote_10k",
                "open_interest",
                "funding_rate",
            )
            if column in frame.columns
        ]
        context_snapshots[symbol] = hashlib.sha256(
            pd.util.hash_pandas_object(frame[context_columns], index=True).to_numpy().tobytes()
        ).hexdigest()
    return ExperimentSpec(
        experiment_id=f"sideways_lowvol_hardening_{candidate_id}_{variant}_{exit_spec.name}",
        candidate_id=candidate_id,
        candidate_version="hardening_matrix_10x_holdout219_v1",
        sleeve="sideways_lowvol_research",
        side=side,
        timeframe=TIMEFRAME,
        regime_id=REGIME,
        symbols=SYMBOLS,
        execution_profile=_profile(exit_spec),
        exit_spec=exit_spec,
        data_snapshot_id=canonical_hash(snapshots),
        context_snapshot_id=canonical_hash({"columns": context_snapshots, "sources": {s: frames[s].attrs.get("oi_source") for s in SYMBOLS}}),
        holdout_days=HOLDOUT_DAYS,
        random_runs=250,
        random_seed=20260813,
    )


def _margin_projection(result: dict[str, Any]) -> dict[str, Any]:
    trades = result.get("trades", [])
    if not trades:
        return {"leverage": LEVERAGE, "trade_count": 0, "net_return_bps": 0.0, "stress_net_return_bps": 0.0}
    return {
        "leverage": LEVERAGE,
        "trade_count": len(trades),
        "net_return_bps": float(sum(float(row.get("margin_return_bps", 0.0)) for row in trades)),
        "gross_return_bps": float(sum(float(row.get("margin_gross_return_bps", 0.0)) for row in trades)),
        "margin_return_pct": float(sum(float(row.get("margin_return_pct", 0.0)) for row in trades)),
    }


def run(*, data_dir: str | Path, micro_dir: str | Path, context_dir: str | Path) -> dict[str, Any]:
    # The historical Binance metrics archive is the valid OI source for this
    # research run.  The loader resamples its closed 5m observations to 1h and
    # records the lineage; disabling derived OI here would silently throw
    # away the historical series and only leave the recent compact tail.
    frames = _load_frames(SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table
    signals = _signals(frames)
    exit_specs = (
        ExitSpec("fixed_12", 12),
        ExitSpec("fixed_16", 16),
        ExitSpec("fixed_24", 24),
        ExitSpec("fixed_48", 48),
        ExitSpec("protected_2atr_1r_24", 24, stop_atr_mult=2.0, target_rr=1.0),
    )
    selected_variants = {
        "LONG": ("sell_absorption_base", "sell_absorption_causal_confirm1", "sell_absorption_stable_causal", "sell_absorption_flow_confirm", "sell_absorption_oi_capitulation"),
        "SHORT": ("relative_strength_base", "relative_strength_causal_confirm1", "relative_strength_stable_causal", "relative_strength_flow_confirm", "relative_strength_oi_crowding"),
    }
    experiments: list[dict[str, Any]] = []
    for side, variants in selected_variants.items():
        candidate_id = "SIDEWAYS_LOWVOL_SELL_ABSORPTION_LONG" if side == "LONG" else "SIDEWAYS_LOWVOL_RELATIVE_STRENGTH_FADE_SHORT"
        for variant in variants:
            for exit_spec in exit_specs:
                result = evaluate_experiment(frames, signals[side][variant], _spec(candidate_id, side, variant, exit_spec, frames))
                result["hardening"] = {"side": side, "variant": variant, "exit": exit_spec.to_dict()}
                result["margin_projection"] = _margin_projection(result)
                experiments.append(result)
    context_coverage = {}
    for symbol, frame in frames.items():
        scope = frame.loc[frame.index >= scope_start]
        context_coverage[symbol] = {
            "bars": int(len(scope)),
            "oi_non_null": int(scope["open_interest"].notna().sum()),
            "funding_non_null": int(scope["funding_rate"].notna().sum()),
            "flow_non_null": int(scope["flow_delta"].notna().sum()),
            "oi_source": frame.attrs.get("oi_source"),
        }
    return {
        "schema_version": "sideways_lowvol_hardening_matrix_v1",
        "report": "SIDEWAYS_LOWVOL_CANDIDATE_HARDENING",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "timeframe": TIMEFRAME,
            "regime": REGIME,
            "scope_days": SCOPE_DAYS,
            "holdout_days": HOLDOUT_DAYS,
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
        },
        "execution_contract": _profile(ExitSpec("contract_reference", 16)).to_dict(),
        "candidate_lineage": {
            "LONG": {"mechanism": "sell_absorption_reclaim", "base_report": "regime_mechanism_search_1h_730d_discovery_v4.json"},
            "SHORT": {"mechanism": "relative_strength_fade", "base_report": "sideways_lowvol_relative_strength_fade_short_corrected_holdout219_006_v1.json"},
        },
        "context_coverage": context_coverage,
        "oi_policy": "not used as a historical gate: direct 1h OI is sparse over the 730d window; missing OI must never be treated as a negative signal",
        "variants": [
            "base",
            "causal_confirm1: prior setup + current closed-candle direction/flow confirmation",
            "stable_causal: causal confirmation plus three consecutive SIDEWAYS_LOWVOL bars",
            "flow_confirm: causal confirmation plus stronger negative/positive flow condition",
            "oi_capitulation/crowding: historical OI context on the same setup",
        ],
        "experiments": experiments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_hardening_matrix_10x_holdout219_v1.json")
    args = parser.parse_args()
    report = run(data_dir=args.data_dir, micro_dir=args.micro_dir, context_dir=args.context_dir)
    save_report(report, args.save)
    print(json.dumps({
        "saved": args.save,
        "experiments": len(report["experiments"]),
        "scope": report["scope"],
        "context_coverage": report["context_coverage"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
