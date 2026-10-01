# -*- coding: utf-8 -*-
"""Measure loss recovery and holding horizons for the selected strategies.

The same baseline 48-hour signal set is replayed at longer/shorter fixed
horizons.  This is an exit research artifact, not a permission to hold a
leveraged position: trades breaching the conservative 10x liquidation guard
are marked non-recoverable even if a later close would have recovered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SHORT_REPORT = ROOT / "analysis/reports/lowvol_downside_impulse_boundary_deep_v1.json"
LONG_REPORT = ROOT / "analysis/reports/all_context_upside_slope05_lat2_fixed48_730d_deep_v1.json"
DEFAULT_OUTPUT = ROOT / "analysis/reports/loss_recovery_horizon_analysis_20260827.json"
SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (8, 12, 24, 48, 72, 96, 120, 144, 168)
LEVERAGE = 10.0
MAINTENANCE_RATE = 0.025
FEE_BUFFER_RATE = 0.002
LIQUIDATION_DISTANCE_BPS = (1.0 / LEVERAGE - MAINTENANCE_RATE - FEE_BUFFER_RATE) * 10000.0
FEE_BPS_PER_SIDE = 5.0
SLIPPAGE_BPS_PER_SIDE = 5.0
ROUND_TRIP_COST_BPS = 2.0 * (FEE_BPS_PER_SIDE + SLIPPAGE_BPS_PER_SIDE)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profit_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(row.get("net_return_bps", 0.0)) for row in rows]
    winners = [value for value in values if value > 0]
    losers = [value for value in values if value <= 0]
    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    return {
        "trade_count": len(values),
        "positive_trades": len(winners),
        "negative_trades": len(losers),
        "win_rate_pct": (len(winners) / len(values) * 100.0) if values else None,
        "net_return_bps": sum(values),
        "gross_profit_bps": gross_profit,
        "gross_loss_bps": gross_loss,
        "loss_recovery_ratio": (gross_profit / gross_loss) if gross_loss else None,
        "profit_factor_net_returns": (gross_profit / gross_loss) if gross_loss else None,
        "average_win_bps": (gross_profit / len(winners)) if winners else None,
        "average_loss_bps": (sum(losers) / len(losers)) if losers else None,
        "worst_net_bps": min(values) if values else None,
    }


def _short_signals(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["range_position48"] <= 0.40)
        & (frame["return24"] <= 0.0)
        & (frame["close"] < frame["ema24"])
        & (frame["flow_delta"] <= -0.05)
        & (frame["rvol20"] >= 1.20)
        & (frame["compression_ratio96"] <= 1.00)
        & (frame["efficiency_96"] >= 0.10)
        & (frame["shock_ratio"] >= 1.00)
        & (frame["atr_rank_240"] <= 0.65)
        & (frame["peer_basket_return_24"] <= 0.0)
    ).fillna(False).astype(bool)


def _long_signals(frame: pd.DataFrame) -> pd.Series:
    slope = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    return (
        (frame["range_position48"] >= 0.60)
        & (frame["return24"] >= 0.0)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= 0.02)
        & (frame["rvol20"] >= 1.0)
        & (frame["peer_basket_return_24"] >= 0.0)
        & (slope >= 0.005)
    ).fillna(False).astype(bool)


def _prepare(
    *,
    side: str,
    scope_days: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[int]], int, str, Path, dict[str, Any]]:
    from analysis.strategy_factory.regime_mechanism_search import _load_frames
    from analysis.strategy_factory.research_experiment import _non_overlapping_signal_indices, _signal_indices

    is_short = side == "SHORT"
    source = SHORT_REPORT if is_short else LONG_REPORT
    payload = json.loads(source.read_text(encoding="utf-8"))
    family = "downside_impulse_boundary_e10_s100" if is_short else None
    result = next(item for item in payload["results"] if family is None or item.get("mechanism_research", {}).get("family") == family)
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    eligible_by_symbol: dict[str, list[int]] = {}
    for symbol, frame in frames.items():
        table = frame.attrs["_contract_regime_table"].copy()
        if is_short:
            table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
            table["regime_id"] = table["regime_id"].where(table["regime_id"].eq("SIDEWAYS_LOWVOL"), "OUT_OF_SCOPE")
            regime = "SIDEWAYS_LOWVOL"
            signal = _short_signals(frame)
            latency = 0
        else:
            table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
            table.loc[table.index >= scope_start, "regime_id"] = "ALL_CONTEXT"
            regime = "ALL_CONTEXT"
            signal = _long_signals(frame)
            latency = 2
        frame.attrs["_contract_regime_table"] = table
        raw = _signal_indices(frame, signal, table["regime_id"].eq(regime), timeframe="1h")
        eligible_by_symbol[symbol] = _non_overlapping_signal_indices(frame, raw, horizon_bars=48 + latency)
    return frames, eligible_by_symbol, scope_days, regime, source, result


def _run_strategy(*, side: str, scope_days: int) -> dict[str, Any]:
    from analysis.pipeline_contracts import ExecutionProfile
    from analysis.strategy_factory.research_experiment import ExitSpec, replay_events

    frames, eligible_by_symbol, _, regime, source, source_result = _prepare(side=side, scope_days=scope_days)
    latency = 0 if side == "SHORT" else 2
    profile = ExecutionProfile(
        profile_id=f"loss_recovery_{side.lower()}_10x_v1",
        timeframe="1h",
        horizon_bars=48,
        fee_bps_per_side=FEE_BPS_PER_SIDE,
        slippage_bps_per_side=SLIPPAGE_BPS_PER_SIDE,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow") if side == "LONG" else ("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=latency,
    )
    rows_by_horizon: dict[int, list[dict[str, Any]]] = {}
    for horizon in HORIZONS:
        exit_spec = ExitSpec(f"fixed_{horizon}", horizon)
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            replayed = replay_events(
                frame,
                eligible_by_symbol[symbol],
                side=side,
                profile=profile,
                exit_spec=exit_spec,
                latency_bars=latency,
                timeframe="1h",
            )
            for row in replayed:
                row["symbol"] = symbol
            rows.extend(replayed)
        rows.sort(key=lambda item: (str(item.get("signal_time", "")), str(item.get("symbol", ""))))
        rows_by_horizon[horizon] = rows
    baseline = rows_by_horizon[48]
    def _key(row: dict[str, Any]) -> tuple[str, str, str]:
        return (str(row.get("symbol", "")), str(row["signal_time"]), str(row["entry_time"]))

    baseline_by_key = {_key(row): row for row in baseline}
    baseline_losses = [row for row in baseline if float(row.get("net_return_bps", 0.0)) <= 0]
    baseline_loss_keys = {_key(row) for row in baseline_losses}
    baseline_loss_guarded_keys = {
        _key(row)
        for row in baseline_losses
        if float(row.get("mae_bps", 0.0)) <= -LIQUIDATION_DISTANCE_BPS
    }
    loss_mae = [float(row.get("mae_bps", 0.0)) for row in baseline_losses]
    loss_mfe = [float(row.get("mfe_bps", 0.0)) for row in baseline_losses]
    loss_time_to_mae = [int(row.get("time_to_mae_bars", 0)) for row in baseline_losses]
    loss_time_to_mfe = [int(row.get("time_to_mfe_bars", 0)) for row in baseline_losses]
    loss_profile = {
        "baseline_loss_count": len(baseline_losses),
        "mfe_positive_count": sum(value > 0.0 for value in loss_mfe),
        "mfe_at_or_below_round_trip_cost_count": sum(value <= ROUND_TRIP_COST_BPS for value in loss_mfe),
        "mfe_at_least_50_bps_count": sum(value >= 50.0 for value in loss_mfe),
        "mfe_at_least_100_bps_count": sum(value >= 100.0 for value in loss_mfe),
        "mae_at_or_below_300_bps_count": sum(value <= -300.0 for value in loss_mae),
        "mae_at_or_below_500_bps_count": sum(value <= -500.0 for value in loss_mae),
        "mae_guard_breach_count": len(baseline_loss_guarded_keys),
        "mae_within_first_8_bars_count": sum(value <= 8 for value in loss_time_to_mae),
        "mae_within_first_12_bars_count": sum(value <= 12 for value in loss_time_to_mae),
        "mae_after_24_bars_count": sum(value > 24 for value in loss_time_to_mae),
        "mfe_within_first_8_bars_count": sum(value <= 8 for value in loss_time_to_mfe),
        "mfe_after_24_bars_count": sum(value > 24 for value in loss_time_to_mfe),
        "median_mae_bps": (float(pd.Series(loss_mae).median()) if loss_mae else None),
        "median_mfe_bps": (float(pd.Series(loss_mfe).median()) if loss_mfe else None),
        "median_time_to_mae_bars": (float(pd.Series(loss_time_to_mae).median()) if loss_time_to_mae else None),
        "median_time_to_mfe_bars": (float(pd.Series(loss_time_to_mfe).median()) if loss_time_to_mfe else None),
        "interpretation": "A baseline loss with positive MFE had a favorable excursion but finished negative; this distinguishes exit giveback from an immediate direction failure.",
    }
    horizons: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        rows = rows_by_horizon[horizon]
        by_key = {_key(row): row for row in rows}
        recovered = still_loss = missing = 0
        recovered_safe = still_loss_safe = 0
        for key in baseline_loss_keys:
            row = by_key.get(key)
            if row is None:
                missing += 1
                continue
            if float(row.get("net_return_bps", 0.0)) > 0:
                recovered += 1
                if key not in baseline_loss_guarded_keys:
                    recovered_safe += 1
            else:
                still_loss += 1
                if key not in baseline_loss_guarded_keys:
                    still_loss_safe += 1
        horizon_item = {
            "horizon_bars": horizon,
            "horizon_hours": horizon,
            "horizon_days": horizon / 24.0,
            "horizon_relation_to_baseline": (
                "earlier" if horizon < 48 else "baseline" if horizon == 48 else "later"
            ),
            "metrics": _profit_stats(rows),
            "baseline_48h_loss_recovery": {
                "baseline_loss_count": len(baseline_loss_keys),
                "baseline_loss_guard_breach_count": len(baseline_loss_guarded_keys),
                "recovered_to_positive_count": recovered,
                "recovery_rate_pct": (recovered / len(baseline_loss_keys) * 100.0) if baseline_loss_keys else None,
                "recovered_non_breaching_count": recovered_safe,
                "recovery_rate_excluding_guard_breaches_pct": (recovered_safe / (len(baseline_loss_keys) - len(baseline_loss_guarded_keys)) * 100.0) if (len(baseline_loss_keys) - len(baseline_loss_guarded_keys)) else None,
                "still_negative_count": still_loss,
                "still_negative_non_breaching_count": still_loss_safe,
                "missing_due_to_data_end": missing,
            },
        }
        horizons.append(horizon_item)
    return {
        "side": side,
        "regime": regime,
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": _sha256(source),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "mechanism_family": source_result.get("mechanism_research", {}).get("family"),
        "baseline_signal_set": {"horizon_bars": 48, "entry_latency_bars": latency, "symbols": list(SYMBOLS), "eligible_count": sum(len(v) for v in eligible_by_symbol.values())},
        "baseline_loss_profile": loss_profile,
        "horizons": horizons,
        "recovery_definition": "For horizons later than 48 hours, a 48-hour net-loss trade is recovered when the same signal/entry key is net-positive at that later fixed horizon; guard-breaching trades are separately reported as non-recoverable for 10x. Earlier horizons are exit diagnostics, not later recovery observations.",
    }


def run(*, scope_days: int = 730) -> dict[str, Any]:
    return {
        "schema_version": "loss_recovery_horizon_analysis_v1",
        "report": "SELECTED_STRATEGIES_LOSS_RECOVERY_HORIZON_ANALYSIS",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope_days": scope_days,
        "assumptions": {
            "baseline_horizon_bars": 48,
            "tested_horizons_bars": list(HORIZONS),
            "leverage": LEVERAGE,
            "liquidation_distance_bps_assumption": LIQUIDATION_DISTANCE_BPS,
            "maintenance_rate_assumption": MAINTENANCE_RATE,
            "fee_buffer_rate_assumption": FEE_BUFFER_RATE,
            "round_trip_cost_bps": ROUND_TRIP_COST_BPS,
            "same_baseline_signal_set": True,
            "not_a_live_holding_recommendation": True,
        },
        "strategies": [_run_strategy(side="SHORT", scope_days=scope_days), _run_strategy(side="LONG", scope_days=scope_days)],
        "interpretation": "Longer holding can show statistical recovery but does not override intratrade liquidation, funding, margin, or regime-change risk.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run(scope_days=max(60, int(args.scope_days))), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SELECTED_STRATEGIES_LOSS_RECOVERY_HORIZON_ANALYSIS | strategies=2")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
