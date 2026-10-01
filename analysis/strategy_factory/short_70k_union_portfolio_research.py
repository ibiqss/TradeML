# -*- coding: utf-8 -*-
"""Research-only union test for independent SHORT regime mechanisms.

The report asks a bounded question: can the strongest pre-registered SHORT
families add up to the 70k full-sample target when one position per symbol and
the closed-candle/next-open contract are enforced globally?  It does not tune
parameters, promote a candidate, or write any runtime configuration.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.event_study_core import non_overlapping_event_index
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, replay_events, save_report, summarize_rows


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION")
SCOPE_DAYS = 730
HORIZON = 48
TARGET_BPS = 70_000.0


@dataclass(frozen=True)
class Family:
    name: str
    regime: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _regime_mask(frame: pd.DataFrame, regime: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(regime).fillna(False)


def _families() -> tuple[Family, ...]:
    def lowvol_impulse(f: pd.DataFrame) -> pd.Series:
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
        )

    def lowvol_persistence(f: pd.DataFrame) -> pd.Series:
        return (
            (f["range_position48"] <= 0.40)
            & (f["return24"] <= 0.00)
            & (f["close"] < f["ema24"])
            & (f["flow_delta"] <= -0.05)
            & (f["rvol20"] >= 1.20)
            & (f["compression_ratio96"] <= 1.00)
            & (f["peer_basket_return_24"] <= 0.0)
        )

    def lowvol_persistence_ema96(f: pd.DataFrame) -> pd.Series:
        return lowvol_persistence(f) & (f["close"] < f["ema96"])

    def transition_pullback(f: pd.DataFrame) -> pd.Series:
        return (
            (f["ema24"] < f["ema96"])
            & (f["high"] >= f["ema24"])
            & (f["close"] < f["ema24"])
            & (f["flow_delta"] <= 0.0)
            & (f["close_location"] <= 0.45)
            & (f["rvol20"] >= 0.80)
        )

    def transition_breakdown_retest(f: pd.DataFrame) -> pd.Series:
        return (
            (f["close"].shift(1) < f["low48_prev"].shift(1))
            & (f["high"] >= f["low48_prev"])
            & (f["close"] < f["low48_prev"])
            & (f["flow_delta"] <= -0.01)
            & (f["close_location"] <= 0.45)
        )

    def highvol_pullback(f: pd.DataFrame) -> pd.Series:
        return (
            (f["ema24"] < f["ema96"])
            & (f["high"] >= f["ema24"])
            & (f["close"] < f["ema24"])
            & (f["close_location"] <= 0.48)
            & (f["oi_pct_6"] <= 0.01)
            & (f["flow_delta"] <= 0.0)
        )

    def shock_acceptance(f: pd.DataFrame) -> pd.Series:
        return (
            (f["agg_large_sell_quote_50k"] > f["large_sell_p95_240"])
            & (f["close"] < f["low20_prev"])
            & ((f["range"] / f["range20_mean"]) >= 1.05)
            & (f["taker_buy_ratio"] <= 0.48)
            & (f["close_location"] <= 0.40)
        )

    def shock_failed_reclaim(f: pd.DataFrame) -> pd.Series:
        return (
            (f["shock_ratio"] >= 1.35)
            & (f["high"] > f["high20_prev"])
            & (f["close"] < f["high20_prev"])
            & (f["close_location"] <= 0.40)
            & (f["oi_pct_6"] >= 0.01)
            & (f["funding_z_48"] >= 0.0)
            & (f["flow_delta"] >= 0.0)
        )

    return (
        Family("lowvol_impulse_e08", "SIDEWAYS_LOWVOL", "Frozen efficient downside impulse core.", lowvol_impulse),
        Family("lowvol_persistence_breadth0", "SIDEWAYS_LOWVOL", "Broader lower-half downside persistence with negative flow and weak peer basket.", lowvol_persistence),
        Family("lowvol_persistence_breadth0_ema96", "SIDEWAYS_LOWVOL", "Downside persistence additionally below EMA96.", lowvol_persistence_ema96),
        Family("transition_pullback_failure", "TRANSITION", "Downtrend pullback into EMA24 rejects with negative flow.", transition_pullback),
        Family("transition_breakdown_retest", "TRANSITION", "Lower-range breakdown retests its boundary and rejects.", transition_breakdown_retest),
        Family("highvol_pullback_continuation", "HIGH_VOL_TREND", "High-vol downtrend pullback rejects EMA24.", highvol_pullback),
        Family("shock_sell_acceptance", "SIDEWAYS_SHOCK", "Large sell pressure is accepted below a local low.", shock_acceptance),
        Family("shock_failed_reclaim", "SIDEWAYS_SHOCK", "Upper shock fails reclaim while leverage proxy rises.", shock_failed_reclaim),
    )


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_union_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _contract_profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_persistence_union_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < start, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, end


def _eligible(frame: pd.DataFrame, family: Family) -> list[int]:
    signal = family.signal(frame).fillna(False).astype(bool) & _regime_mask(frame, family.regime)
    series = pd.Series(False, index=frame.index)
    series.loc[signal] = True
    selected = non_overlapping_event_index(frame, series, HORIZON)
    return [int(frame.index.get_loc(ts)) for ts in selected]


def _replay_family(frame: pd.DataFrame, family: Family, profile: ExecutionProfile, scenario: str = "base") -> list[dict[str, Any]]:
    rows = replay_events(frame, _eligible(frame, family), side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), scenario=scenario, stress_bps_override=30.0 if scenario == "stress" else None, timeframe="1h")
    for row in rows:
        row["family"] = family.name
        row["regime_id"] = family.regime
    return rows


def _wf(rows: list[dict[str, Any]], windows: int = 6) -> dict[str, Any]:
    if not rows:
        return {"status": "INSUFFICIENT", "positive_windows": 0, "windows": []}
    rows = sorted(rows, key=lambda item: item["signal_time"])
    start = pd.Timestamp(rows[0]["signal_time"])
    end = pd.Timestamp(rows[-1]["signal_time"])
    edges = pd.date_range(start, end + pd.Timedelta(hours=1), periods=windows + 1)
    parts = []
    positive = 0
    for i in range(windows):
        values = [float(row.get("net_return_bps", 0.0)) for row in rows if edges[i] <= pd.Timestamp(row["signal_time"]) < edges[i + 1]]
        summary = summarize_rows([row for row in rows if edges[i] <= pd.Timestamp(row["signal_time"]) < edges[i + 1]])
        ok = len(values) >= 10 and float(summary.get("net_return_bps") or -1e18) > 0 and float(summary.get("pf") or 0.0) >= 1.0
        positive += int(ok)
        parts.append({"start": edges[i].isoformat(), "end": edges[i + 1].isoformat(), "trades": len(values), "net_bps": summary.get("net_return_bps"), "pf": summary.get("pf"), "positive": ok})
    return {"status": "PASS" if positive >= 5 else "FAIL", "positive_windows": positive, "windows": parts}


def _summary(rows: list[dict[str, Any]], end: pd.Timestamp, holdout_days: int) -> dict[str, Any]:
    recent = [row for row in rows if pd.Timestamp(row["signal_time"]) >= end - pd.Timedelta(days=120)]
    holdout = [row for row in rows if pd.Timestamp(row["signal_time"]) >= end - pd.Timedelta(days=holdout_days)]
    return {"full": summarize_rows(rows), "recent_120d": summarize_rows(recent), "holdout": summarize_rows(holdout), "walk_forward": _wf(rows)}


def run(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, scope_end = _scope(frames, scope_days)
    families = _families()
    profile = _profile()
    family_rows: dict[str, list[dict[str, Any]]] = {}
    family_summaries: list[dict[str, Any]] = []
    for family in families:
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend([{**row, "symbol": symbol} for row in _replay_family(frame, family, profile)])
        rows.sort(key=lambda row: row["signal_time"])
        family_rows[family.name] = rows
        family_summaries.append({"family": family.name, "regime": family.regime, "description": family.description, **_summary(rows, scope_end, max(1, int(round(scope_days * 0.30))))})

    # These combinations are fixed before looking at the PnL.  The first list
    # is the proposed core-plus-orthogonal portfolio; the second is an upper
    # bound including every pre-registered family in this report.
    unions = {
        "core_plus_persistence": ("lowvol_impulse_e08", "lowvol_persistence_breadth0"),
        "core_plus_persistence_ema96": ("lowvol_impulse_e08", "lowvol_persistence_breadth0_ema96"),
        "core_plus_transition": ("lowvol_impulse_e08", "transition_pullback_failure", "transition_breakdown_retest"),
        "core_plus_shock": ("lowvol_impulse_e08", "shock_sell_acceptance", "shock_failed_reclaim"),
        "core_plus_all": tuple(item.name for item in families),
    }
    union_summaries: list[dict[str, Any]] = []
    for union_name, names in unions.items():
        rows: list[dict[str, Any]] = []
        for symbol in SYMBOLS:
            candidates = []
            for family_name in names:
                candidates.extend(row for row in family_rows[family_name] if row.get("symbol") == symbol)
            candidates.sort(key=lambda row: (pd.Timestamp(row["signal_time"]), str(row.get("family"))))
            last_exit = pd.Timestamp.min.tz_localize("UTC")
            for row in candidates:
                signal_time = pd.Timestamp(row["signal_time"])
                if signal_time.tzinfo is None:
                    signal_time = signal_time.tz_localize("UTC")
                if signal_time < last_exit:
                    continue
                rows.append(row)
                last_exit = signal_time + pd.Timedelta(hours=HORIZON)
        rows.sort(key=lambda row: row["signal_time"])
        stress_rows: list[dict[str, Any]] = []
        stress_lookup: dict[tuple[str, str, Any], dict[str, Any]] = {}
        for family in families:
            for symbol, frame in frames.items():
                for item in _replay_family(frame, family, profile, scenario="stress"):
                    item["symbol"] = symbol
                    stress_lookup[(family.name, symbol, item["signal_time"])] = item
        for row in rows:
            match = stress_lookup.get((str(row["family"]), str(row["symbol"]), row["signal_time"]))
            if match is not None:
                stress_rows.append(match)
        union_summaries.append({"union": union_name, "families": list(names), **_summary(rows, scope_end, max(1, int(round(scope_days * 0.30)))), "stress": summarize_rows(stress_rows), "selected_trade_count": len(rows), "selection": "fixed_family_order_then_global_one_position_per_symbol"})

    # The two persistence unions use one canonical regime and can therefore be
    # sent through the full evaluator as a parity check.  The custom union
    # summary above is retained as an upper-bound portfolio view, while this
    # object is the authoritative latency/random/WF/MC contract result.
    contract_validation: list[dict[str, Any]] = []
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown")} for s, f in frames.items()})
    for union_name, signal_family in (("core_plus_persistence", "lowvol_persistence_breadth0"), ("core_plus_persistence_ema96", "lowvol_persistence_breadth0_ema96")):
        family = next(item for item in families if item.name == signal_family)
        spec = ExperimentSpec(
            experiment_id=f"short_70k_union_contract_{union_name}",
            candidate_id="SHORT_70K_PERSISTENCE_UNION_RESEARCH",
            candidate_version="short_70k_persistence_union_v1",
            sleeve="regime_short_research",
            side="SHORT",
            timeframe="1h",
            regime_id=family.regime,
            symbols=SYMBOLS,
            execution_profile=_contract_profile(),
            exit_spec=ExitSpec("fixed_48", HORIZON),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=250,
        )
        signals = {symbol: family.signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": union_name, "source_family": signal_family, "selection": "contract_validation_of_fixed_persistence_union", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
        contract_validation.append(result)

    return {
        "schema_version": "short_70k_union_portfolio_research_v1",
        "report": "SHORT_70K_UNION_PORTFOLIO_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": profile.to_dict(),
        "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"},
        "families": family_summaries,
        "unions": union_summaries,
        "contract_validation": contract_validation,
        "report_hash": canonical_hash({"families": family_summaries, "unions": union_summaries, "contract_validation": contract_validation}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--save", default="analysis/reports/short_70k_union_portfolio_research_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"Saved: {path}")
    for row in report["unions"]:
        full = row["full"]
        print(row["union"], full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), row["walk_forward"].get("status"), round(float(row["stress"].get("net_return_bps") or 0.0), 1))


if __name__ == "__main__":
    main()
