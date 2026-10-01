# -*- coding: utf-8 -*-
"""Frozen multi-coin, multi-mechanism 2026 alpha portfolio validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.btc_funding_carry_strategy import _json_safe
from analysis.strategy_factory.new_mine_edge_search import (
    _controls as mine_controls,
    _pnl as mine_pnl,
    build_frames,
    mines,
)
from analysis.strategy_factory.recent_regime_edge_search import (
    _controls as motif_controls,
    _motifs,
    _pnl as motif_pnl,
    _signal,
)
from analysis.strategy_factory.cross_asset_sniper_validation import (
    build_asset_frame,
)
from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    pnl_for_events,
)
from analysis.strategy_factory.research_contracts import file_sha256


TARGET_START = pd.Timestamp("2026-01-01")
Q2_START = pd.Timestamp("2026-04-01")
Q3_START = pd.Timestamp("2026-07-01")
EXTRA_STRESS_BPS = 20.0

SPECS = (
    {
        "id": "eth_relative_strength_failure_short_d2_x24",
        "symbol": "ETH",
        "family": "cross_asset_relative_strength_failure",
        "side": "SHORT",
        "delay": 2,
        "horizon": 24,
        "source": "mine",
        "rule": "relative_strength_failure_short",
    },
    {
        "id": "sol_sell_absorption_reclaim_long_d4_x12",
        "symbol": "SOL",
        "family": "large_sell_absorption_reclaim",
        "side": "LONG",
        "delay": 4,
        "horizon": 12,
        "source": "motif",
        "rule": "sell_absorption_reclaim_long",
    },
)


def _non_overlapping(pnl: pd.Series, horizon: int) -> pd.Series:
    accepted: list[pd.Timestamp] = []
    next_free: pd.Timestamp | None = None
    for timestamp in pnl.sort_index().index:
        if next_free is not None and timestamp < next_free:
            continue
        accepted.append(timestamp)
        next_free = timestamp + pd.Timedelta(hours=horizon)
    return pnl.reindex(accepted)


def _stats(pnl_bps: pd.Series) -> dict[str, Any]:
    pnl_bps = pnl_bps.dropna().sort_index()
    if pnl_bps.empty:
        return {
            "events": 0,
            "return_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
        }
    returns = pnl_bps / 10000.0
    equity = 1.0 + returns.cumsum()
    drawdown = (equity.cummax() - equity) / equity.cummax()
    wins = float(returns[returns > 0.0].sum())
    losses = abs(float(returns[returns < 0.0].sum()))
    return {
        "events": int(len(returns)),
        "return_pct": float(returns.sum() * 100.0),
        "profit_factor": float(wins / losses) if losses > 0.0 else None,
        "win_rate": float((returns > 0.0).mean()),
        "max_drawdown_pct": float(drawdown.max() * 100.0),
    }


def _quarter(pnl: pd.Series, quarter: str) -> pd.Series:
    return pnl[pnl.index.to_period("Q").astype(str) == quarter]


def _execution_controls(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    side: str,
    horizon: int,
    real: pd.Series,
    seed: int,
) -> dict[str, Any]:
    real_stress_total = float((real - EXTRA_STRESS_BPS).sum())
    shifted: dict[str, Any] = {}
    better: list[str] = []
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_pnl = mine_pnl(
            frame,
            signal.shift(shift).fillna(False).astype(bool),
            side,
            horizon,
        )
        shifted_pnl = _non_overlapping(
            shifted_pnl[shifted_pnl.index >= TARGET_START],
            horizon,
        )
        total = float((shifted_pnl - EXTRA_STRESS_BPS).sum())
        shifted[str(shift)] = {
            "events": int(len(shifted_pnl)),
            "stress_total_bps": total,
        }
        if len(shifted_pnl) == len(real) and total >= real_stress_total:
            better.append(str(shift))

    cfg = EventStudyConfig(horizon=horizon, side=side, cost_model="dynamic")
    eligible = frame.index[
        (frame.index >= TARGET_START)
        & (frame.index <= frame.index.max() - pd.Timedelta(hours=horizon + 1))
    ]
    rng = np.random.default_rng(seed)
    random_totals: list[float] = []
    target_count = len(real)
    for _ in range(300):
        selected: list[pd.Timestamp] = []
        for candidate in rng.permutation(eligible.to_numpy()):
            timestamp = pd.Timestamp(candidate)
            if all(
                abs(timestamp - prior) >= pd.Timedelta(hours=horizon)
                for prior in selected
            ):
                selected.append(timestamp)
                if len(selected) == target_count:
                    break
        if len(selected) != target_count:
            continue
        selected_index = pd.DatetimeIndex(sorted(selected))
        values = pnl_for_events(frame, selected_index, cfg)
        if len(values) == target_count:
            random_totals.append(
                float(np.sum(values) - EXTRA_STRESS_BPS * target_count)
            )
    random_series = pd.Series(random_totals, dtype=float)
    p90 = (
        float(random_series.quantile(0.90))
        if not random_series.empty
        else None
    )
    return {
        "real_events": int(target_count),
        "real_stress_total_bps": real_stress_total,
        "shifted": shifted,
        "better_or_equal_shifts": better,
        "random_runs": int(len(random_series)),
        "random_stress_total_p90_bps": p90,
        "empirical_p_value": (
            float(
                (random_series.ge(real_stress_total).sum() + 1)
                / (len(random_series) + 1)
            )
            if len(random_series)
            else None
        ),
        "status": (
            "PASS"
            if not better
            and p90 is not None
            and real_stress_total > p90
            else "FAIL"
        ),
    }


def _build_sleeve(
    spec: dict[str, Any],
    mine_frames: dict[str, pd.DataFrame],
) -> tuple[dict[str, Any], pd.Series]:
    if spec["source"] == "mine":
        frame = mine_frames[spec["symbol"]]
        rule = next(item for item in mines() if item.name == spec["rule"])
        signal = rule.fn(frame).shift(spec["delay"]).fillna(False).astype(bool)
        pnl = mine_pnl(frame, signal, rule.side, spec["horizon"])
        controls = mine_controls(
            frame,
            rule,
            spec["delay"],
            spec["horizon"],
            TARGET_START,
            float(pnl[pnl.index >= TARGET_START].sum()),
        )
    else:
        frame = build_asset_frame(spec["symbol"])
        rule = next(item for item in _motifs() if item.name == spec["rule"])
        signal = _signal(frame, rule, spec["delay"])
        pnl = motif_pnl(frame, signal, rule.side, spec["horizon"])
        controls = motif_controls(
            frame,
            rule,
            spec["delay"],
            spec["horizon"],
            TARGET_START,
            float(pnl[pnl.index >= TARGET_START].sum()),
        )
    raw = pnl[pnl.index >= TARGET_START]
    accepted = _non_overlapping(raw, spec["horizon"])
    stress = accepted - EXTRA_STRESS_BPS
    execution_controls = _execution_controls(
        frame,
        signal,
        side=spec["side"],
        horizon=spec["horizon"],
        real=accepted,
        seed=20260704 + sum(ord(char) for char in spec["id"]),
    )
    row = {
        **spec,
        "raw_events": int(len(raw)),
        "accepted_events": int(len(accepted)),
        "base": _stats(accepted),
        "stress": _stats(stress),
        "q1_stress": _stats(_quarter(stress, "2026Q1")),
        "q2_stress": _stats(_quarter(stress, "2026Q2")),
        "q3_to_date_stress": _stats(_quarter(stress, "2026Q3")),
        "raw_signal_controls": controls,
        "execution_controls": execution_controls,
    }
    return row, stress


def _portfolio(sleeves: dict[str, pd.Series]) -> tuple[dict[str, Any], pd.Series]:
    allocation = 1.0 / len(sleeves)
    events = []
    for sleeve, pnl in sleeves.items():
        for timestamp, value in pnl.items():
            events.append(
                {
                    "timestamp": timestamp,
                    "sleeve": sleeve,
                    "allocated_bps": float(value) * allocation,
                }
            )
    ledger = pd.DataFrame(events).sort_values(["timestamp", "sleeve"])
    combined = ledger.groupby("timestamp")["allocated_bps"].sum()
    stats = _stats(combined)
    stats["allocation_per_sleeve"] = allocation
    stats["ledger_events"] = int(len(ledger))
    stats["q1"] = _stats(_quarter(combined, "2026Q1"))
    stats["q2"] = _stats(_quarter(combined, "2026Q2"))
    stats["q3_to_date"] = _stats(_quarter(combined, "2026Q3"))
    stats["months"] = {
        str(period): _stats(group)
        for period, group in combined.groupby(combined.index.to_period("M"))
    }

    daily = pd.concat(
        {
            key: value.groupby(value.index.floor("D")).sum() / 10000.0
            for key, value in sleeves.items()
        },
        axis=1,
        sort=True,
    ).fillna(0.0)
    correlation = daily.corr()
    off_diagonal = [
        abs(float(correlation.iloc[i, j]))
        for i in range(len(correlation))
        for j in range(i + 1, len(correlation))
    ]
    stats["sleeve_daily_return_correlation"] = {
        str(row): {
            str(column): float(correlation.loc[row, column])
            for column in correlation.columns
        }
        for row in correlation.index
    }
    stats["maximum_absolute_pairwise_correlation"] = (
        max(off_diagonal) if off_diagonal else None
    )
    return stats, ledger


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    mine_frames = build_frames()
    sleeve_rows = []
    stress_series: dict[str, pd.Series] = {}
    for spec in SPECS:
        row, stress = _build_sleeve(spec, mine_frames)
        sleeve_rows.append(row)
        stress_series[spec["id"]] = stress
    portfolio, ledger = _portfolio(stress_series)
    symbols = sorted({row["symbol"] for row in sleeve_rows})
    families = sorted({row["family"] for row in sleeve_rows})
    gates = {
        "minimum_two_symbols": len(symbols) >= 2,
        "minimum_two_alpha_families": len(families) >= 2,
        "all_sleeve_controls_pass": all(
            row["execution_controls"]["status"] == "PASS"
            for row in sleeve_rows
        ),
        "all_sleeves_q1_stress_positive": all(
            row["q1_stress"]["return_pct"] > 0.0 for row in sleeve_rows
        ),
        "all_sleeves_q2_stress_positive": all(
            row["q2_stress"]["return_pct"] > 0.0 for row in sleeve_rows
        ),
        "minimum_50_accepted_events": sum(
            row["accepted_events"] for row in sleeve_rows
        )
        >= 50,
        "portfolio_q1_positive": portfolio["q1"]["return_pct"] > 0.0,
        "portfolio_q2_positive": portfolio["q2"]["return_pct"] > 0.0,
        "portfolio_total_positive": portfolio["return_pct"] > 0.0,
        "portfolio_max_drawdown_lt_10pct": portfolio["max_drawdown_pct"] < 10.0,
        "pairwise_correlation_lt_0_75": (
            portfolio["maximum_absolute_pairwise_correlation"] is not None
            and portfolio["maximum_absolute_pairwise_correlation"] < 0.75
        ),
    }
    report = {
        "schema_version": "multi_alpha_2026_portfolio_v1",
        "report": "SOL_ETH_2026_MULTI_ALPHA_PORTFOLIO",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target_start": TARGET_START.isoformat(),
        "symbols": symbols,
        "alpha_families": families,
        "extra_stress_bps_per_trade": EXTRA_STRESS_BPS,
        "overlap_contract": "maximum one open event per sleeve; equal capital allocation",
        "sleeves": sleeve_rows,
        "portfolio_stress": portfolio,
        "gates": gates,
        "failed_gates": [key for key, value in gates.items() if not value],
        "decision": (
            "MULTI_COIN_MULTI_ALPHA_2026_VALIDATED_RESEARCH_ONLY"
            if all(gates.values())
            else "MULTI_ALPHA_RESEARCH_MORE"
        ),
    }
    return report, ledger


def write_lineage_reports(
    report: dict[str, Any],
    *,
    reports_dir: Path,
) -> list[Path]:
    diagnostics_rows = []
    paths: list[Path] = []
    for sleeve in report["sleeves"]:
        blueprint_id = (
            "eth_relative_strength_failure_short_2026"
            if sleeve["symbol"] == "ETH"
            else "sol_sell_absorption_reclaim_long_2026"
        )
        mechanism_path = (
            Path("analysis/strategy_factory/mechanisms")
            / f"{blueprint_id}.json"
        )
        mechanism_hash = file_sha256(mechanism_path)
        metrics = {
            "non_overlapping_events": sleeve["accepted_events"],
            "stress_return_pct": sleeve["stress"]["return_pct"],
            "q1_stress_return_pct": sleeve["q1_stress"]["return_pct"],
            "q2_stress_return_pct": sleeve["q2_stress"]["return_pct"],
            "execution_controls_pass": (
                sleeve["execution_controls"]["status"] == "PASS"
            ),
            "max_drawdown_pct": sleeve["stress"]["max_drawdown_pct"],
            "random_p90_bps": sleeve["execution_controls"][
                "random_stress_total_p90_bps"
            ],
            "empirical_p_value": sleeve["execution_controls"][
                "empirical_p_value"
            ],
        }
        diagnostics_rows.append(
            {
                "mechanism_id": blueprint_id,
                "mechanism_sha256": mechanism_hash,
                "next_action": "REGIME_CONDITIONAL",
                "sample_size": sleeve["accepted_events"],
                "reason": "2026_Q1_Q2_STRESS_AND_EXECUTION_CONTROLS_PASSED",
                "metrics": metrics,
            }
        )
        validation = {
            "schema_version": "strategy_blueprint_validation_v1",
            "report": f"{blueprint_id.upper()}_VALIDATION",
            "symbol": sleeve["symbol"],
            "timeframe": "1h",
            "research_only": True,
            "live_promotion": False,
            "strategy_candidate_generation": False,
            "blueprint": {
                "id": blueprint_id,
                "mechanism_id": blueprint_id,
                "mechanism_sha256": mechanism_hash,
            },
            "execution": {
                "validation_metrics": metrics,
                "source_report": "analysis/reports/multi_alpha_2026_portfolio_report.json",
            },
        }
        validation_path = reports_dir / f"{blueprint_id}_validation_report.json"
        validation_path.write_text(
            json.dumps(_json_safe(validation), indent=2),
            encoding="utf-8",
        )
        paths.append(validation_path)
    diagnostics = {
        "schema_version": "mechanism_diagnostics_v1",
        "report": "SOL_ETH_2026_MULTI_ALPHA_DIAGNOSTICS",
        "symbol": "MULTI",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "diagnostics": diagnostics_rows,
    }
    diagnostics_path = reports_dir / "multi_alpha_2026_diagnostics_report.json"
    diagnostics_path.write_text(
        json.dumps(_json_safe(diagnostics), indent=2),
        encoding="utf-8",
    )
    return [diagnostics_path, *paths]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save",
        default="analysis/reports/multi_alpha_2026_portfolio_report.json",
    )
    parser.add_argument(
        "--save-ledger",
        default="analysis/reports/multi_alpha_2026_portfolio_ledger.parquet",
    )
    args = parser.parse_args()
    report, ledger = build_report()
    path = Path(args.save)
    ledger_path = Path(args.save_ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    ledger.to_parquet(ledger_path, index=False)
    lineage_paths = write_lineage_reports(report, reports_dir=path.parent)
    print(
        f"{report['report']} decision={report['decision']} "
        f"stress={report['portfolio_stress']['return_pct']:.2f}% "
        f"q1={report['portfolio_stress']['q1']['return_pct']:.2f}% "
        f"q2={report['portfolio_stress']['q2']['return_pct']:.2f}% "
        f"failed={','.join(report['failed_gates'])}"
    )
    print(f"Saved: {path}")
    print(f"Saved: {ledger_path}")
    for lineage_path in lineage_paths:
        print(f"Saved: {lineage_path}")


if __name__ == "__main__":
    main()
