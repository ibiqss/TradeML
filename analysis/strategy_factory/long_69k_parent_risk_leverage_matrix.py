# -*- coding: utf-8 -*-
"""Independent risk-per-trade x leverage matrix for the frozen LONG parent.

Adds are excluded.  Risk means wallet loss at the declared catastrophe stop;
leverage only changes margin capacity.  Each cell is a chronological compound
replay with reserved cross-symbol margin and a three-trade open-risk budget.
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
from analysis.strategy_factory.long_69k_parent_portfolio_frontier import (  # noqa: E402
    _parent_only,
    _replay,
)
from analysis.strategy_factory.long_69k_risk_sized_compound_v18 import _prepare_rows  # noqa: E402


VERSION = "long_69k_parent_risk_leverage_matrix_v1"
STOP_PCT = 6.0
RISK_GRID_PCT = tuple(float(value) for value in range(1, 11))
LEVERAGE_GRID = tuple(float(value) for value in range(1, 11))
DEFAULT_JSON = ROOT / "analysis/reports/long_69k_parent_risk_leverage_matrix_v1_20260901.json"
DEFAULT_CSV = ROOT / "analysis/reports/long_69k_parent_risk_leverage_matrix_v1_20260901.csv"
DEFAULT_MD = ROOT / "analysis/reports/long_69k_parent_risk_leverage_matrix_v1_20260901.md"


def _matrix(frame: pd.DataFrame, value: str, digits: int = 2) -> dict[str, dict[str, float]]:
    pivot = frame.pivot(index="trade_risk_pct", columns="leverage", values=value).sort_index().sort_index(axis=1)
    return {
        f"risk_{int(risk)}pct": {f"lev_{int(leverage)}x": round(float(result), digits) for leverage, result in row.items()}
        for risk, row in pivot.iterrows()
    }


def _markdown_table(frame: pd.DataFrame, value: str, *, money: bool = False) -> str:
    pivot = frame.pivot(index="trade_risk_pct", columns="leverage", values=value).sort_index().sort_index(axis=1)
    headers = ["Risk"] + [f"{int(value)}x" for value in pivot.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---:|" * len(headers)]
    for risk, row in pivot.iterrows():
        values = []
        for item in row:
            if money:
                values.append(f"${float(item):,.0f}")
            else:
                values.append(f"{float(item):.2f}%")
        lines.append("| " + " | ".join([f"{int(risk)}%", *values]) + " |")
    return "\n".join(lines)


def _highest_equity_lowest_leverage(frame: pd.DataFrame) -> pd.Series:
    """Return the least-levered row within floating-point tolerance of max."""

    maximum = float(frame["final_equity_usd"].max())
    tolerance = max(1e-8, abs(maximum) * 1e-10)
    near_maximum = frame[frame["final_equity_usd"] >= maximum - tolerance]
    return near_maximum.sort_values(["leverage", "max_closed_equity_dd_pct"], ascending=[True, True]).iloc[0]


def run() -> tuple[dict[str, Any], pd.DataFrame, str]:
    prepared, _, diagnostics = _prepare_rows(parent_stop_pct=STOP_PCT / 100.0)
    trades = _parent_only(prepared)
    results: list[dict[str, Any]] = []
    for risk_pct in RISK_GRID_PCT:
        # The frozen parent has at most three simultaneous positions.  Keeping
        # this budget proportional lets leverage/margin, rather than an
        # unrelated fixed cap, determine whether the requested trade risk fits.
        global_cap_pct = risk_pct * 3.0
        for leverage in LEVERAGE_GRID:
            results.append(
                _replay(
                    trades,
                    leverage=leverage,
                    trade_risk_pct=risk_pct,
                    stop_pct=STOP_PCT,
                    global_open_risk_cap_pct=global_cap_pct,
                )
            )
    frame = pd.DataFrame(results).sort_values(["trade_risk_pct", "leverage"], kind="stable").reset_index(drop=True)
    best = _highest_equity_lowest_leverage(frame).to_dict()
    efficient: list[dict[str, Any]] = []
    for dd_limit in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0):
        eligible = frame[frame["max_closed_equity_dd_pct"] <= dd_limit]
        if eligible.empty:
            efficient.append({"dd_limit_pct": dd_limit, "status": "NONE"})
            continue
        row = _highest_equity_lowest_leverage(eligible)
        efficient.append({"dd_limit_pct": dd_limit, "status": "FOUND", **row.to_dict()})

    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_RISK_LEVERAGE_MATRIX",
        "research_only": True,
        "adds_included": False,
        "parent_alpha_status": "FROZEN_WITH_6PCT_CATASTROPHE_STOP",
        "input_trades": len(trades),
        "input_start": min(trade["entry_time"] for trade in trades),
        "input_end": max(trade["exit_time"] for trade in trades),
        "stop_pct": STOP_PCT,
        "cost_buffer_pct": 0.4,
        "sizing_semantics": {
            "risk_per_trade": "Wallet fraction lost if the declared stop and cost buffer are realised.",
            "leverage": "Margin-efficiency ceiling; it does not multiply an already risk-sized position after capacity is sufficient.",
            "global_open_risk_cap": "Three times the requested per-trade risk because historical maximum concurrency is three.",
            "compound": "Position size is recalculated from chronological wallet equity at each entry; exits settle before same-time entries.",
        },
        "source_diagnostics": {
            "input_trades_before_scheduler": int(diagnostics["input_trades"]),
            "accepted_trades": int(diagnostics["accepted_trades"]),
            "stopped_trades": sum(int(trade["stopped"]) for trade in trades),
            "net_bps_after_stop": sum(float(trade["return_bps"]) for trade in trades),
        },
        "scenario_count": len(frame),
        "historical_maximum": best,
        "drawdown_efficient_frontier": efficient,
        "matrices": {
            "final_equity_usd": _matrix(frame, "final_equity_usd"),
            "return_pct": _matrix(frame, "return_pct"),
            "max_closed_equity_dd_pct": _matrix(frame, "max_closed_equity_dd_pct"),
            "max_open_declared_risk_pct": _matrix(frame, "max_open_declared_risk_pct"),
            "max_margin_used_pct": _matrix(frame, "max_margin_used_pct"),
            "scaled_entries": _matrix(frame, "scaled_entries", digits=0),
            "skipped_entries": _matrix(frame, "skipped_entries", digits=0),
        },
        "limitations": [
            "Closed-equity drawdown excludes intratrade mark-to-market drawdown.",
            "The 6% catastrophe stop changes 16 raw-parent outcomes and therefore is an execution overlay, not the untouched 69k ledger.",
            "Exact Binance maintenance-margin tiers and liquidation fees are not simulated.",
            "Full-sample maximisation is descriptive and is not a live-sizing approval.",
        ],
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})

    markdown = "\n".join(
        [
            "# LONG 69k Parent — Risk × Leverage Matrix",
            "",
            "Parent-only; add yok. Başlangıç cüzdanı $100. Stop %6 + maliyet tamponu %0,4.",
            "",
            "## Terminal bakiye",
            "",
            _markdown_table(frame, "final_equity_usd", money=True),
            "",
            "## Kapalı-equity maksimum drawdown",
            "",
            _markdown_table(frame, "max_closed_equity_dd_pct"),
            "",
            "## Okuma kuralı",
            "",
            "Risk, stop gerçekleştiğinde hedeflenen cüzdan kaybıdır. Kaldıraç yalnız marjin kapasitesidir; yeterli seviyeden sonra terminal bakiye plato yapar.",
            "",
            "Kapalı-equity DD intratrade mark-to-market DD değildir; sonuçlar research-only'dir.",
            "",
        ]
    )
    return report, frame, markdown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report, frame, markdown = run()
    json_path = Path(args.save).resolve()
    csv_path = Path(args.csv).resolve()
    md_path = Path(args.markdown).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    md_path.write_text(markdown, encoding="utf-8")
    report["artifacts"] = {
        "csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "markdown": str(md_path.relative_to(ROOT)).replace("\\", "/"),
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
        "historical_maximum": report["historical_maximum"],
        "drawdown_frontier": report["drawdown_efficient_frontier"],
    }, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
