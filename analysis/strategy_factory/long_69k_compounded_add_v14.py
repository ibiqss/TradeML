# -*- coding: utf-8 -*-
"""Wallet-level compound replay for the frozen LONG and its add overlay.

This is deliberately separate from the bps research reports.  A report row's
``combined_net_bps`` is the PnL of the parent notional plus any add notional;
it is not multiplied by the total exposure a second time.  Here the parent
notional is sized from the current wallet, total margin is reserved for the
active exposure, and realised PnL is added back to the wallet after each exit.

The replay is research-only.  It is not an exchange liquidation simulator:
the source V5 ledger has final trade returns, not an intrabar margin path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_69k_maximum_monetization_research import _build_trade_rows  # noqa: E402


VERSION = "long_69k_compounded_add_v14"
INITIAL_EQUITY_USD = 100.0
DEFAULT_LEVERAGE = 10.0
DEFAULT_BASE_MARGIN_PCT = 5.0
V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
V13_LEDGER = ROOT / "analysis/reports/long_69k_parent_loss_add_gate_v13_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_compounded_add_v14_100usd_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_compounded_add_v14_ledger_100usd_20260830.csv"


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def _load_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not V5_LEDGER.exists():
        raise FileNotFoundError(V5_LEDGER)
    v5 = pd.read_csv(V5_LEDGER)
    base = v5[v5["experiment"].astype(str) == "bar0_add125x_base"].copy()
    if len(base) != 250:
        raise RuntimeError(f"expected 250 V5 base rows, got {len(base)}")
    if not V13_LEDGER.exists():
        raise FileNotFoundError(V13_LEDGER)
    v13 = pd.read_csv(V13_LEDGER)
    gate = v13[v13["tolerance_bps"].isin([0.0, -50.0])].copy()
    if len(gate) != 500:
        raise RuntimeError(f"expected 500 V13 gate rows, got {len(gate)}")
    # The monetization ledger intentionally stores the parent exit index but
    # not its timestamp.  Recover the canonical timestamps from the frozen
    # trade builder rather than guessing a calendar interval.
    trades, _, _ = _build_trade_rows()
    time_map = {str(row["trade_id"]): (str(row["entry_time"]), str(row["exit_time"])) for row in trades}
    for frame in (base, gate):
        frame["entry_time"] = frame["trade_id"].map(lambda value: time_map.get(str(value), (None, None))[0])
        frame["exit_time"] = frame["trade_id"].map(lambda value: time_map.get(str(value), (None, None))[1])
        if frame["exit_time"].isna().any():
            raise RuntimeError("canonical timestamp missing for a source trade")
    return base, gate


def _event_time(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if value is None or str(value) == "nan":
        raise RuntimeError(f"missing {key} for {row.get('trade_id')}")
    return str(value)


def _replay(
    rows: pd.DataFrame,
    *,
    name: str,
    mode: str,
    leverage: float,
    base_margin_pct: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ordered_rows = rows.sort_values(["entry_time", "exit_index", "trade_id"]).to_dict(orient="records")
    events: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in ordered_rows:
        entry_time = _event_time(row, "entry_time")
        exit_time = _event_time(row, "exit_time")
        events.setdefault(entry_time, {"entries": [], "exits": []})["entries"].append(row)
        events.setdefault(exit_time, {"entries": [], "exits": []})["exits"].append(row)

    cash = INITIAL_EQUITY_USD
    peak_equity = cash
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    max_exposure = 0.0
    skipped = 0
    open_positions: dict[str, dict[str, Any]] = {}
    curve: list[dict[str, Any]] = [{"time": "initial", "equity": cash, "cash": cash, "open_margin": 0.0}]
    closed: list[dict[str, Any]] = []

    for event_time in sorted(events):
        group = events[event_time]
        # Release first so an exit and entry on the same timestamp can reuse
        # the same wallet cash deterministically.
        for row in sorted(group["exits"], key=lambda item: str(item["trade_id"])):
            trade_id = str(row["trade_id"])
            position = open_positions.pop(trade_id, None)
            if position is None:
                continue
            pnl = position["base_notional"] * position["return_bps"] / 10000.0
            cash += position["margin"] + pnl
            equity_after = cash + sum(item["margin"] for item in open_positions.values())
            closed.append(
                {
                    "trade_id": trade_id,
                    "symbol": str(row.get("symbol", "")),
                    "entry_time": position["entry_time"],
                    "exit_time": event_time,
                    "base_margin_usd": position["base_margin"],
                    "margin_usd": position["margin"],
                    "base_notional_usd": position["base_notional"],
                    "exposure_factor": position["exposure_factor"],
                    "leverage": leverage,
                    "return_bps": position["return_bps"],
                    "pnl_usd": pnl,
                    "equity_after_usd": equity_after,
                    "mode": mode,
                }
            )

        for row in sorted(group["entries"], key=lambda item: str(item["trade_id"])):
            trade_id = str(row["trade_id"])
            if trade_id in open_positions:
                skipped += 1
                continue
            blocked = bool(row.get("add_blocked", False)) if mode == "causal_gate" else False
            exposure_factor = 1.0 if mode == "core" or blocked else 2.25
            return_bps = _finite(row.get("parent_net_return_bps")) if mode == "core" else _finite(row.get("combined_net_bps"))
            base_margin = cash * (base_margin_pct / 100.0)
            margin = base_margin * exposure_factor
            if margin <= 0.0 or margin > cash:
                skipped += 1
                continue
            cash -= margin
            base_notional = base_margin * leverage
            open_positions[trade_id] = {
                "entry_time": _event_time(row, "entry_time"),
                "base_margin": base_margin,
                "margin": margin,
                "base_notional": base_notional,
                "exposure_factor": exposure_factor,
                "return_bps": return_bps,
            }
            max_exposure = max(max_exposure, base_notional * exposure_factor / max(cash + margin, 1e-12))

        equity = cash + sum(item["margin"] for item in open_positions.values())
        peak_equity = max(peak_equity, equity)
        dd_usd = peak_equity - equity
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_dd_pct = max(max_dd_pct, (dd_usd / peak_equity * 100.0) if peak_equity else 0.0)
        curve.append({"time": event_time, "equity": equity, "cash": cash, "open_margin": sum(item["margin"] for item in open_positions.values())})

    final_equity = cash + sum(item["margin"] for item in open_positions.values())
    return (
        {
            "name": name,
            "mode": mode,
            "initial_equity_usd": INITIAL_EQUITY_USD,
            "final_equity_usd": final_equity,
            "net_profit_usd": final_equity - INITIAL_EQUITY_USD,
            "total_return_pct": (final_equity / INITIAL_EQUITY_USD - 1.0) * 100.0,
            "closed_trade_count": len(closed),
            "skipped_trade_count": skipped,
            "max_closed_equity_drawdown_usd": max_dd_usd,
            "max_closed_equity_drawdown_pct": max_dd_pct,
            "peak_exposure_multiple": max_exposure,
            "leverage": leverage,
            "base_margin_allocation_pct": base_margin_pct,
            "compound_basis": "base parent notional; combined bps already includes add contribution",
            "intrabar_liquidation_simulated": False,
            "equity_curve": curve,
        },
        closed,
    )


def run(*, leverage: float = DEFAULT_LEVERAGE, base_margin_pct: float = DEFAULT_BASE_MARGIN_PCT) -> tuple[dict[str, Any], pd.DataFrame]:
    if leverage <= 0 or base_margin_pct <= 0 or base_margin_pct > 100:
        raise ValueError("leverage must be positive and base_margin_pct must be in (0, 100]")
    base, gate = _load_rows()
    gate_0 = gate[gate["tolerance_bps"] == 0.0].copy()
    gate_m50 = gate[gate["tolerance_bps"] == -50.0].copy()
    scenarios: list[tuple[str, str, pd.DataFrame]] = [
        ("core_1x", "core", base),
        ("unconditional_add_2p25x", "unconditional_add", base),
        ("causal_gate_0bps", "causal_gate", gate_0),
        ("causal_gate_m50bps", "causal_gate", gate_m50),
    ]
    results: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    for name, mode, source in scenarios:
        summary, closed = _replay(source, name=name, mode=mode, leverage=leverage, base_margin_pct=base_margin_pct)
        results.append(summary)
        ledger_rows.extend(closed)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_COMPOUNDED_ADD_WALLET_REPLAY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "assumptions": {
            "initial_equity_usd": INITIAL_EQUITY_USD,
            "leverage": leverage,
            "base_margin_allocation_pct": base_margin_pct,
            "unconditional_total_exposure_factor": 2.25,
            "causal_gate": "add is blocked when parent mark PnL <= tolerance; blocked rows reserve only 1.0x margin",
            "compound": "margin allocation is recomputed from available cash at each entry; realised PnL compounds after exit",
            "overlap": "cross-symbol positions reserve independent margin; exits are processed before same-time entries",
            "liquidation": "not simulated; source ledger lacks intrabar maintenance-margin path",
        },
        "sources": {
            "v5_ledger": str(V5_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "v5_ledger_sha256": _sha256(V5_LEDGER),
            "v13_gate_ledger": str(V13_LEDGER.relative_to(ROOT)).replace("\\", "/"),
            "v13_gate_ledger_sha256": _sha256(V13_LEDGER),
        },
        "results": results,
        "interpretation": "The unconditional add is a 2.25x exposure benchmark, not independent alpha. The causal parent-loss gates are risk overlays; compare them at identical wallet assumptions.",
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, pd.DataFrame(ledger_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leverage", type=float, default=DEFAULT_LEVERAGE)
    parser.add_argument("--base-margin-pct", type=float, default=DEFAULT_BASE_MARGIN_PCT)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, ledger = run(leverage=args.leverage, base_margin_pct=args.base_margin_pct)
    report_path = Path(args.save).resolve()
    ledger_path = Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"] = {"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "row_count": len(ledger), "sha256": _sha256(ledger_path)}
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "ledger": str(ledger_path), "results": [{"name": x["name"], "final_equity_usd": x["final_equity_usd"], "total_return_pct": x["total_return_pct"], "max_closed_equity_drawdown_pct": x["max_closed_equity_drawdown_pct"], "closed_trade_count": x["closed_trade_count"]} for x in report["results"]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
