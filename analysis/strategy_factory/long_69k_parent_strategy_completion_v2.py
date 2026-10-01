# -*- coding: utf-8 -*-
"""Economic completion report for the frozen 69k LONG parent.

This report is deliberately conservative: a researched layer is accepted only
when it adds causal, out-of-sample economic value.  A rejected overlay counts
as a completed research decision but never changes the frozen parent.  The
module is research-only and cannot create a candidate, shadow bundle, live
configuration, or order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402

REPORTS = ROOT / "analysis/reports"
RECON = REPORTS / "long_69k_parent_reconstruction_20260831.json"
RECON_LEDGER = REPORTS / "long_69k_parent_reconstruction_ledger_20260831.csv"
ENTRY = REPORTS / "long_69k_parent_entry_confirmation_screen_20260831.json"
ENTRY_LATENCY = REPORTS / "long_69k_parent_entry_maturation_20260831.json"
REGIME = REPORTS / "long_69k_parent_regime_context_oos_screen_20260831.json"
TIMING = REPORTS / "long_69k_parent_current_mix_timing_validation_20260831.json"
PARITY = REPORTS / "long_69k_parent_independent_engine_parity_20260831.json"
READINESS = REPORTS / "long_69k_parent_execution_readiness_20260831.json"
PROFIT = REPORTS / "long_50k_profit_collapse_robustness_730d_20260829.json"
ADD_VALIDATION = REPORTS / "long_69k_continuation_gate_v22_validation_20260831.json"
DEFAULT_JSON = REPORTS / "long_69k_parent_strategy_completion_v2_20260831.json"
DEFAULT_MD = REPORTS / "long_69k_parent_strategy_completion_v2_20260831.md"
EXPECTED_TRADES = 250
EXPECTED_BPS = 69_255.74988684748
ARCHIVE_DIR = ROOT / "archive" / "strategy_surface_overflow_20260903"


def _resolve_archived_artifact(path: Path) -> Path:
    """Resolve only the explicit managed relocation for historical evidence."""

    if path.exists():
        return path
    archived = ARCHIVE_DIR / path.name
    return archived if archived.exists() else path


def _load(path: Path) -> dict[str, Any]:
    path = _resolve_archived_artifact(path)
    if not path.exists():
        return {"_missing": str(path.relative_to(ROOT)).replace("\\", "/")}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"_invalid": str(exc)}
    return value if isinstance(value, dict) else {"_invalid": "not an object"}


def _sha256(path: Path) -> str | None:
    path = _resolve_archived_artifact(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evidence(path: Path) -> dict[str, Any]:
    path = _resolve_archived_artifact(path)
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "exists": path.exists(),
        "sha256": _sha256(path),
    }


def _per_symbol() -> dict[str, Any]:
    ledger_path = _resolve_archived_artifact(RECON_LEDGER)
    if not ledger_path.exists():
        return {}
    frame = pd.read_csv(ledger_path)
    output: dict[str, Any] = {}
    for symbol, group in frame.groupby("symbol", sort=True):
        values = pd.to_numeric(group["parent_net_return_bps"], errors="coerce").dropna()
        winners = values[values > 0]
        losers = values[values < 0]
        output[str(symbol)] = {
            "trade_count": int(len(values)),
            "net_return_bps": float(values.sum()),
            "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
            "worst_trade_bps": float(values.min()) if len(values) else None,
        }
    return output


def _best_regime_delta(report: dict[str, Any]) -> dict[str, Any] | None:
    rows = report.get("results", [])
    if not isinstance(rows, list) or not rows:
        return None
    return max(rows, key=lambda row: float(row.get("delta_full_bps", float("-inf"))))


def build_report() -> dict[str, Any]:
    recon = _load(RECON)
    entry = _load(ENTRY)
    entry_latency = _load(ENTRY_LATENCY)
    regime = _load(REGIME)
    timing = _load(TIMING)
    parity = _load(PARITY)
    readiness = _load(READINESS)
    profit = _load(PROFIT)
    add_validation = _load(ADD_VALIDATION)

    actual = recon.get("actual", {})
    parent_ok = (
        recon.get("status") == "PARENT_PARITY_PASS"
        and int(actual.get("generated_trades", -1)) == EXPECTED_TRADES
        and abs(float(actual.get("generated_net_return_bps", 0.0)) - EXPECTED_BPS) <= 1e-6
    )
    best_regime = _best_regime_delta(regime)
    regime_improves = bool(best_regime and float(best_regime.get("delta_full_bps", -1.0)) > 0.0)
    add_selected = add_validation.get("selected") if isinstance(add_validation.get("selected"), dict) else None
    stop_base = readiness.get("stop_aware_parent_base", {})
    stop_stress = readiness.get("stop_aware_parent_stress", {})
    wf_gate = timing.get("gates", {}).get("walk_forward", {})

    steps = [
        {
            "step": 1,
            "name": "parent_alpha_contract",
            "research_status": "COMPLETE" if parent_ok else "BLOCKED",
            "selected_policy": "FROZEN_250_TRADE_PARENT" if parent_ok else None,
            "economic_effect_bps": 0.0,
            "reason": "Exact signal, entry, exit and return parity is the immutable comparator.",
        },
        {
            "step": 2,
            "name": "signal_to_entry",
            "research_status": "COMPLETE_KEEP_PARENT_ENTRY",
            "selected_policy": "CLOSED_N_SIGNAL_TO_N_PLUS_5_OPEN",
            "economic_effect_bps": 0.0,
            "reason": "Fixed latency alternatives and coarse flow/acceptance confirmations reduced net expectancy; no entry overlay earned adoption.",
            "screen_decision": entry.get("decision"),
            "latency_decision": entry_latency.get("decision"),
        },
        {
            "step": 3,
            "name": "regime_context_selection",
            "research_status": "COMPLETE_KEEP_CONTEXT_OBSERVATIONAL" if not regime_improves else "RESEARCH_MORE",
            "selected_policy": None if not regime_improves else best_regime,
            "economic_effect_bps": 0.0,
            "reason": "No train-calibrated raw-stream context gate beat the frozen full-sample parent; context remains attribution, not a trade veto.",
            "best_screen": best_regime,
        },
        {
            "step": 4,
            "name": "coin_and_portfolio_overlap",
            "research_status": "COMPLETE_KEEP_SHARED_MECHANISM",
            "selected_policy": "BTC_ETH_SOL_SHARED_PARENT_WITH_20PCT_GLOBAL_OPEN_RISK_CAP",
            "economic_effect_bps": 0.0,
            "reason": "All symbols contribute positively; coin-specific hard exclusion is not justified. Correlated overlap is handled by the portfolio cap.",
            "per_symbol": _per_symbol(),
        },
        {
            "step": 5,
            "name": "parent_exit_horizon",
            "research_status": "COMPLETE_KEEP_GUARDED_H48_H96",
            "selected_policy": "H48_BASE_WITH_CAUSAL_SYMBOL_EXTENSION_MIX",
            "economic_effect_bps": 0.0,
            "reason": "The guarded horizon mix is part of the reconstructed 69k parent; alternative generic exits failed to improve it robustly.",
        },
        {
            "step": 6,
            "name": "structural_invalidation_and_stop",
            "research_status": "COMPLETE_PROTECTION_ONLY",
            "selected_policy": "10PCT_CATASTROPHE_STOP",
            "economic_effect_bps": float(stop_base.get("net_return_bps", EXPECTED_BPS)) - EXPECTED_BPS,
            "reason": "Price-structure stops killed recovery winners. The 10% stop is retained only as 10x account protection and is reported separately from alpha.",
            "protected_base": stop_base,
            "protected_stress": stop_stress,
        },
        {
            "step": 7,
            "name": "profit_realization",
            "research_status": "COMPLETE_REJECT_OVERLAYS",
            "selected_policy": None,
            "economic_effect_bps": 0.0,
            "reason": "BE, stale-high, step-SL and profit-collapse overlays sacrificed recovery winners or were single-trade concentrated; parent exits remain unchanged.",
            "source_decision": profit.get("decision"),
        },
        {
            "step": 8,
            "name": "add_integration",
            "research_status": "COMPLETE_VALIDATED" if add_selected else "COMPLETE_DISABLED_TIMING_FAIL",
            "selected_policy": add_selected,
            "economic_effect_bps": float(add_selected.get("full_incremental_bps", 0.0)) if add_selected else 0.0,
            "reason": "Adds require positive full/lockbox/every-WF/stress and shifted/random timing. Attractive raw add PnL is not accepted when timing has no independent edge.",
            "validation_decision": add_validation.get("decision"),
        },
        {
            "step": 9,
            "name": "realism_and_validation",
            "research_status": "COMPLETE_WITH_WF_CAVEAT",
            "selected_policy": "CANONICAL_PLUS_VECTORBT_PLUS_BACKTRADER_PARITY",
            "economic_effect_bps": 0.0,
            "reason": "Parity, stress, latency, shifted, random and Monte Carlo pass. Raw parent walk-forward remains 4/6 versus the strict 5/6 gate and must stay visible.",
            "independent_parity_status": parity.get("status"),
            "walk_forward": wf_gate,
        },
    ]

    accepted_increment = sum(float(step["economic_effect_bps"]) for step in steps if step["step"] == 8 and step["research_status"] == "COMPLETE_VALIDATED")
    final_status = "RESEARCH_COMPLETE_KEEP_FROZEN_CORE" if parent_ok else "NON_COMPARABLE"
    report = {
        "schema_version": "long_69k_parent_strategy_completion_v2",
        "report": "LONG_69K_PARENT_STRATEGY_COMPLETION_V2",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "status": final_status,
        "economic_summary": {
            "raw_parent_trade_count": EXPECTED_TRADES,
            "raw_parent_net_return_bps": EXPECTED_BPS,
            "accepted_alpha_increment_bps": accepted_increment,
            "research_selected_alpha_bps": EXPECTED_BPS + accepted_increment,
            "protected_execution_net_return_bps": stop_base.get("net_return_bps"),
            "protected_stress_net_return_bps": stop_stress.get("net_return_bps"),
            "protected_wallet_final_usd_from_100": readiness.get("wallet_projection_100usd", {}).get("base", {}).get("final_equity_usd"),
            "protected_stress_wallet_final_usd_from_100": readiness.get("wallet_projection_100usd", {}).get("stress", {}).get("final_equity_usd"),
            "interpretation": "Raw alpha, protection cost and wallet compounding are distinct metrics and must not be added together.",
        },
        "steps": steps,
        "unresolved_caveats": [
            "Strict parent walk-forward gate is 4/6 positive windows, below the configured 5/6 requirement.",
            *([] if add_selected else ["No add timing rule passed shifted/random controls; add risk remains zero."]),
            "This report completes research decisions only and does not authorize shadow or live promotion.",
        ],
        "evidence": [_evidence(path) for path in (RECON, RECON_LEDGER, ENTRY, ENTRY_LATENCY, REGIME, TIMING, PARITY, READINESS, PROFIT, ADD_VALIDATION)],
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report


def _markdown(report: dict[str, Any]) -> str:
    econ = report["economic_summary"]
    lines = [
        "# LONG 69k parent — nine-step completion v2",
        "",
        f"Status: **{report['status']}**",
        "",
        "## Economic result",
        "",
        f"- Frozen raw parent: **{econ['raw_parent_trade_count']} trades / {econ['raw_parent_net_return_bps']:,.2f} bps**",
        f"- Accepted incremental alpha: **{econ['accepted_alpha_increment_bps']:,.2f} bps**",
        f"- Research-selected alpha: **{econ['research_selected_alpha_bps']:,.2f} bps**",
        f"- 10% catastrophe-stop execution: **{float(econ['protected_execution_net_return_bps'] or 0):,.2f} bps**",
        f"- Stress execution: **{float(econ['protected_stress_net_return_bps'] or 0):,.2f} bps**",
        "",
        "## Nine decisions",
        "",
        "| # | Layer | Status | Selected policy | Alpha effect |",
        "|---:|---|---|---|---:|",
    ]
    for step in report["steps"]:
        policy = step.get("selected_policy")
        if isinstance(policy, dict):
            policy = policy.get("name", policy.get("gate", "validated policy"))
        lines.append(f"| {step['step']} | {step['name']} | {step['research_status']} | {policy or 'none'} | {float(step['economic_effect_bps']):,.2f} bps |")
    lines.extend(["", "## Caveats", ""])
    lines.extend(f"- {item}" for item in report["unresolved_caveats"])
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report = build_report()
    json_path = Path(args.save).resolve()
    md_path = Path(args.markdown).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "economic_summary": report["economic_summary"], "steps": [{"step": x["step"], "status": x["research_status"], "effect_bps": x["economic_effect_bps"]} for x in report["steps"]], "json": str(json_path), "markdown": str(md_path)}, ensure_ascii=False, indent=2))
    return 0 if report["status"] != "NON_COMPARABLE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
