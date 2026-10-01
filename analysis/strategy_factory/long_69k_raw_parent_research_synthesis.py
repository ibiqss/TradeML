# -*- coding: utf-8 -*-
"""Evidence synthesis for the immutable 69k LONG parent research program."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "analysis/reports"
OUTPUT = REPORTS / "long_69k_raw_parent_research_synthesis_20260901.json"
MARKDOWN = REPORTS / "long_69k_raw_parent_research_synthesis_20260901.md"


def _load(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def run() -> dict[str, Any]:
    audit = _load("long_69k_raw_parent_economic_leak_audit_20260831.json")
    exit_screen = _load("long_69k_raw_parent_exit_hypothesis_screen_20260831.json")
    context_exit = _load("long_69k_raw_parent_context_gated_exit_screen_20260831.json")
    transition_exit = _load("long_69k_raw_parent_state_transition_exit_screen_20260831.json")
    h48_trace = _load("long_69k_eth_h48_flow_extension_raw_replay_20260831.json")
    five_minute_tail = _load("long_69k_raw_parent_5m_tail_autopsy_20260901.json")
    five_minute_exit = _load("long_69k_raw_parent_5m_invalidation_screen_20260901.json")
    five_minute_entry = _load("long_69k_raw_parent_5m_entry_context_autopsy_20260901.json")
    pullback_entry = _load("long_69k_raw_parent_5m_pullback_entry_screen_20260901.json")
    scheduler_lockbox = _load("long_50k_rolling_loss_window_lockbox_730d_20260829.json")
    entry = _load("long_69k_parent_entry_maturation_20260831.json")
    entry_flow = _load("long_69k_parent_entry_confirmation_screen_20260831.json")
    entry_absorption = _load("long_69k_parent_absorption_entry_screen_20260831.json")
    reconstruction = _load("long_69k_parent_reconstruction_20260831.json")

    core = audit["canonical"]["full"]
    families = audit["path_family_attribution"]
    late_win = families["LATE_CONTINUATION_WINNER"]["net_bps"]
    recovery_win = families["RECOVERY_WINNER"]["net_bps"]
    principal_winner_share = (late_win + recovery_win) / core["gross_win_bps"]
    loss_family_bps = {
        name: item["net_bps"] for name, item in families.items() if item["net_bps"] < 0
    }

    axes = [
        {
            "number": 1, "name": "Parent alpha contract", "status": "COMPLETE_FROZEN",
            "decision": "Use only the reconstructed 250-trade ledger as comparator.",
            "evidence": {"trades": core["trade_count"], "net_bps": core["net_bps"], "pf": core["profit_factor"], "parity": reconstruction["decision"]["status"]},
        },
        {
            "number": 2, "name": "Signal to entry", "status": "COMPLETE_KEEP_N_PLUS_5",
            "decision": "Keep closed N signal to N+5 open. Simple latency, binary flow/absorption and 5m pullback/fallback entries do not improve the economic core consistently.",
            "evidence": {
                "latency_screen_status": entry["decision"]["status"],
                "positive_flow_delta_vs_core_bps": entry_flow["results"][1]["delta_vs_baseline_bps"],
                "seller_flow_delta_vs_core_bps": entry_absorption["results"][1]["delta_vs_baseline_bps"],
                "five_minute_pullback_decision": pullback_entry["decision"],
            },
        },
        {
            "number": 3, "name": "Regime and context selection", "status": "COMPLETE_KEEP_EXISTING_CONTEXT",
            "decision": "Do not add a generic context veto. Current trigger-time OI/flow/funding dimensions and 5m pre-entry context failed stable incremental-net tests.",
            "evidence": {"context_screens": context_exit["tested_screen_count"], "eligible_pre_lockbox": context_exit["eligible_pre_lockbox_count"], "decision": context_exit["decision"]["status"]},
        },
        {
            "number": 4, "name": "Coin differences and overlap", "status": "COMPLETE_ASYMMETRIC_EXECUTION",
            "decision": "Keep all three positive contributors, but preserve coin-specific horizon behaviour. BTC is weaker; ETH is an H48 engine; SOL's selected H96 cohort is exceptional.",
            "evidence": audit["coin_attribution"],
        },
        {
            "number": 5, "name": "Parent exit and horizon", "status": "COMPLETE_KEEP_CAUSAL_H48_H96_MIX",
            "decision": "Do not replace the source mix with a fixed horizon, generic extension, shortening or H48 partial realization.",
            "evidence": {
                "partial_h48": audit["partial_realization_on_source_h96"],
                "source_cohort_deltas": audit["source_cohort_horizon_deltas"],
                "oracle_warning": audit["horizon_diagnostics"]["oracle_ceiling_not_causal"],
            },
        },
        {
            "number": 6, "name": "Structural invalidation and stop", "status": "RESEARCH_EXHAUSTED_FOR_ALPHA_EXIT",
            "decision": "No current 1h/5m path-only, context-gated or state-transition early exit survives. Catastrophe protection must be evaluated as risk insurance, not claimed as alpha.",
            "evidence": {"path_exit": exit_screen["decision"]["status"], "context_exit": context_exit["decision"]["status"],
                         "state_transition_exit": transition_exit["decision"], "five_minute_exit": five_minute_exit["decision"]},
        },
        {
            "number": 7, "name": "Profit realization", "status": "COMPLETE_KEEP_SOURCE_REALIZATION",
            "decision": "Visible giveback is not executable alpha: generic partials, profit-collapse exits and post-exit extension reduce net or fail time splits. Keep source realization unchanged.",
            "evidence": {
                "top20_giveback_bps": audit["top_leaks"]["top_20_winner_giveback_bps"],
                "top20_realized_bps": audit["top_leaks"]["top_20_winner_realized_bps"],
                "principal_winner_share": principal_winner_share,
            },
        },
        {
            "number": 8, "name": "Add integration", "status": "OUTSIDE_RAW_CORE_FROZEN",
            "decision": "No add changes in raw-parent research. Re-open only after parent execution contract is frozen; add must have separate risk and validation ledger.",
            "evidence": {"raw_parent_adds": False},
        },
        {
            "number": 9, "name": "Realism and validation", "status": "CORE_PARITY_AND_SCHEDULER_LOCKBOX_PASS",
            "decision": "The core is exactly reconstructed and the current loss-window scheduler beats the train-selected alternative on the read-only lockbox. Every future overlay still requires raw replay.",
            "evidence": {"reconstruction": reconstruction["parity"], "scheduler_current": scheduler_lockbox["current_48_48"],
                         "scheduler_train_selected": scheduler_lockbox["selected_by_train_tune"]},
        },
    ]

    payload = {
        "schema_version": "long_69k_raw_parent_research_synthesis_v2",
        "report": "LONG_69K_RAW_PARENT_RESEARCH_SYNTHESIS",
        "research_only": True,
        "canonical": core,
        "economics": {
            "worst20_loss_share": audit["top_leaks"]["worst_20_share_of_gross_loss"],
            "principal_winner_share": principal_winner_share,
            "loss_family_net_bps": loss_family_bps,
        },
        "nine_axes": axes,
        "validated_conclusions": [
            "The frozen parent is already a high-PF positive alpha; its main edge depends on allowing recovery and late continuation.",
            "Generic early exits, context-gated exits, H96 partial realization and blanket post-exit extension all reduce net.",
            "The H48/H96 selector is a material part of alpha, especially SOL H96 and BTC H96 cohorts.",
            "BTC contributes positively but is economically weaker than ETH and SOL; this supports differentiated execution, not removal.",
            "The apparent ETH H48-to-H84 flow trace reverses from positive paired delta to negative raw-scheduler delta and is rejected.",
            "The complete 5m archive covers all 2,248 causal checkpoints without a gap, but executable 5m invalidation and pullback-entry rules fail train+tune stability.",
        ],
        "next_preregistered_work": [
            {"priority": 1, "hypothesis": "Separate add/risk-budget integration",
             "scope": "Parent remains immutable; Add1 gets its own entry, stop, horizon, fees and exposure ledger.",
             "required_test": "Wallet/margin replay, global risk cap, shifted/random timing, walk-forward and raw scheduler parity."},
            {"priority": 2, "hypothesis": "Forward shadow calibration",
             "scope": "Measure live signal/entry/exit parity and regime drift without changing the frozen parent.",
             "required_test": "No promotion; compare realized shadow path with the exact backtest contract."},
        ],
        "rejected_traces": {
            "eth_h48_flow_extension": {
                "paired_trace_was_positive": True,
                "raw_scheduler_delta_bps": h48_trace["selected_trace"]["delta_vs_core_bps"],
                "raw_pf": h48_trace["selected_trace"]["summary"]["pf"],
                "raw_dd_bps": h48_trace["selected_trace"]["summary"]["dd_bps"],
                "decision": h48_trace["decision"]["status"],
            },
            "state_transition_exit": transition_exit["decision"],
            "five_minute_invalidation": five_minute_exit["decision"],
            "five_minute_pullback_entry": pullback_entry["decision"],
        },
        "five_minute_coverage": {"checkpoint_rows": five_minute_tail["rows"], "missing": five_minute_tail["missing_checkpoint_count"],
                                 "entry_rows": five_minute_entry["rows"], "entry_missing": len(five_minute_entry["missing"])},
        "decision": "RAW_PARENT_RESEARCH_COMPLETE_KEEP_69K_CORE_FROZEN",
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# LONG 69k Raw Parent — Research Synthesis",
        "",
        f"Ham core: **{core['trade_count']} işlem, {core['net_bps']:+,.1f} bps, PF {core['profit_factor']:.2f}, DD {core['max_drawdown_bps']:,.1f} bps**.",
        f"Worst 20 loss brüt kaybın **%{100 * audit['top_leaks']['worst_20_share_of_gross_loss']:.1f}**'ini; recovery + late-continuation winner'lar brüt kazancın **%{100 * principal_winner_share:.1f}**'ini taşıyor.",
        "",
        "| # | Katman | Durum | Karar |",
        "|---:|---|---|---|",
    ]
    for axis in axes:
        lines.append(f"| {axis['number']} | {axis['name']} | `{axis['status']}` | {axis['decision']} |")
    lines.extend(["", "## Sonraki deney sırası", ""])
    for item in payload["next_preregistered_work"]:
        lines.append(f"{item['priority']}. **{item['hypothesis']}** — {item['scope']} {item['required_test']}")
    lines.extend(["", "## Ana karar", "", f"`{payload['decision']}`", ""])
    MARKDOWN.write_text("\n".join(lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({"decision": result["decision"], "output": str(OUTPUT), "markdown": str(MARKDOWN)}, indent=2, ensure_ascii=False))
