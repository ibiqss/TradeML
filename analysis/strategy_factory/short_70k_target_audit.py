# -*- coding: utf-8 -*-
"""Build a read-only audit of the SHORT search against the 70k target.

The audit joins already-produced research artifacts; it never runs a
backtest, creates a candidate, writes a bundle, or changes a live/shadow
pointer.  Its purpose is to prevent recent-window or shifted results from
being mistaken for a validated full-sample SHORT mechanism.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.research_experiment import MINIMUM_CLOSED_TRADES
from analysis.strategy_factory.short_regime_scope import (
    SHORT_ACTIVE_REGIMES,
    SHORT_DECLARED_REGIMES,
    SHORT_EMPTY_SLOT_REGIMES,
    SHORT_REGIME_SCOPE_VERSION,
    SHORT_SYMBOLS,
    SHORT_TARGET_BPS,
)


REPORTS = Path("analysis/reports")
TARGET_BPS = 70_000.0


def _read(name: str) -> dict[str, Any] | None:
    path = REPORTS / name
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _summary(
    *,
    artifact: str,
    family: str,
    result: dict[str, Any],
    symbol: str | None = None,
    horizon: int | None = None,
) -> dict[str, Any]:
    pooled = result.get("pooled", {})
    full = pooled.get("full", {}) if isinstance(pooled, dict) else {}
    recent = pooled.get("recent_120d", {}) if isinstance(pooled, dict) else {}
    holdout = pooled.get("holdout", {}) if isinstance(pooled, dict) else {}
    stress = pooled.get("stress", pooled.get("stress_30bps", {})) if isinstance(pooled, dict) else {}
    gates = result.get("gates", {})
    spec = result.get("spec") if isinstance(result.get("spec"), dict) else {}
    mechanism_research = result.get("mechanism_research") if isinstance(result.get("mechanism_research"), dict) else {}
    # Some report families store the regime in the execution spec while
    # mixed-profile diagnostic reports declare it in mechanism_research (or
    # under spec.regime).  Normalize all explicit forms; never infer a regime
    # from filenames or arbitrary text.
    declared_regime = spec.get("regime_id", spec.get("regime", mechanism_research.get("regime")))
    gate_statuses = {
        str(key): value.get("status") if isinstance(value, dict) else value
        for key, value in gates.items()
    }
    trade_count = int(full.get("trade_count") or 0)
    # Older reports predate the common sample-size gate.  Derive it here so
    # stale PASS labels cannot leak into the durability summary.
    gate_statuses.setdefault(
        "minimum_closed_trades",
        "PASS" if trade_count >= MINIMUM_CLOSED_TRADES else "FAIL",
    )
    all_declared_gates_pass = all(value == "PASS" for value in gate_statuses.values())
    return {
        "artifact": artifact,
        "family": family,
        "symbol": symbol,
        "horizon_bars": horizon,
        "regime": declared_regime,
        "status": result.get("status"),
        "trade_count": trade_count,
        "full_net_bps": full.get("net_return_bps"),
        "full_pf": full.get("pf"),
        "full_max_dd_bps": full.get("max_dd_bps"),
        "recent_120d_net_bps": recent.get("net_return_bps"),
        "holdout_net_bps": holdout.get("net_return_bps"),
        "stress_net_bps": stress.get("net_return_bps"),
        "gate_statuses": gate_statuses,
        "robust_pass": bool(
            result.get("status") == "PASS"
            and all_declared_gates_pass
            and trade_count >= MINIMUM_CLOSED_TRADES
            and float(full.get("net_return_bps") or 0.0) > 0
        ),
        # Keep the research objective separate from validation quality.  A
        # full-sample number above 70k is useful discovery evidence, but it
        # must not be presented as a qualified candidate or shadow bundle.
        "target_numeric_hit": float(full.get("net_return_bps") or 0.0) >= TARGET_BPS,
        "qualified_target_hit": bool(
            result.get("status") == "PASS"
            and all_declared_gates_pass
            and trade_count >= MINIMUM_CLOSED_TRADES
            and float(full.get("net_return_bps") or 0.0) >= TARGET_BPS
            and float(holdout.get("net_return_bps") or 0.0) > 0.0
            and float(stress.get("net_return_bps") or 0.0) > 0.0
        ),
    }


def _collect() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for artifact in (
        "lowvol_downside_impulse_short_deep_v2.json",
        "lowvol_downside_persistence_short_deep_v1.json",
        "lowvol_downside_impulse_boundary_e10_s100_exit_research_20260827.json",
    ):
        doc = _read(artifact)
        if not doc:
            continue
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            family = str(mr.get("family", "unknown_short_family"))
            rows.append(_summary(artifact=artifact, family=family, result=result))

    doc = _read("short_70k_mechanism_full_1h_730d_20260830.json")
    if doc:
        for result in doc.get("full_validation", []):
            if isinstance(result, dict):
                spec = result.get("spec", {})
                rows.append(_summary(artifact="short_70k_mechanism_full_1h_730d_20260830.json", family=str(spec.get("candidate_id", "unknown")), result=result))

    doc = _read("short_70k_horizon_research_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if isinstance(result, dict):
                mr = result.get("mechanism_research", {})
                rows.append(_summary(
                    artifact="short_70k_horizon_research_1h_730d_20260830.json",
                    family=str(mr.get("family", "unknown")),
                    result=result,
                    horizon=mr.get("horizon_bars"),
                ))

    # Context-gate search is a frozen SHORT impulse family refinement.  Keep
    # it separate in the audit so its train-selected filters are visible but
    # never confused with the original core or with a promotion decision.
    doc = _read("short_70k_context_filter_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("full_validation", []):
            if isinstance(result, dict):
                mr = result.get("mechanism_research", {})
                rows.append(_summary(
                    artifact="short_70k_context_filter_search_1h_730d_20260830.json",
                    family=str(mr.get("filter", "unknown_context_filter")),
                    result=result,
                    horizon=mr.get("horizon_bars"),
                ))

    # Per-coin scout has a different (but explicit) schema, so normalize only
    # its full-sample top rows and retain controls as evidence.
    doc = _read("short_70k_per_coin_scout_730d_20260830.json")
    if doc:
        for symbol in doc.get("symbols", []):
            if not isinstance(symbol, dict):
                continue
            for result in symbol.get("top", []):
                if not isinstance(result, dict):
                    continue
                full = result.get("full", {})
                controls = result.get("controls", {})
                rows.append({
                    "artifact": "short_70k_per_coin_scout_730d_20260830.json",
                    "family": result.get("motif"),
                    "symbol": symbol.get("symbol"),
                    "horizon_bars": result.get("exit_bars"),
                    "status": result.get("decision"),
                    "trade_count": full.get("trades"),
                    "full_net_bps": full.get("total_pnl_bps"),
                    "full_pf": full.get("profit_factor"),
                    "full_max_dd_bps": full.get("max_drawdown_bps"),
                    "recent_120d_net_bps": (result.get("recent_120d") or {}).get("total_pnl_bps"),
                    "holdout_net_bps": None,
                    "stress_net_bps": None,
                    "gate_statuses": {"controls": controls.get("status")},
                    "robust_pass": controls.get("status") == "PASS" and float(full.get("total_pnl_bps") or 0.0) > 0,
                })

    # The 5M OI lab is optional because its historical tail is a separate
    # recent-regime experiment.  Including it is useful, but it cannot replace
    # the 730-day 1H evidence.
    oi_artifacts = (
        "oi_three_coin_5m_short_lab_730d_20260830.json",
        "oi_three_coin_5m_short_lab_20260830.json",
        "oi_three_coin_5m_lab.json",
    )
    for oi_artifact in oi_artifacts:
        doc = _read(oi_artifact)
        if not doc:
            continue
        for result in doc.get("results", []):
            if not isinstance(result, dict) or str(result.get("side", "")).upper() != "SHORT":
                continue
            base = result.get("base", {})
            rows.append({
                "artifact": oi_artifact,
                "family": result.get("signal"),
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": doc.get("horizon_bars"),
                "status": "RECENT_DISCOVERY_ONLY",
                "trade_count": base.get("trades"),
                "full_net_bps": base.get("net_bps"),
                "full_pf": base.get("pf"),
                "full_max_dd_bps": base.get("max_dd_bps"),
                "recent_120d_net_bps": (result.get("last120") or {}).get("net_bps"),
                "holdout_net_bps": (result.get("holdout") or result.get("holdout81d") or {}).get("net_bps"),
                "stress_net_bps": (result.get("extra_cost_20bps") or {}).get("net_bps"),
                "gate_statuses": {"wf": result.get("walk_forward_failed"), "mc_p05": result.get("monte_carlo_p05")},
                "robust_pass": False,
            })

    # Union/portfolio study has a custom schema.  Expose its fixed-order
    # combinations as exploratory rows, while keeping them non-promotable:
    # adding a weak family can pre-empt a strong core signal under the global
    # one-position-per-symbol rule.
    doc = _read("short_70k_union_portfolio_research_1h_730d_20260830.json")
    if doc:
        for result in doc.get("unions", []):
            if not isinstance(result, dict):
                continue
            full = result.get("full", {})
            recent = result.get("recent_120d", {})
            holdout = result.get("holdout", {})
            stress = result.get("stress", {})
            rows.append({
                "artifact": "short_70k_union_portfolio_research_1h_730d_20260830.json",
                "family": result.get("union"),
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": 48,
                "status": "EXPLORATORY_UNION",
                "trade_count": full.get("trade_count"),
                "full_net_bps": full.get("net_return_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": recent.get("net_return_bps"),
                "holdout_net_bps": holdout.get("net_return_bps"),
                "stress_net_bps": stress.get("net_return_bps"),
                "gate_statuses": {"walk_forward": (result.get("walk_forward") or {}).get("status")},
                "robust_pass": False,
            })
        for result in doc.get("contract_validation", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_union_portfolio_research_1h_730d_20260830.json",
                family=f"contract_{mr.get('family', 'unknown_union')}",
                result=result,
                horizon=48,
            ))

    doc = _read("short_70k_orderbook_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_orderbook_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_orderbook_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # Targeted upper-failure regime rerun with positioning/derivatives context.
    # It is intentionally exploratory even though it uses the contract-native
    # evaluator: the best row is far below the frozen router and all controls
    # remain visible in the source report.
    doc = _read("short_70k_upper_failure_targeted_all_730d_20260831.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            row = _summary(
                artifact="short_70k_upper_failure_targeted_all_730d_20260831.json",
                family=f"targeted_{mr.get('hypothesis_id', 'unknown')}",
                result=result,
                horizon=(result.get("spec", {}).get("exit_spec", {}) or {}).get("horizon_bars"),
            )
            row["status"] = "EXPLORATORY_UPPER_FAILURE"
            row["robust_pass"] = False
            rows.append(row)

    # Independent order-book mechanism screen.  This is deliberately kept
    # separate from the frozen core-filtered order-book study: a negative
    # result here is evidence against the book-only family, not a reason to
    # rewrite the core candidate.
    doc = _read("short_70k_orderbook_independent_search_1h_730d_20260831.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_orderbook_independent_search_1h_730d_20260831.json",
                family=f"independent_{mr.get('family', 'unknown_orderbook_family')}",
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # Exploratory ceiling check: frozen symbol-adaptive core with independent
    # book events under one-position-per-symbol.  It is evidence about
    # additive capacity only; it is not a promotion candidate.
    doc = _read("short_70k_expanded_union_research_1h_730d_20260831.json")
    if doc:
        for result in doc.get("unions", []):
            if not isinstance(result, dict):
                continue
            full = result.get("full", {})
            recent = result.get("recent_120d", {})
            holdout = result.get("holdout", {})
            rows.append({
                "artifact": "short_70k_expanded_union_research_1h_730d_20260831.json",
                "family": result.get("union"),
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": 48,
                "status": "EXPLORATORY_UNION",
                "trade_count": result.get("selected_trade_count", full.get("trade_count")),
                "full_net_bps": full.get("net_return_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": recent.get("net_return_bps"),
                "holdout_net_bps": holdout.get("net_return_bps"),
                "stress_net_bps": None,
                "gate_statuses": {"selection": result.get("selection")},
                "robust_pass": False,
            })

    # Train-only per-symbol family router.  This is the first portfolio
    # selection test that can legitimately improve the frozen core without
    # selecting a family from full-sample returns; it remains exploratory until
    # its contract controls are all green.
    doc = _read("short_70k_symbol_family_router_search_1h_730d_20260831.json")
    if doc:
        for label in ("baseline", "routed"):
            block = doc.get(label, {})
            if not isinstance(block, dict):
                continue
            full = block.get("full", {})
            recent = block.get("recent_120d", {})
            holdout = block.get("holdout", {})
            rows.append({
                "artifact": "short_70k_symbol_family_router_search_1h_730d_20260831.json",
                "family": f"router_{label}",
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": 48,
                "status": "EXPLORATORY_ROUTER",
                "trade_count": full.get("trade_count"),
                "full_net_bps": full.get("net_return_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": recent.get("net_return_bps"),
                "holdout_net_bps": holdout.get("net_return_bps"),
                "stress_net_bps": None,
                "gate_statuses": {"contract_validation": (doc.get("contract_validation") or {}).get("status")},
                "robust_pass": False,
            })

    # Family+horizon router is a separate exploratory view because each coin
    # may use a different fixed exit horizon; its per-symbol contract results
    # are retained in the source artifact, but it cannot become one shared
    # promotion candidate without a portfolio-level parity contract.
    doc = _read("short_70k_symbol_family_horizon_router_search_1h_730d_20260831.json")
    if doc:
        block = doc.get("routed", {})
        if isinstance(block, dict):
            full = block.get("full", {})
            recent = block.get("recent_120d", {})
            holdout = block.get("holdout", {})
            rows.append({
                "artifact": "short_70k_symbol_family_horizon_router_search_1h_730d_20260831.json",
                "family": "router_family_horizon",
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": "mixed",
                "status": "EXPLORATORY_ROUTER",
                "trade_count": full.get("trade_count"),
                "full_net_bps": full.get("net_return_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": recent.get("net_return_bps"),
                "holdout_net_bps": holdout.get("net_return_bps"),
                "stress_net_bps": None,
                "gate_statuses": {"contract_by_symbol": {s: r.get("status") for s, r in (doc.get("contract_validation_by_symbol") or {}).items()}},
                "robust_pass": False,
            })

    # Per-symbol/per-regime family router.  It is intentionally exploratory:
    # the routing policy is train-only, while the aggregate contract controls
    # are retained in the source report for auditability.
    doc = _read("short_70k_symbol_regime_router_search_1h_730d_20260831.json")
    if doc:
        block = doc.get("routed", {})
        if isinstance(block, dict):
            full = block.get("full", {})
            recent = block.get("recent_120d", {})
            holdout = block.get("holdout", {})
            rows.append({
                "artifact": "short_70k_symbol_regime_router_search_1h_730d_20260831.json",
                "family": "router_symbol_regime",
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": 48,
                "status": "EXPLORATORY_ROUTER",
                "trade_count": full.get("trade_count"),
                "full_net_bps": full.get("net_return_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": recent.get("net_return_bps"),
                "holdout_net_bps": holdout.get("net_return_bps"),
                "stress_net_bps": (doc.get("contract_validation") or {}).get("pooled", {}).get("stress", {}).get("net_return_bps"),
                "gate_statuses": {"contract_validation": (doc.get("contract_validation") or {}).get("status")},
                "robust_pass": False,
            })

    doc = _read("short_70k_cross_asset_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_cross_asset_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_cross_asset_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    doc = _read("short_70k_positioning_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_positioning_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_positioning_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    doc = _read("short_70k_spot_basis_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_spot_basis_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_spot_basis_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    doc = _read("short_70k_impulse_horizon_refinement_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_impulse_horizon_refinement_1h_730d_20260830.json",
                family=f"{mr.get('family', 'downside_impulse_efficient08_breadth0')}_h{mr.get('horizon_bars')}",
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    doc = _read("short_70k_upper_failure_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_upper_failure_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_upper_failure_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    doc = _read("short_70k_oi_intrahour_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_oi_intrahour_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_oi_intrahour_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # VWAP structure is an orthogonal mechanism experiment.  Keep its
    # contract results visible even when the family is sparse or fails gates;
    # a small positive result must not be mistaken for the frozen impulse.
    doc = _read("short_70k_vwap_structure_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_vwap_structure_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_vwap_structure_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # Per-symbol adaptation is a train-selected portfolio, not a free
    # in-sample upper bound.  It is contract-evaluated here but remains
    # RESEARCH_MORE until its walk-forward/Monte-Carlo gates pass.
    doc = _read("short_70k_symbol_adaptive_search_1h_730d_20260830.json")
    if doc:
        for key, label in (("result", "symbol_adaptive_downside_impulse"), ("baseline", "symbol_adaptive_baseline")):
            result = doc.get(key)
            if isinstance(result, dict):
                rows.append(_summary(
                    artifact="short_70k_symbol_adaptive_search_1h_730d_20260830.json",
                    family=label,
                    result=result,
                    horizon=48,
                ))

    # The scout union uses motifs that were previously selected in a different
    # recent-window lab.  Keep its canonical replay visible as exploratory
    # evidence, but never let it masquerade as a validated core candidate.
    doc = _read("short_70k_scout_union_exploration_1h_730d_20260830.json")
    if doc:
        for result in doc.get("portfolios", []):
            if not isinstance(result, dict):
                continue
            full = result.get("full", {})
            recent = result.get("recent_120d", {})
            holdout = result.get("holdout", {})
            stress = result.get("stress", {})
            rows.append({
                "artifact": "short_70k_scout_union_exploration_1h_730d_20260830.json",
                "family": result.get("portfolio"),
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": 32,
                "status": "EXPLORATORY_UNION",
                "trade_count": full.get("trade_count"),
                "full_net_bps": full.get("net_return_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": recent.get("net_return_bps"),
                "holdout_net_bps": holdout.get("net_return_bps"),
                "stress_net_bps": stress.get("net_return_bps"),
                "gate_statuses": {"walk_forward": (result.get("walk_forward") or {}).get("status")},
                "robust_pass": False,
            })

    # Price/CVD divergence is a separate microstructure hypothesis family.
    # Its rows remain ordinary contract evidence (and therefore can affect the
    # observed ceiling), but a failed gate still keeps them out of promotion.
    doc = _read("short_70k_cvd_divergence_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_cvd_divergence_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_cvd_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # All-regime motif replay is intentionally exploratory: it is useful for
    # falsifying recent-window scout winners, but it is not a replacement for
    # a single-regime contract evaluator.
    doc = _read("short_70k_all_regime_motif_search_1h_730d_20260830.json")
    if doc:
        adaptive = doc.get("symbol_adaptive", {})
        if isinstance(adaptive, dict):
            full = adaptive.get("full", {})
            holdout = adaptive.get("holdout", {})
            stress = adaptive.get("stress", {})
            rows.append({
                "artifact": "short_70k_all_regime_motif_search_1h_730d_20260830.json",
                "family": "all_regime_symbol_adaptive_exploration",
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": "mixed",
                "status": "EXPLORATORY_UNION",
                "trade_count": full.get("trades"),
                "full_net_bps": full.get("net_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": None,
                "holdout_net_bps": holdout.get("net_bps"),
                "stress_net_bps": stress.get("net_bps"),
                "gate_statuses": {"selection": "train_only", "walk_forward": "not_applicable"},
                "robust_pass": False,
            })

    doc = _read("short_70k_market_structure_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_market_structure_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_market_structure_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # Large-order CVD is a separate, pre-registered flow hypothesis.  Keep
    # every horizon visible in the target audit; sparse positive rows are
    # evidence only and must not be promoted as a validated mechanism.
    doc = _read("short_70k_large_flow_cvd_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_large_flow_cvd_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_large_flow_cvd_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # Multi-candle path transitions (prior breakout failure, crowded-long
    # rollover, and breakdown retest) are a distinct mechanism family from
    # the frozen downside-impulse core.  Preserve their contract results and
    # gate failures in the same audit rather than silently dropping them.
    doc = _read("short_70k_path_transition_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_path_transition_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_path_transition_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # The pre-registered structure/pressure/confirmation interaction miner is
    # optional and research-only.  If a bounded run exists, normalize its
    # contract rows; an interrupted run intentionally contributes no evidence.
    doc = _read("short_70k_feature_interaction_search_1h_730d_20260830.json")
    if doc:
        for result in doc.get("full_validation", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_feature_interaction_search_1h_730d_20260830.json",
                family=str(mr.get("family", "unknown_feature_interaction_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # The NumPy coarse screen covers the same causal atom families with a
    # bounded, train-only shortlist.  Keep it explicit so its lower ceiling
    # cannot be confused with the frozen router candidate.
    doc = _read("short_70k_causal_combo_fast_search_1h_730d_20260831.json")
    if doc:
        for result in doc.get("full_validation", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_causal_combo_fast_search_1h_730d_20260831.json",
                family=str(mr.get("family", "unknown_causal_combo_family")),
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # Exit/horizon variants are evaluated on the frozen train-selected router
    # so that any improvement is attributable to execution management, not a
    # second signal-selection pass.
    doc = _read("short_70k_router_exit_grid_1h_730d_20260831.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            row = _summary(
                artifact="short_70k_router_exit_grid_1h_730d_20260831.json",
                family=f"router_exit_{mr.get('exit_variant', 'unknown')}",
                result=result,
                horizon=(mr.get("exit_spec") or {}).get("horizon_bars"),
            )
            row["status"] = "EXPLORATORY_EXIT"
            row["robust_pass"] = False
            rows.append(row)

    # Failed-auction/absorption is an independent upper-range SHORT story.
    # Keep the bounded screen visible even when its holdout or control gates
    # reject it; a negative result is useful evidence against that mechanism.
    doc = _read("short_70k_upper_auction_fast_search_1h_730d_20260831.json")
    if doc:
        for result in doc.get("full_validation", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_upper_auction_fast_search_1h_730d_20260831.json",
                family=f"upper_auction_{mr.get('structure', 'unknown')}_{mr.get('pressure', 'unknown')}_{mr.get('confirmation', 'unknown')}",
                result=result,
                horizon=mr.get("horizon_bars"),
            ))

    # Router objective sensitivity: selecting by PF/win-rate/average return
    # instead of train net must not silently become a new candidate.  Preserve
    # all variants as exploratory contract evidence.
    doc = _read("short_70k_router_objective_search_1h_730d_20260831.json")
    if doc:
        for item in doc.get("results", []):
            if not isinstance(item, dict):
                continue
            result = item.get("contract_validation")
            if not isinstance(result, dict):
                continue
            objective = str(item.get("selection_objective", "unknown"))
            row = _summary(
                artifact="short_70k_router_objective_search_1h_730d_20260831.json",
                family=f"router_objective_{objective}",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            rows.append(row)

    # A single train-only feature quantile filter layered onto the frozen
    # symbol-family router.  Keep this exploratory: the filter is selected
    # per symbol and its contract controls must be inspected independently;
    # it must not silently replace the router ceiling in the audit.
    doc = _read("short_70k_router_feature_filter_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_feature_filter_search_1h_730d_20260831.json",
                family="router_feature_filter",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_filter_by_symbol": doc.get("selected_filter_by_symbol"),
            }
            rows.append(row)

    # Two-feature train-only context gate layered on the same frozen router.
    # This is a separate exploratory experiment; it is deliberately excluded
    # from the contract ceiling until its out-of-sample controls are green.
    doc = _read("short_70k_router_pair_filter_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_pair_filter_search_1h_730d_20260831.json",
                family="router_pair_filter",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_filter_by_symbol": doc.get("selected_filter_by_symbol"),
            }
            rows.append(row)

    # Cross-asset confirmation layered on the frozen symbol-family router.
    # Peer-state cuts are train-fitted and remain exploratory until both
    # walk-forward and Monte Carlo controls are positive.
    doc = _read("short_70k_router_cross_asset_filter_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_cross_asset_filter_search_1h_730d_20260831.json",
                family="router_cross_asset_filter",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_filter_by_symbol": doc.get("selected_filter_by_symbol"),
                "cross_feature_set": doc.get("cross_feature_set"),
            }
            rows.append(row)

    # Separate high-volatility continuation hypotheses.  These are kept as
    # research evidence even when event counts are too small for a quality
    # decision; they must not silently contaminate the low-vol router ceiling.
    doc = _read("short_70k_highvol_downside_search_1h_730d_20260831.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            validation = result.get("contract_validation")
            mr = result.get("mechanism_research", {})
            # This older high-vol lab predates the contract-native ``pooled``
            # shape.  Normalize its summary fields without treating it as a
            # quality pass; the raw report remains the evidence source.
            if not isinstance(validation, dict) and isinstance(result.get("full"), dict):
                def _legacy_block(block: Any) -> dict[str, Any]:
                    block = block if isinstance(block, dict) else {}
                    return {
                        "trade_count": block.get("trades"),
                        "net_return_bps": block.get("total_pnl_bps"),
                        "pf": block.get("profit_factor"),
                        "max_dd_bps": block.get("max_drawdown_bps"),
                    }
                validation = {
                    "status": result.get("decision", "RESEARCH_MORE"),
                    "pooled": {
                        "full": _legacy_block(result.get("full")),
                        "recent_120d": _legacy_block(result.get("recent_120d")),
                        "holdout": _legacy_block(result.get("holdout_last_30pct")),
                        "stress": _legacy_block(result.get("scenario_stress")),
                    },
                    "gates": {
                        "walk_forward": result.get("walk_forward"),
                        "monte_carlo": result.get("monte_carlo"),
                        "shifted": result.get("shifted_controls"),
                    },
                }
            if not isinstance(validation, dict):
                continue
            row = _summary(
                artifact="short_70k_highvol_downside_search_1h_730d_20260831.json",
                family=f"highvol_{mr.get('family', 'unknown')}_h{mr.get('horizon_bars', 'unknown')}",
                result=validation,
                horizon=int(mr.get("horizon_bars", 48)),
            )
            row["status"] = "EXPLORATORY_HIGHVOL"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": validation.get("status"),
                "signal_counts": mr.get("signal_counts"),
            }
            rows.append(row)

    # Composite pressure-score overlay.  A no-threshold winner is retained as
    # the frozen-router baseline; any score variant remains exploratory until
    # its independent controls pass.
    doc = _read("short_70k_router_pressure_score_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_pressure_score_search_1h_730d_20260831.json",
                family="router_pressure_score",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_score_by_symbol": doc.get("selected_score_by_symbol"),
            }
            rows.append(row)

    # Delayed setup-to-trigger entry research.  This changes execution timing
    # rather than the frozen family; preserve every variant as exploratory
    # evidence, including the negative result.
    doc = _read("short_70k_delayed_trigger_search_1h_730d_20260831.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            validation = result.get("contract_validation")
            if not isinstance(validation, dict):
                continue
            mr = result.get("mechanism_research", {})
            row = _summary(
                artifact="short_70k_delayed_trigger_search_1h_730d_20260831.json",
                family=f"delayed_{mr.get('family', 'unknown')}_w{mr.get('window_bars', 'unknown')}",
                result=validation,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ENTRY"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": validation.get("status"),
                "signal_counts": mr.get("signal_counts"),
            }
            rows.append(row)

    # Per-symbol macro-state routing on top of the frozen family router.
    # Preserve it as exploratory evidence because its train-only state choice
    # still fails the pooled robustness controls.
    doc = _read("short_70k_router_macro_symbol_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_macro_symbol_search_1h_730d_20260831.json",
                family="router_macro_symbol_selection",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_macro_state_by_symbol": doc.get("selected_macro_state_by_symbol"),
            }
            rows.append(row)

    # Joint family × macro-state router.  This is an exploratory upper bound
    # on the bounded mechanism set; keep its train-selected choices explicit.
    doc = _read("short_70k_macro_family_router_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_macro_family_router_search_1h_730d_20260831.json",
                family="macro_family_router",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_family_macro_by_symbol": doc.get("selected_family_macro_by_symbol"),
            }
            rows.append(row)

    # Full-history order-book filter on top of the frozen symbol-family
    # router.  The book context is now contract-visible (depth_imbalance
    # alias), so retain its actual pooled result and controls in the audit.
    doc = _read("short_70k_router_orderbook_filter_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_orderbook_filter_search_1h_730d_20260831.json",
                family="router_orderbook_filter",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_filter_by_symbol": doc.get("selected_filter_by_symbol"),
                "context_coverage": doc.get("context_coverage"),
            }
            rows.append(row)

    # Standalone depth-confirmed downside acceptance mechanisms.  They are
    # not router overlays; record each regime/family result independently so
    # sparse high-vol samples cannot be mistaken for a pooled 70k candidate.
    doc = _read("short_70k_orderbook_downside_break_search_1h_730d_20260831.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            validation = result
            mr = result.get("mechanism_research", {})
            row = _summary(
                artifact="short_70k_orderbook_downside_break_search_1h_730d_20260831.json",
                family=f"{mr.get('regime', 'unknown')}_{mr.get('family', 'unknown')}",
                result=validation,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ORDERBOOK"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": validation.get("status"),
                "regime": mr.get("regime"),
                "family": mr.get("family"),
            }
            rows.append(row)

    # Cross-sectional lagger/leader router.  Keep the train-only expansion as
    # explicit exploratory evidence even when it falls back to the frozen
    # baseline family set.
    doc = _read("short_70k_cross_section_router_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_cross_section_router_search_1h_730d_20260831.json",
                family="cross_section_router",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_family_by_symbol": doc.get("selected_family_by_symbol"),
            }
            rows.append(row)

    # Relative-strength leader-fade union against the current macro router.
    # The train-only add/no-add decision fell back to the core for all three
    # symbols; retain the negative ablation explicitly.
    doc = _read("short_70k_router_relative_union_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_relative_union_search_1h_730d_20260831.json",
                family="router_relative_fade_union",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_UNION"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "decisions": doc.get("decisions"),
            }
            rows.append(row)

    # Spot/perpetual basis/taker union against the macro router.  The
    # train-only overlay selection is retained as evidence even when it
    # correctly chooses no overlay.
    doc = _read("short_70k_router_spot_basis_union_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_router_spot_basis_union_search_1h_730d_20260831.json",
                family="router_spot_basis_union",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_UNION"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "decisions": doc.get("decisions"),
            }
            rows.append(row)

    # Regime-gate ablation: the same train-selected families are replayed over
    # all contexts.  Preserve the negative result so a larger trade count is
    # not mistaken for a better SHORT mechanism.
    doc = _read("short_70k_all_context_family_router_search_1h_730d_20260831.json")
    if doc:
        result = doc.get("contract_validation")
        if isinstance(result, dict):
            row = _summary(
                artifact="short_70k_all_context_family_router_search_1h_730d_20260831.json",
                family="all_context_family_router",
                result=result,
                horizon=48,
            )
            row["status"] = "EXPLORATORY_ROUTER"
            row["robust_pass"] = False
            row["gate_statuses"] = {
                "contract_validation": result.get("status"),
                "selected_family_by_symbol": doc.get("selected_family_by_symbol"),
                "regime_gate": "none",
            }
            rows.append(row)

    # Cross-coin synchrony is an orthogonal, causal overlay on the frozen
    # downside impulse.  Preserve even its sparse PASS variant as evidence;
    # passing controls does not make a 9k-bps sleeve a 70k target hit.
    doc = _read("short_70k_cross_coin_synchrony_search_1h_730d_20260831.json")
    if doc:
        for result in doc.get("results", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_cross_coin_synchrony_search_1h_730d_20260831.json",
                family=f"cross_coin_{mr.get('overlay', 'unknown')}",
                result=result,
                horizon=48,
            ))

    # Broad train-quantile mechanism screen.  It is retained as contract
    # evidence, but its feature cut is explicitly exploratory and cannot
    # replace the frozen router candidate.
    doc = _read("short_70k_quantile_mechanism_screen_1h_730d_20260831.json")
    if doc:
        for result in doc.get("full_validation", []):
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact="short_70k_quantile_mechanism_screen_1h_730d_20260831.json",
                family=f"quantile_{mr.get('base', 'unknown')}_{mr.get('feature', 'unknown')}_{mr.get('direction', 'unknown')}",
                result=result,
                horizon=48,
            ))

    # Fast screens that use additional causal price/participation context are
    # evidence only.  They do not carry canonical gates, so keep them out of
    # the contract ceiling while preserving their train/holdout observations.
    for artifact in (
        "short_70k_price_action_research_1h_730d_20260831.json",
        "short_70k_failed_reclaim_sequence_search_1h_730d_20260831.json",
        "short_70k_5m_context_research_20260831.json",
        "short_70k_5m_metrics_ratio_search_1h_730d_20260831.json",
        "short_70k_core_quantile_filter_search_1h_730d_20260831.json",
        "short_70k_exhaustion_sequence_search_1h_730d_20260831.json",
        "short_70k_core_5m_execution_search_1h_730d_20260831.json",
        "short_70k_independent_spot_perp_search_1h_730d_20260831.json",
        "short_70k_5m_oi_sequence_search_5m_730d_20260831.json",
        "short_70k_5m_reclaim_sequence_search_5m_730d_20260831.json",
        "short_70k_bear_flag_continuation_search_1h_730d_20260831.json",
        "short_70k_wide_universe_contract_search_1h_730d_20260831.json",
        "short_70k_wide_universe_contract_highvol_1h_730d_20260831.json",
        "short_70k_wide_universe_contract_sideways_1h_730d_20260831.json",
        "short_70k_wide_universe_contract_transition_1h_730d_20260831.json",
        "short_70k_wide_regime_router_sideways_1h_730d_20260831.json",
        "short_70k_wide_regime_router_highvol_1h_730d_20260831.json",
        "short_70k_wide_regime_router_transition_1h_730d_20260831.json",
        "short_70k_5m_wide_screen_5m_730d_20260831.json",
        "short_70k_wide_breadth_screen_sideways_1h_730d_20260831.json",
        "short_70k_wide_breadth_screen_highvol_1h_730d_20260831.json",
        "short_70k_wide_breadth_screen_transition_1h_730d_20260831.json",
        "short_70k_universe_expansion_screen_1h_730d_20260831.json",
    ):
        doc = _read(artifact)
        if not doc:
            continue
        # Contract-native sequence report keeps the ranked subset under
        # ``top_results``; legacy fast screens use ``rows``.  Both are
        # observations only and never contribute to the contract ceiling.
        source_rows = doc.get("top_results", []) if (
            artifact.startswith("short_70k_failed_reclaim_sequence")
            or artifact.startswith("short_70k_bear_flag_continuation")
            or artifact.startswith("short_70k_wide_universe_contract")
            or artifact.startswith("short_70k_5m_wide_screen")
            or artifact.startswith("short_70k_wide_breadth_screen")
        ) else doc.get("rows", [])
        for result in source_rows:
            if not isinstance(result, dict):
                continue
            full = result.get("full", {})
            train = result.get("train", {})
            holdout = result.get("holdout", {})
            if not full and isinstance(result.get("pooled"), dict):
                full = result.get("pooled", {}).get("full", {})
                train = result.get("pooled", {}).get("holdout", {})
                holdout = result.get("pooled", {}).get("holdout", {})
            mechanism = result.get("mechanism_research", {})
            # Contract-native fast sequence reports carry the canonical
            # summaries under ``pooled``.  Preserve those values as screen
            # evidence while keeping the row explicitly non-canonical.
            if isinstance(result.get("pooled"), dict):
                pooled = result["pooled"]
                full = pooled.get("full", {}) or full
                train = pooled.get("recent_120d", {}) or train
                holdout = pooled.get("holdout", {}) or holdout
            rows.append({
                "artifact": artifact,
                "family": result.get("family", mechanism.get("family", result.get("type", "fast_screen"))),
                "symbol": "BTC/ETH/SOL",
                "horizon_bars": result.get("horizon_bars", mechanism.get("horizon_bars", "mixed")),
                "status": "FAST_SCREEN_ONLY",
                "trade_count": full.get("trades", full.get("trade_count")),
                "full_net_bps": full.get("net_bps", full.get("net_return_bps")),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": None,
                "holdout_net_bps": holdout.get("net_bps", holdout.get("net_return_bps")),
                "stress_net_bps": None,
                "gate_statuses": {"screen": "NOT_CANONICAL", "train_net_bps": train.get("net_bps", train.get("net_return_bps"))},
                "robust_pass": False,
            })

    # Train-only per-symbol routing on the wider universe.  These artifacts
    # have regime-indexed pooled summaries rather than canonical evaluator
    # rows; retain them as exploratory evidence and keep the holdout visible.
    for artifact in (
        "short_70k_wide_regime_router_sideways_1h_730d_20260831.json",
        "short_70k_wide_regime_router_highvol_1h_730d_20260831.json",
        "short_70k_wide_regime_router_transition_1h_730d_20260831.json",
        "short_70k_wide_breadth_router_sideways_1h_730d_20260831.json",
        "short_70k_wide_breadth_router_highvol_1h_730d_20260831.json",
        "short_70k_wide_breadth_router_transition_1h_730d_20260831.json",
    ):
        doc = _read(artifact)
        if not doc:
            continue
        for regime, block in (doc.get("results_by_regime") or {}).items():
            if not isinstance(block, dict):
                continue
            pooled = block.get("pooled") or {}
            full = pooled.get("full") or {}
            train = pooled.get("train") or {}
            holdout = pooled.get("holdout") or {}
            rows.append({
                "artifact": artifact,
                "family": f"wide_regime_router_{regime}",
                "symbol": "wide-universe",
                "horizon_bars": "per-symbol",
                "status": "EXPLORATORY_ROUTER",
                "trade_count": full.get("trades"),
                "full_net_bps": full.get("net_bps"),
                "full_pf": full.get("pf"),
                "full_max_dd_bps": full.get("max_dd_bps"),
                "recent_120d_net_bps": None,
                "holdout_net_bps": holdout.get("net_bps"),
                "stress_net_bps": None,
                "gate_statuses": {
                    "selection": "train_only",
                    "train_net_bps": train.get("net_bps"),
                    "equal_weight_symbol_net_bps": block.get("equal_weight_symbol_net_bps"),
                },
                "robust_pass": False,
            })

    # Breadth/relative-strength routers are kept in their own exploratory
    # namespace.  They select a family/horizon per symbol from train only and
    # therefore cannot replace a canonical contract candidate.
    for artifact in (
        "short_70k_wide_breadth_router_sideways_1h_730d_20260831.json",
        "short_70k_wide_breadth_router_highvol_1h_730d_20260831.json",
        "short_70k_wide_breadth_router_transition_1h_730d_20260831.json",
    ):
        doc = _read(artifact)
        if not doc:
            continue
        pooled = doc.get("pooled") or {}
        full = pooled.get("full") or {}
        train = pooled.get("train") or {}
        holdout = pooled.get("holdout") or {}
        regime = (doc.get("scope") or {}).get("regime", "unknown")
        rows.append({
            "artifact": artifact,
            "family": f"breadth_router_{regime}",
            "symbol": "wide-universe",
            "horizon_bars": "per-symbol",
            "status": "EXPLORATORY_ROUTER",
            "trade_count": full.get("trades"),
            "full_net_bps": full.get("net_bps"),
            "full_pf": full.get("pf"),
            "full_max_dd_bps": full.get("max_dd_bps"),
            "recent_120d_net_bps": None,
            "holdout_net_bps": holdout.get("net_bps"),
            "stress_net_bps": None,
            "gate_statuses": {
                "selection": doc.get("selection", "train_only"),
                "train_net_bps": train.get("net_bps"),
                "selected_symbol_count": doc.get("selected_symbol_count"),
                "holdout_positive_symbols": doc.get("holdout_positive_symbols"),
            },
            "robust_pass": False,
        })

    # New regime-isolated multi-family routers and their canonical-control
    # replay.  These are still exploratory: their family/horizon selection is
    # data-driven, so a positive full sample must not enter the contract
    # ceiling until a separately versioned candidate is frozen.
    for artifact in (
        "short_70k_regime_mechanism_router_sideways_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_sideways_k1_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_sideways_k3_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_validation_sideways_k1_1h_730d_20260901.json",
        "short_70k_regime_stability_router_sideways_1h_730d_20260901.json",
        "short_70k_regime_stability_router_transition_1h_730d_20260901.json",
        "short_70k_regime_stability_router_highvol_1h_730d_20260901.json",
        "short_70k_regime_stability_router_validation_sideways_1h_730d_20260901.json",
        "short_70k_wide_regime_router_validation_sideways_1h_730d_20260901.json",
        "short_70k_sideways_context_router_1h_730d_20260901.json",
        "short_70k_sideways_context_router_ext_1h_730d_20260901.json",
        "short_70k_sideways_context_router_validation_1h_730d_20260901.json",
        "short_70k_sideways_context_router_ext_validation_1h_730d_20260901.json",
        "short_70k_sideways_context_router_ext_3coin_1h_730d_20260901.json",
        "short_70k_sideways_context_router_ext_3coin_validation_1h_730d_20260901.json",
        # Current three-coin, four-regime reruns.  These filenames are kept
        # separate from the legacy wide-universe artifacts so a broad-coin
        # headline can never leak back into the target audit.
        "short_70k_regime_mechanism_router_sideways_lowvol_3coin_horizon_ext_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_sideways_lowvol_3coin_horizon_ext_validation_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_sideways_shock_3coin_horizon_ext_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_highvol_trend_3coin_horizon_ext_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_transition_3coin_horizon_ext_1h_730d_20260901.json",
        "short_70k_regime_mechanism_router_transition_3coin_horizon_ext_validation_1h_730d_20260901.json",
        "short_70k_highvol_downside_search_1h_730d_20260831.json",
        "short_70k_three_coin_regime_mechanism_search_1h_730d_20260901.json",
    ):
        doc = _read(artifact)
        if not doc:
            continue
        pooled = doc.get("pooled") or {}
        full = pooled.get("full") or {}
        train = pooled.get("train") or {}
        holdout = pooled.get("holdout") or pooled.get("lockbox") or {}
        scope = doc.get("scope") or {}
        universe_symbols = tuple(str(item).upper() for item in (doc.get("symbols") or []))
        symbol_label = "BTC/ETH/SOL" if set(universe_symbols) == {"BTC", "ETH", "SOL"} else "wide-universe"
        is_validation = "validation" in artifact
        # Context-router reports store their gate-selected block below
        # results_by_gate and do not expose one pooled field at the root.
        # Flatten the selected gate here while keeping the row exploratory.
        if not pooled and isinstance(doc.get("results_by_gate"), dict):
            gate = str(doc.get("gate") or "all")
            gate_block = doc["results_by_gate"].get(gate) or {}
            pooled = gate_block.get("pooled") or {}
            scope = doc.get("scope") or {}
        if "context_router" in artifact:
            is_validation = is_validation or artifact.endswith("validation_1h_730d_20260901.json") or artifact.endswith("ext_validation_1h_730d_20260901.json")
        rows.append({
            "artifact": artifact,
            "family": f"regime_mechanism_router_{scope.get('regime', 'unknown')}",
            "symbol": symbol_label,
            "horizon_bars": "per-symbol",
            "status": "EXPLORATORY_VALIDATION" if is_validation else "EXPLORATORY_ROUTER",
            "trade_count": full.get("trade_count", full.get("trades")),
            "full_net_bps": full.get("net_return_bps", full.get("net_bps")),
            "full_pf": full.get("pf"),
            "full_max_dd_bps": full.get("max_dd_bps"),
            "recent_120d_net_bps": (pooled.get("recent_120d") or {}).get("net_return_bps", (pooled.get("recent_120d") or {}).get("net_bps")),
            "holdout_net_bps": holdout.get("net_return_bps", holdout.get("net_bps")),
            "stress_net_bps": (pooled.get("stress") or {}).get("net_return_bps", (pooled.get("stress") or {}).get("net_bps")),
            "gate_statuses": {
                "selection": doc.get("selection", "train_only"),
                "train_net_bps": train.get("net_return_bps", train.get("net_bps")),
                "validation_status": doc.get("validation_status"),
                "failed_gate_count": doc.get("failed_gate_count"),
            },
            "robust_pass": False,
        })

    # Current pre-registered three-coin mechanism search persists canonical
    # validations in a list (one row per regime/family/horizon).  Flatten those
    # rows explicitly; the parent discovery screen itself is not contract
    # evidence and must not be mistaken for a pooled result.
    for artifact in (
        "short_70k_three_coin_regime_mechanism_search_1h_730d_20260901.json",
        "short_70k_three_regime_active_mechanism_search_1h_730d_20260901.json",
    ):
        doc = _read(artifact)
        if not doc:
            continue
        validation_rows = doc.get("canonical_validation", doc.get("full_validation", []))
        for result in validation_rows:
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            rows.append(_summary(
                artifact=artifact,
                family=f"three_coin_{mr.get('regime', 'unknown')}_{mr.get('family', 'unknown')}",
                result=result,
                symbol="BTC/ETH/SOL",
                horizon=mr.get("horizon_bars"),
            ))

    # Current three-coin macro and orthogonal-context extensions.  Their
    # canonical replay is the only part eligible for this audit; train-screen
    # rows are retained in their source reports and never become headline
    # performance by themselves.
    for artifact in (
        "short_70k_three_coin_macro_regime_router_1h_730d_20260901.json",
        "short_70k_three_regime_active_macro_router_1h_730d_20260901.json",
        "short_70k_three_coin_adaptive_macro_regime_router_1h_730d_20260901.json",
        "short_70k_three_regime_active_adaptive_macro_router_1h_730d_20260901.json",
        "short_70k_three_coin_regime_quantile_screen_1h_730d_20260901.json",
        "short_70k_three_regime_active_quantile_screen_1h_730d_20260901.json",
        "short_70k_three_coin_regime_pair_context_search_1h_730d_20260901.json",
        "short_70k_three_regime_active_pair_context_search_1h_730d_20260901.json",
        "short_70k_three_coin_sequence_mechanism_search_1h_730d_20260901.json",
        "short_70k_three_regime_active_sequence_search_1h_730d_20260901.json",
        "short_70k_three_regime_active_5m_search_20260901.json",
        "short_70k_active_feature_interaction_search_1h_730d_20260901.json",
        "short_70k_active_feature_interaction_by_regime_1h_730d_20260901.json",
        "short_70k_active_mechanism_expansion_1h_730d_20260901.json",
        "short_70k_regime_tree_rules_1h_730d_20260901.json",
        "short_70k_upper_failure_search_1h_730d_20260901.json",
        "short_70k_active_ensemble_router_1h_730d_20260901.json",
        "short_70k_active_horizon_extension_1h_730d_20260901.json",
        "short_70k_active_mixed_horizon_router_1h_730d_20260901.json",
        "short_70k_causal_ranker_1h_730d_20260901.json",
        "short_70k_causal_ranker_1h_730d_mc1000_20260901.json",
        "short_70k_causal_latency_router_1h_730d_20260901.json",
        "short_70k_three_coin_regime_mechanism_search_top10_mc1000_20260901.json",
        "short_70k_ranker_context_gate_1h_730d_20260901.json",
        "short_70k_causal_ranker_horizon_grid_1h_730d_20260901.json",
        "short_70k_linear_ranker_1h_730d_20260901.json",
        "short_70k_ranker_exit_grid_1h_730d_20260901.json",
        "short_70k_structural_stop_grid_1h_730d_20260901.json",
        "short_70k_stability_ranker_1h_730d_20260901.json",
        "short_70k_stability_exit_grid_1h_730d_20260901.json",
        "short_70k_portfolio_stability_ranker_1h_730d_20260901.json",
        "short_70k_tail_context_ranker_1h_730d_20260901.json",
        "short_70k_tail_context_latency_grid_1h_730d_20260901.json",
        "short_70k_directional_score_1h_730d_20260901.json",
        "short_70k_ranker_union_1h_730d_20260901.json",
        "short_70k_ranker_pair_gate_1h_730d_20260901.json",
        "short_70k_ranker_delayed_entry_1h_730d_20260901.json",
        "short_70k_ranker_delayed_entry_short_horizons_1h_730d_20260901.json",
        "short_70k_ranker_impulse_union_1h_730d_20260901.json",
        "short_70k_rolling_score_ranker_1h_730d_20260901.json",
        "short_70k_causal_mechanism_router_1h_730d_20260901.json",
        "short_70k_ranker_impulse_adaptive_1h_730d_20260901.json",
        "short_70k_ranker_adverse_context_1h_730d_20260901.json",
        "short_70k_ranker_adverse_context_mc1000_1h_730d_20260901.json",
        "short_70k_causal_ranker_symbol_latency_profile_1h_730d_20260901.json",
        "short_70k_causal_ranker_coin_setup_shift_1h_730d_20260901.json",
        "short_70k_causal_ranker_coin_setup_shift_stop_grid_sideways_h96_1h_730d_20260901.json",
        "short_70k_causal_ranker_coin_setup_shift_mc1000_1h_730d_20260901.json",
        "short_70k_causal_ranker_coin_setup_shift_mc10000_1h_730d_20260902.json",
        "short_70k_symbol_setup_delay_ranker_1h_730d_20260901.json",
        "short_70k_transition_context_router_1h_730d_20260901.json",
        "short_70k_transition_horizon_router_1h_730d_20260901.json",
        "short_70k_transition_horizon_router_1h_730d_20260902_anchorfix.json",
        "short_70k_transition_horizon_router_mc10000_1h_730d_20260902.json",
        "short_70k_sideways_horizon_router_1h_730d_20260901.json",
        "short_70k_adaptive_context_ranker_1h_730d_20260901.json",
        "short_70k_upper_auction_context_gate_1h_730d_20260901.json",
        "short_70k_sideways_context_subregime_ranker_1h_730d_20260901.json",
        "short_70k_sideways_context_router_combined_hard700_1h_730d_20260902_scopefix.json",
        "short_70k_sideways_context_router_fade_hard700_1h_730d_20260902_anchorfix.json",
        "short_70k_three_coin_regime_mechanism_search_active_only_1h_730d_20260902.json",
        "short_70k_three_coin_sequence_active_only_1h_730d_20260902.json",
        # Exact-MC, train-selected per-symbol latency replay.  This is the
        # first current-scope TRANSITION row that clears every canonical gate;
        # keep the artifact explicit so it cannot be confused with the
        # earlier 1k-MC screen.
        "short_70k_targeted_transition_h96_q70_symbol_latency_2_4_4_mc10000_1h_730d_20260902.json",
        # SIDEWAYS latency replay remains research evidence (WF/MC are still
        # visible as failures) and is included for the same lineage reasons.
        "short_70k_targeted_sideways_h72_q80_symbol_latency_5_5_6_mc1000_1h_730d_20260902.json",
    ):
        doc = _read(artifact)
        if not doc:
            continue
        validation_rows = doc.get("canonical_validation", doc.get("full_validation", []))
        for result in validation_rows:
            if not isinstance(result, dict):
                continue
            mr = result.get("mechanism_research", {})
            label = mr.get("family", mr.get("mechanism", "unknown"))
            rows.append(_summary(
                artifact=artifact,
                family=f"three_coin_{mr.get('regime', 'unknown')}_{label}",
                result=result,
                symbol="BTC/ETH/SOL",
                horizon=mr.get("horizon_bars"),
            ))

    # Targeted evaluator reports store one canonical result under ``result``
    # rather than the lab's validation list.  Normalize them explicitly so a
    # fully gated per-symbol-latency replay is visible in the per-regime audit.
    for artifact in (
        "short_70k_targeted_transition_h96_q70_symbol_latency_2_4_4_mc10000_1h_730d_20260902.json",
        "short_70k_targeted_sideways_h72_q80_symbol_latency_5_5_6_mc1000_1h_730d_20260902.json",
        # Final SIDEWAYS_LOWVOL peer-strength/range/volatility replay.  This
        # is a canonical evaluator artifact (not a discovery headline), so
        # include it explicitly in the per-regime target audit.
        "short_70k_sideways_peer_rpge40_atrge20_h72_latency254_mc10000_20260902.json",
    ):
        doc = _read(artifact)
        if not doc or not isinstance(doc.get("result"), dict):
            continue
        result = doc["result"]
        mr = result.get("mechanism_research") or {}
        rows.append(_summary(
            artifact=artifact,
            family=f"targeted_{mr.get('regime', 'unknown')}_{mr.get('family', 'unknown')}",
            result=result,
            symbol="BTC/ETH/SOL",
            horizon=mr.get("horizon_bars"),
        ))
    return rows


def build() -> dict[str, Any]:
    rows = _collect()
    scope_audit = _read("short_70k_three_regime_scope_audit_1h_730d_20260901.json") or {}
    # Normalize the target flags for every schema family.  Some exploratory
    # reports use custom fields instead of the canonical evaluator, so these
    # flags are derived only from the normalized row and never from a
    # filename or a free-form metadata boolean.
    for row in rows:
        full_bps = float(row.get("full_net_bps") or 0.0)
        holdout_bps = float(row.get("holdout_net_bps") or 0.0)
        stress_bps = float(row.get("stress_net_bps") or 0.0)
        row["target_numeric_hit"] = bool(full_bps >= TARGET_BPS)
        row["qualified_target_hit"] = bool(
            row.get("status") == "PASS"
            and row.get("robust_pass")
            and full_bps >= TARGET_BPS
            and holdout_bps > 0.0
            and stress_bps > 0.0
        )
    rows.sort(key=lambda row: float(row.get("full_net_bps") or -1e18), reverse=True)
    # The project target is explicitly BTC/ETH/SOL.  Wider-universe routers
    # remain useful diagnostics but must never become the headline SHORT
    # result or silently move the target ceiling.
    declared_regime_set = {str(item).upper() for item in SHORT_DECLARED_REGIMES}
    active_regime_set = {str(item).upper() for item in SHORT_ACTIVE_REGIMES}
    empty_slot_regime_set = {str(item).upper() for item in SHORT_EMPTY_SLOT_REGIMES}
    # The 70k objective is scoped to the two active sleeves only.  Empty-slot
    # regimes (currently HIGH_VOL_TREND) may remain in the artifact inventory
    # for historical diagnostics, but must never influence the headline best
    # row, target distance, or recommendation.
    target_rows = [
        row for row in rows
        if row.get("symbol") != "wide-universe"
        and str(row.get("regime") or "").upper() in active_regime_set
    ]
    out_of_scope_rows = [
        row for row in rows
        if row.get("symbol") == "wide-universe"
        or str(row.get("regime") or "").upper() in empty_slot_regime_set
    ]
    unclassified_rows = [
        row for row in rows
        if row.get("symbol") != "wide-universe"
        and str(row.get("regime") or "").upper() not in declared_regime_set
    ]
    best = target_rows[0] if target_rows else None
    # Exploratory unions and recent/per-coin scouts are useful upper bounds,
    # but they are not contract evidence.  Keep the two views explicit so a
    # custom union cannot masquerade as a validated SHORT mechanism.
    exploratory_statuses = {"EXPLORATORY_UNION", "EXPLORATORY_ROUTER", "EXPLORATORY_VALIDATION", "EXPLORATORY_EXIT", "RECENT_DISCOVERY_ONLY", "SCOUT_EDGE_CONTROLS_PASS", "FAST_SCREEN_ONLY"}
    contract_rows = [row for row in target_rows if row.get("status") not in exploratory_statuses]
    best_contract = contract_rows[0] if contract_rows else None
    robust = [row for row in target_rows if row.get("robust_pass")]
    # The 70k objective is per regime, not a pooled sum across regimes.  Keep
    # this view explicit so a strong sideways result cannot hide a missing or
    # weak high-volatility SHORT sleeve.
    regime_decision: dict[str, Any] = {}
    for regime in SHORT_DECLARED_REGIMES:
        raw_regime_rows = [row for row in target_rows if str(row.get("regime") or "").upper() == regime]
        # Legacy four-label artifacts may contain HIGH_VOL_TREND rows, but
        # that slot is intentionally empty in the current three-regime SHORT
        # program.  Keep those rows as historical evidence without letting
        # them masquerade as current search capacity.
        regime_rows = [] if regime in SHORT_EMPTY_SLOT_REGIMES else raw_regime_rows
        regime_rows.sort(key=lambda row: float(row.get("full_net_bps") or -1e18), reverse=True)
        regime_contract = [row for row in regime_rows if row.get("status") not in exploratory_statuses]
        regime_qualified = [row for row in regime_rows if row.get("qualified_target_hit")]
        best_regime = regime_rows[0] if regime_rows else None
        best_regime_contract = regime_contract[0] if regime_contract else None
        best_regime_qualified = regime_qualified[0] if regime_qualified else None
        regime_decision[regime] = {
            "best_observed_full_net_bps": best_regime.get("full_net_bps") if best_regime else None,
            "best_observed_artifact": best_regime.get("artifact") if best_regime else None,
            "best_contract_full_net_bps": best_regime_contract.get("full_net_bps") if best_regime_contract else None,
            "best_contract_artifact": best_regime_contract.get("artifact") if best_regime_contract else None,
            "best_qualified_full_net_bps": best_regime_qualified.get("full_net_bps") if best_regime_qualified else None,
            "best_qualified_artifact": best_regime_qualified.get("artifact") if best_regime_qualified else None,
            "target_bps": TARGET_BPS,
            "target_hit": bool(best_regime_contract and float(best_regime_contract.get("full_net_bps") or 0.0) >= TARGET_BPS),
            "qualified_target_hit": bool(best_regime_qualified),
            "candidate_count": len(regime_rows),
            "legacy_rows_ignored": len(raw_regime_rows) - len(regime_rows),
            "scope_status": "EMPTY_TRAIN_CAPACITY" if regime in SHORT_EMPTY_SLOT_REGIMES else "ACTIVE_RESEARCH_SCOPE",
        }
    active_regime_decisions = [regime_decision[regime] for regime in SHORT_ACTIVE_REGIMES]
    all_active_numeric = bool(active_regime_decisions) and all(item["target_hit"] for item in active_regime_decisions)
    any_active_numeric = any(item["target_hit"] for item in active_regime_decisions)
    all_active_qualified = bool(active_regime_decisions) and all(item["qualified_target_hit"] for item in active_regime_decisions)
    failure_counts: Counter[str] = Counter()
    for row in target_rows:
        regime = str(row.get("regime") or "").upper()
        if regime not in active_regime_set:
            continue
        for gate, status in (row.get("gate_statuses") or {}).items():
            if status == "FAIL":
                failure_counts[f"{regime}:{gate}"] += 1
    if all_active_qualified:
        recommendation = "TARGET_QUALIFIED"
    elif all_active_numeric:
        recommendation = "TARGET_OBSERVED_UNQUALIFIED"
    elif any_active_numeric:
        recommendation = "TARGET_PARTIAL_UNQUALIFIED"
    else:
        recommendation = "RESEARCH_MORE"
    return {
        "schema_version": "short_70k_target_audit_v1",
        "report": "SHORT_70K_TARGET_AUDIT",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "target": {
            "full_net_bps": SHORT_TARGET_BPS,
            "meaning": "research target, not an acceptance gate",
        },
        "decision": {
            "best_observed_full_net_bps": best.get("full_net_bps") if best else None,
            "best_observed_artifact": best.get("artifact") if best else None,
            "best_observed_family": best.get("family") if best else None,
            "distance_to_target_bps": (TARGET_BPS - float(best.get("full_net_bps") or 0.0)) if best else TARGET_BPS,
            "best_contract_full_net_bps": best_contract.get("full_net_bps") if best_contract else None,
            "best_contract_artifact": best_contract.get("artifact") if best_contract else None,
            "best_contract_family": best_contract.get("family") if best_contract else None,
            "distance_to_target_contract_bps": (TARGET_BPS - float(best_contract.get("full_net_bps") or 0.0)) if best_contract else TARGET_BPS,
            "robust_positive_count": len(robust),
            "short_over_70k": bool(best_contract and float(best_contract.get("full_net_bps") or 0.0) >= TARGET_BPS),
            "all_active_regimes_numeric_target_hit": all_active_numeric,
            "any_active_regime_numeric_target_hit": any_active_numeric,
            "all_active_regimes_qualified_target_hit": all_active_qualified,
            "qualified_short_over_70k": bool(
                all_active_qualified
                and best_contract
                and float(best_contract.get("full_net_bps") or 0.0) >= TARGET_BPS
            ),
            "recommendation": recommendation,
            "durability_gate": {
                "minimum_closed_trades": MINIMUM_CLOSED_TRADES,
                "failure_counts": dict(sorted(failure_counts.items())),
                "qualified_definition": "status PASS + every declared gate PASS + minimum closed trades + full target + positive holdout/stress",
            },
            "out_of_scope_best_observed_full_net_bps": out_of_scope_rows[0].get("full_net_bps") if out_of_scope_rows else None,
            "out_of_scope_best_observed_artifact": out_of_scope_rows[0].get("artifact") if out_of_scope_rows else None,
            "unclassified_best_observed_full_net_bps": unclassified_rows[0].get("full_net_bps") if unclassified_rows else None,
            "unclassified_best_observed_artifact": unclassified_rows[0].get("artifact") if unclassified_rows else None,
            "per_regime": regime_decision,
        },
        "scope": {"timeframe": "1h", "scope_days": 730, "symbols": list(SHORT_SYMBOLS), "headline_universe": "BTC/ETH/SOL", "regime_scope_version": SHORT_REGIME_SCOPE_VERSION, "active_regimes": list(SHORT_ACTIVE_REGIMES), "empty_slot_regimes": list(SHORT_EMPTY_SLOT_REGIMES)},
        "regime_capacity": {
            "scope_contract": scope_audit.get("scope_contract", {}),
            "scope": scope_audit.get("scope", {}),
            "pooled": scope_audit.get("pooled", {}),
            "status_by_regime": scope_audit.get("status_by_regime", {}),
        },
        "candidates": rows,
        "caveats": [
            "Recent, per-coin, shifted and 5M results are not interchangeable with the 730-day pooled full sample.",
            "Rows without an explicit declared regime are excluded from the per-regime target and retained only as unclassified evidence.",
            "Causal ML ranker rows are train-selected exploratory evidence; a full-sample value above 70k is not qualified when holdout or controls fail.",
            "target_numeric_hit and qualified_target_hit are intentionally separate; neither flag creates a candidate or shadow bundle.",
            "A PASS contract result below 70k remains a valid research observation, not a target hit.",
            "The SHORT target is per active regime: SIDEWAYS_LOWVOL and TRANSITION. HIGH_VOL_TREND is a declared empty-capacity slot; SIDEWAYS_SHOCK is outside the three-regime program.",
            "No row in this audit creates a candidate, shadow bundle, live configuration, or order.",
        ],
        "report_hash": canonical_hash({"target": TARGET_BPS, "candidates": rows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/short_70k_target_audit_20260902_scopefix.json")
    args = parser.parse_args()
    report = build()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["decision"], ensure_ascii=False))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
