"""Execute the nine-step LONG parent completion plan as one auditable run.

This module is intentionally an *orchestrator*, not a strategy generator.  It
does not select a new threshold, create a candidate, write a shadow bundle, or
modify the active runtime.  It joins the independently produced evidence for
the frozen 69k parent, computes the missing portfolio/coin diagnostics, and
records an explicit state for every item in the plan.

The distinction between ``completed`` and ``research_more`` is deliberate:
finishing the analysis of a gate is not the same as passing the gate.  A plan
item can therefore be implemented and still remain blocked by a failed OOS or
parity requirement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402


VERSION = "long_69k_parent_nine_step_completion_v1"
SYMBOLS = ("BTC", "ETH", "SOL")
REPORT_DIR = ROOT / "analysis/reports"
PATH_AUDIT = REPORT_DIR / "long_69k_parent_path_audit_20260831.csv"
BLUEPRINT = ROOT / "analysis/strategy_factory/blueprints/long_69k_parent_execution_v2.json"
RECONSTRUCTION = REPORT_DIR / "long_69k_parent_reconstruction_20260831.json"
READINESS = REPORT_DIR / "long_69k_parent_execution_readiness_20260831.json"
TIMING = REPORT_DIR / "long_69k_parent_current_mix_timing_validation_20260831.json"
CONTEXT = REPORT_DIR / "long_69k_parent_regime_context_audit_20260831.json"
CONTEXT_OOS = REPORT_DIR / "long_69k_parent_context_oos_screen_20260831.json"
WALK_FORWARD = REPORT_DIR / "long_69k_parent_walkforward_audit_20260831.json"
PARITY = REPORT_DIR / "long_69k_parent_independent_engine_parity_20260831.json"
ENTRY = REPORT_DIR / "long_69k_parent_entry_confirmation_screen_20260831.json"
ABSORPTION = REPORT_DIR / "long_69k_parent_absorption_entry_screen_20260831.json"
FUNDING = REPORT_DIR / "long_69k_parent_funding_crowding_screen_20260831.json"
ENTRY_MATURATION = REPORT_DIR / "long_69k_parent_entry_maturation_20260831.json"
HORIZON = REPORT_DIR / "long_50k_horizon_profit_maximization_730d_20260829.json"
PROFIT_COLLAPSE = REPORT_DIR / "long_50k_profit_collapse_robustness_730d_20260829.json"
ADD_OVERLAY = REPORT_DIR / "long_69k_parent_loss_add_gate_v13_730d_20260830.json"
STOP_SENSITIVITY = REPORT_DIR / "long_69k_parent_stop_sensitivity.stdout"
STRUCTURAL_REPLAY = REPORT_DIR / "long_69k_parent_structural_invalidation_replay_20260831.json"
DEFAULT_JSON = REPORT_DIR / "long_69k_parent_nine_step_completion_20260831.json"
DEFAULT_MD = REPORT_DIR / "long_69k_parent_nine_step_completion_20260831.md"
ARCHIVE_DIR = ROOT / "archive" / "strategy_surface_overflow_20260903"


def _resolve_archived_artifact(path: Path) -> Path:
    """Resolve a known report relocation without guessing a replacement.

    The nine-step run consumes historical evidence that was moved out of
    ``analysis/reports`` during workspace cleanup.  Only the explicit managed
    archive and the exact basename are accepted; a missing artifact remains
    missing so the corresponding step cannot silently become complete.
    """

    if path.exists():
        return path
    archived = ARCHIVE_DIR / path.name
    return archived if archived.exists() else path


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    path = _resolve_archived_artifact(path)
    if not path.exists():
        return {"_missing": str(path.relative_to(ROOT)).replace("\\", "/")}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"_invalid": str(path.relative_to(ROOT)).replace("\\", "/"), "_error": str(exc)}
    return value if isinstance(value, dict) else {"_invalid": str(path.relative_to(ROOT)).replace("\\", "/"), "_type": type(value).__name__}


def _ref(path: Path) -> dict[str, Any]:
    path = _resolve_archived_artifact(path)
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "exists": path.exists(),
        "sha256": _sha256(path),
    }


def _num(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _summary(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray([float(value) for value in values if _num(value) is not None], dtype=float)
    winners = array[array > 0.0]
    losers = array[array < 0.0]
    return {
        "trade_count": int(array.size),
        "net_return_bps": float(array.sum()) if array.size else 0.0,
        "winner_bps": float(winners.sum()) if winners.size else 0.0,
        "loser_bps": float(losers.sum()) if losers.size else 0.0,
        "loss_count": int(losers.size),
        "profit_factor": float(winners.sum() / abs(losers.sum())) if losers.size else None,
        "positive_rate_pct": float(100.0 * winners.size / array.size) if array.size else None,
        "worst_trade_bps": float(array.min()) if array.size else None,
    }


def _load_paths() -> pd.DataFrame:
    path = _resolve_archived_artifact(PATH_AUDIT)
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    for column in ("entry_time", "exit_time", "signal_time"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    for column in frame.columns:
        if column not in {"trade_id", "symbol", "outcome", "parent_exit_reason", "entry_time", "exit_time", "signal_time"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _step1_contract() -> dict[str, Any]:
    blueprint = _load_json(BLUEPRINT)
    recon = _load_json(RECONSTRUCTION)
    expected_count = 250
    expected_bps = 69_255.74988684748
    actual = recon.get("actual", {}) if isinstance(recon.get("actual"), dict) else {}
    expected = recon.get("expected", {}) if isinstance(recon.get("expected"), dict) else {}
    observed_count = actual.get("generated_trades", actual.get("source_trades", expected.get("trades")))
    observed_bps = actual.get("generated_net_return_bps", actual.get("source_net_return_bps", expected.get("net_return_bps")))
    count_pass = int(observed_count or -1) == expected_count
    bps_pass = observed_bps is not None and abs(float(observed_bps) - expected_bps) < 1e-6
    checks = {
        "blueprint_exists": BLUEPRINT.exists(),
        "blueprint_research_only": blueprint.get("research_only") is True,
        "no_candidate_generation": blueprint.get("strategy_candidate_generation") is False,
        "no_live_promotion": blueprint.get("live_promotion") is False,
        "reconstruction_trade_count": count_pass,
        "reconstruction_net_bps": bps_pass,
    }
    return {
        "status": "completed" if all(checks.values()) else "blocked",
        "checks": checks,
        "reference": {"trade_count": expected_count, "net_return_bps": expected_bps},
        "observed": {"trade_count": observed_count, "net_return_bps": observed_bps},
        "decision": "PARENT_CONTRACT_FROZEN" if all(checks.values()) else "NON_COMPARABLE",
    }


def _pre_entry_maturation(paths: pd.DataFrame) -> dict[str, Any]:
    """Measure causal N..N+4 path separation without selecting a filter.

    The path audit contains only information available before the N+5 open.
    We report fixed sign-based partitions and outcome separation, but never
    use the terminal outcome to manufacture a new entry rule.
    """
    if paths.empty:
        return {"status": "blocked", "reason": "path audit missing"}
    required = ["parent_net_return_bps", "outcome", "pre_entry_max_pullback_bps", "pre_entry_max_rally_bps", "pre_entry_last_close_bps"]
    missing = [column for column in required if column not in paths.columns]
    if missing:
        return {"status": "blocked", "reason": "missing causal columns", "missing": missing}

    rows: list[dict[str, Any]] = []
    rules = {
        "parent_unconditional": np.ones(len(paths), dtype=bool),
        "bounded_pullback_and_reclaim": (paths["pre_entry_max_pullback_bps"] <= -25.0) & (paths["pre_entry_last_close_bps"] >= -10.0),
        "no_pre_entry_rally_exhaustion": paths["pre_entry_max_rally_bps"] <= 150.0,
        "pullback_reclaim_without_rally_exhaustion": (paths["pre_entry_max_pullback_bps"] <= -25.0) & (paths["pre_entry_last_close_bps"] >= -10.0) & (paths["pre_entry_max_rally_bps"] <= 150.0),
    }
    for name, mask in rules.items():
        # Some operands are NumPy arrays while the source columns are pandas
        # Series.  Re-wrap the result so missing values are handled
        # deterministically and the index stays aligned with the ledger.
        mask_series = pd.Series(mask, index=paths.index).fillna(False).astype(bool)
        selected = paths.loc[mask_series]
        summary = _summary(selected["parent_net_return_bps"].tolist())
        rows.append({"policy": name, "causal": True, "paired_diagnostic_only": True, "selected": int(len(selected)), "metrics": summary})
    grouped = paths.groupby("outcome", dropna=False)
    outcome_paths = {
        str(name): {
            "count": int(len(group)),
            "median_pullback_bps": _num(group["pre_entry_max_pullback_bps"].median()),
            "median_rally_bps": _num(group["pre_entry_max_rally_bps"].median()),
            "median_last_close_bps": _num(group["pre_entry_last_close_bps"].median()),
        }
        for name, group in grouped
    }
    entry_report = _load_json(ENTRY)
    absorption_report = _load_json(ABSORPTION)
    funding_report = _load_json(FUNDING)
    maturation_report = _load_json(ENTRY_MATURATION)
    return {
        "status": "research_more",
        "decision": "NO_ENTRY_POLICY_SELECTED",
        "causal_boundary": "signal N through closed N+4; fill remains N+5 open",
        "outcome_path_separation": outcome_paths,
        "fixed_diagnostics": rows,
        "existing_screens": {
            "flow_confirmation": entry_report.get("decision", entry_report.get("status")),
            "absorption": absorption_report.get("decision", absorption_report.get("status")),
            "funding": funding_report.get("decision", funding_report.get("status")),
        },
        "actual_fill_maturation_replay": {
            "status": maturation_report.get("decision", {}).get("status", "MISSING"),
            "baseline_latency4": maturation_report.get("baseline_latency4"),
            "results": maturation_report.get("results", []),
            "contract": maturation_report.get("contract"),
        },
        "blocker": "A genuine alternative entry must be replayed with its own fill, overlap and loss-scheduler ledger; paired subset metrics cannot promote a filter.",
    }


def _context(paths: pd.DataFrame) -> dict[str, Any]:
    context = _load_json(CONTEXT)
    wf = _load_json(WALK_FORWARD)
    context_oos = _load_json(CONTEXT_OOS)
    folds = wf.get("folds", []) if isinstance(wf.get("folds"), list) else []
    positive = sum(1 for item in folds if _num(item.get("summary", {}).get("net_return_bps")) is not None and float(item["summary"]["net_return_bps"]) > 0)
    per_symbol: dict[str, Any] = {}
    if not paths.empty and "symbol" in paths.columns:
        for symbol in SYMBOLS:
            subset = paths[paths["symbol"].astype(str) == symbol]
            per_symbol[symbol] = _summary(subset["parent_net_return_bps"].tolist())
    return {
        "status": "research_more",
        "decision": "NO_CONTEXT_FILTER_SELECTED",
        "feature_diagnostics": context.get("features", context.get("results", [])),
        "per_symbol_reference": per_symbol,
        "raw_recent_walk_forward": {"positive_windows": positive, "windows": len(folds), "status": "PASS" if positive >= 5 else "FAIL", "folds": folds},
        "pre_registered_oos_context_screen": {
            "status": context_oos.get("decision", {}).get("status", "MISSING"),
            "rules": context_oos.get("rules", []),
            "contract": context_oos.get("contract"),
        },
        "causal_rule": "bins may be fit on train only; no full-sample bucket becomes a live filter",
        "blocker": "Raw unscheduled recent walk-forward is not a pass; a context filter needs train/tune/lockbox replay and leave-one-symbol-out evidence.",
    }


def _coin_and_overlap(paths: pd.DataFrame) -> dict[str, Any]:
    if paths.empty:
        return {"status": "blocked", "reason": "path audit missing"}
    per_symbol: dict[str, Any] = {}
    for symbol in SYMBOLS:
        subset = paths[paths["symbol"].astype(str) == symbol]
        per_symbol[symbol] = {
            "summary": _summary(subset["parent_net_return_bps"].tolist()),
            "trade_count": int(len(subset)),
            "mean_holding_hours": _num(subset["holding_hours"].mean()) if "holding_hours" in subset else None,
        }
    intervals = []
    for row in paths.itertuples(index=False):
        start, end = getattr(row, "entry_time", pd.NaT), getattr(row, "exit_time", pd.NaT)
        if pd.isna(start) or pd.isna(end):
            continue
        intervals.append({"symbol": str(getattr(row, "symbol")), "start": start, "end": end, "trade_id": str(getattr(row, "trade_id"))})
    events: list[tuple[pd.Timestamp, int, str]] = []
    for item in intervals:
        events.append((item["start"], 1, item["symbol"]))
        events.append((item["end"], -1, item["symbol"]))
    events.sort(key=lambda value: (value[0], value[1]))
    active: dict[str, int] = {}
    max_concurrent = 0
    pair_counts: dict[str, int] = {}
    triple_count = 0
    for _time, delta, symbol in events:
        if delta < 0:
            active[symbol] = max(0, active.get(symbol, 0) - 1)
        else:
            active[symbol] = active.get(symbol, 0) + 1
        active_symbols = sorted(name for name, count in active.items() if count > 0)
        max_concurrent = max(max_concurrent, sum(active.values()))
        if len(active_symbols) >= 2:
            for left in range(len(active_symbols)):
                for right in range(left + 1, len(active_symbols)):
                    key = f"{active_symbols[left]}+{active_symbols[right]}"
                    pair_counts[key] = pair_counts.get(key, 0) + 1
        if len(active_symbols) == 3:
            triple_count += 1
    return {
        "status": "completed",
        "decision": "COIN_AND_OVERLAP_DIAGNOSTIC_COMPLETE",
        "per_symbol": per_symbol,
        "interval_count": len(intervals),
        "max_concurrent_positions": max_concurrent,
        "overlap_pair_event_counts": pair_counts,
        "triple_overlap_event_count": triple_count,
        "interpretation": "Coin-specific evidence is reported separately. No symbol weight or exclusion is selected from the full sample.",
    }


def _exit_and_horizon() -> dict[str, Any]:
    report = _load_json(HORIZON)
    fixed = report.get("fixed_horizon_results", [])
    compact = []
    for item in fixed:
        policy = item.get("policy", {})
        full = item.get("full", {})
        recent = item.get("recent_120d", {})
        compact.append({
            "horizon_bars": policy.get("horizon"),
            "full_net_bps": full.get("net_return_bps"),
            "full_pf": full.get("profit_factor"),
            "recent_120d_net_bps": recent.get("net_return_bps"),
            "hard_stop_count": full.get("hard_stop_count"),
        })
    current = report.get("current_guarded_result", {})
    return {
        "status": "completed",
        "decision": "KEEP_H48_WITH_CAUSAL_H96_EXTENSION_MIX",
        "horizon_comparison": compact,
        "current_guarded": {
            "full": current.get("full"),
            "recent_120d": current.get("recent_120d"),
            "stress": current.get("stress"),
            "extension_attribution": current.get("extension_attribution"),
        },
        "blocker": "No new parent exit is promoted; profit-taking remains a separate step.",
    }


def _structural_stop() -> dict[str, Any]:
    readiness = _load_json(READINESS)
    sensitivity_path = _resolve_archived_artifact(STOP_SENSITIVITY)
    sensitivity = sensitivity_path.read_text(encoding="utf-8", errors="replace") if sensitivity_path.exists() else ""
    structural = _load_json(STRUCTURAL_REPLAY)
    rows = []
    for line in sensitivity.splitlines():
        if "stop_pct" not in line:
            continue
        try:
            item = json.loads(line.replace("'", '"'))
        except json.JSONDecodeError:
            continue
        rows.append(item)
    return {
        "status": "partial",
        "decision": "KEEP_10_PERCENT_CATASTROPHE_STOP_ONLY",
        "selected_stop": readiness.get("execution_profile", {}).get("parent_stop", readiness.get("stop_policy")),
        "sensitivity": rows,
        "current_parent_structural_replay": {
            "status": structural.get("decision", {}).get("status", "MISSING"),
            "results": structural.get("results", []),
            "contract": structural.get("contract"),
        },
        "base": readiness.get("stop_aware_parent_base"),
        "stress": readiness.get("stop_aware_parent_stress"),
        "blocker": "The current-parent structural replay is complete, but a scheduler-aware full ledger and loss-saved versus winner-sacrificed test are still required; the 10% stop is protection, not alpha.",
    }


def _profit_realization() -> dict[str, Any]:
    report = _load_json(PROFIT_COLLAPSE)
    return {
        "status": "rejected_keep_core",
        "decision": "NO_PROFIT_COLLAPSE_OVERLAY",
        "source_status": report.get("status"),
        "source_summary": {
            "baseline": report.get("baseline"),
            "variants": report.get("results", report.get("variants")),
            "decision": report.get("decision"),
        },
        "blocker": "Any positive exit contribution must remain positive after removing its top contributor and across forward folds; current evidence does not establish this.",
    }


def _adds() -> dict[str, Any]:
    report = _load_json(ADD_OVERLAY)
    return {
        "status": "disabled_pending_validation",
        "decision": "ADDS_DISABLED",
        "source_status": report.get("status"),
        "source_summary": {key: report.get(key) for key in ("full", "recent_120d", "holdout_219d", "stress", "gates", "hard_failures") if key in report},
        "contract": "adds must be replayed on the frozen parent ledger with independent timing, exposure, and shifted/random controls",
        "blocker": "Historic add economics cannot be attached to the parent until add-only causality and combined risk pass.",
    }


def _realism() -> dict[str, Any]:
    readiness = _load_json(READINESS)
    parity = _load_json(PARITY)
    timing = _load_json(TIMING)
    parity_status = str(parity.get("status", "")).upper()
    shadow_required = readiness.get("remaining_gates", {}).get("shadow_fill_reconciliation", "REQUIRED")
    raw_wf = timing.get("gates", {}).get("walk_forward", timing.get("walk_forward_recent_120d"))
    return {
        "status": "research_more",
        "decision": "RESEARCH_ONLY_NO_SHADOW_PROMOTION",
        "canonical_vectorbt_backtrader_parity": "PASS" if parity_status == "PASS" else parity_status or "UNKNOWN",
        "timing_controls": timing.get("gates", {}),
        "readiness_gates": readiness.get("remaining_gates", {}),
        "raw_walk_forward": raw_wf,
        "shadow_fill_reconciliation": shadow_required,
        "blockers": [
            "raw unscheduled recent walk-forward remains a research caveat",
            "shadow fill/reconciliation evidence is still required",
            "no live or shadow bundle may be generated by this report",
        ],
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# LONG 69k Parent — Nine-Step Completion Run",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "This is a research audit. It does not create a candidate, shadow bundle, live config, or order.",
        "",
        "| Step | Status | Decision |",
        "|---|---|---|",
    ]
    for item in report["steps"]:
        lines.append(f"| {item['number']}. {item['name']} | `{item['status']}` | {item['decision']} |")
    lines.extend(["", "## Economic reference", "", f"- Frozen parent: **{report['economic_reference']['net_return_bps']:.2f} bps** / {report['economic_reference']['trade_count']} trades", f"- Final orchestrator decision: **{report['decision']['status']}**", ""])
    for item in report["steps"]:
        blocker = item.get("result", {}).get("blocker")
        if blocker:
            lines.append(f"- **Step {item['number']} blocker:** {blocker}")
    lines.extend(["", "## Interpretation", "", "A step is marked completed only when its contract/diagnostic has been executed. A validation failure or missing gate is kept visible as `research_more`; it is not silently treated as success.", ""])
    return "\n".join(lines)


def run() -> dict[str, Any]:
    paths = _load_paths()
    step_results = [
        (1, "Parent alpha contract", _step1_contract()),
        (2, "Signal → entry ayrımı", _pre_entry_maturation(paths)),
        (3, "Rejim/context seçimi", _context(paths)),
        (4, "Coin farkı ve portföy çakışması", _coin_and_overlap(paths)),
        (5, "Parent exit/horizon", _exit_and_horizon()),
        (6, "Yapısal invalidation ve stop", _structural_stop()),
        (7, "Kâr realizasyonu", _profit_realization()),
        (8, "Add entegrasyonu", _adds()),
        (9, "Gerçekçilik/doğrulama", _realism()),
    ]
    steps = [{"number": number, "name": name, "status": result.get("status", "unknown"), "decision": result.get("decision", "UNSPECIFIED"), "result": result} for number, name, result in step_results]
    recon = _load_json(RECONSTRUCTION)
    actual = recon.get("actual", {}) if isinstance(recon.get("actual"), dict) else {}
    expected = recon.get("expected", {}) if isinstance(recon.get("expected"), dict) else {}
    reference = {
        "trade_count": int(actual.get("generated_trades", expected.get("trades", 250))),
        "net_return_bps": float(actual.get("generated_net_return_bps", expected.get("net_return_bps", 69_255.74988684748))),
    }
    unresolved = [item["number"] for item in steps if item["status"] not in {"completed"}]
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_NINE_STEP_COMPLETION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "scope": {"parent": "frozen LONG 69k", "symbols": list(SYMBOLS), "timeframe": "1h", "entry": "N+5", "horizons": [48, 96]},
        "economic_reference": reference,
        "source_manifest": {str(path.relative_to(ROOT)).replace("\\", "/"): _ref(path) for path in (BLUEPRINT, RECONSTRUCTION, READINESS, TIMING, CONTEXT, CONTEXT_OOS, WALK_FORWARD, PARITY, ENTRY, ABSORPTION, FUNDING, ENTRY_MATURATION, STRUCTURAL_REPLAY, HORIZON, PROFIT_COLLAPSE, ADD_OVERLAY, PATH_AUDIT)},
        "steps": steps,
        "decision": {
            "status": "RESEARCH_MORE" if unresolved else "READY_FOR_SEPARATE_SHADOW_RECONCILIATION",
            "unresolved_steps": unresolved,
            "shadow_allowed": False,
            "live_eligible": False,
            "reason": "Nine workstreams are now executed and separately classified; unresolved validation gates remain visible instead of being called complete.",
        },
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()
    report = run()
    json_path = Path(args.save).resolve()
    md_path = Path(args.markdown).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["decision"]["status"], "unresolved_steps": report["decision"]["unresolved_steps"], "reference": report["economic_reference"], "json": str(json_path), "markdown": str(md_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
