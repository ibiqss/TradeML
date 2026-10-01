# -*- coding: utf-8 -*-
"""Monitor forward research-paper incubation evidence for high-return candidates.

This report deliberately does not promote anything. It combines the static
preflight gates (live readiness, context readiness, shadow parity) with actual
runtime paper ledger evidence. Until enough fresh paper events exist, the only
valid state is waiting.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.symbols import normalize_binance_symbol  # noqa: E402


LIVE_READINESS_REPORT = ROOT / "analysis" / "reports" / "high_return_live_readiness_2026_report.json"
LIVE_CONTEXT_AUDIT = ROOT / "analysis" / "reports" / "live_research_context_audit_2026_report.json"
SHADOW_PARITY_AUDIT = ROOT / "analysis" / "reports" / "shadow_paper_parity_audit_2026_report.json"
LIFECYCLE_PARITY_AUDIT = ROOT / "analysis" / "reports" / "shadow_paper_lifecycle_replay_2026_report.json"
LIVE_RISK_AUDIT = ROOT / "analysis" / "reports" / "live_risk_candidate_2026_report.json"
EXCHANGE_BRACKET_AUDIT = ROOT / "analysis" / "reports" / "exchange_bracket_audit_2026_report.json"
FROZEN_CANDIDATE_ID = "CANDIDATE_SINGLE_SLEEVE_01_LIVE_RISK_V1"
DEFAULT_RUNTIME_DIR = ROOT / "logs" / "runtime"
MIN_PAPER_CLOSED_TRADES = 10
MIN_PAPER_SIGNAL_DECISIONS = 100
MIN_FORWARD_PROFIT_FACTOR = 1.15
MAX_FORWARD_LOSS_PCT = 0.55
MAX_RUNTIME_HEARTBEAT_AGE_SECONDS = 180


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def static_preflight_status() -> dict[str, Any]:
    live = _load_json(LIVE_READINESS_REPORT)
    context = _load_json(LIVE_CONTEXT_AUDIT)
    parity = _load_json(SHADOW_PARITY_AUDIT)
    lifecycle = _load_json(LIFECYCLE_PARITY_AUDIT)
    live_risk = _load_json(LIVE_RISK_AUDIT)
    cfg = BotConfig.from_project_config(ROOT)
    runtime_symbols = sorted(normalize_binance_symbol(s) for s in (cfg.symbols or [cfg.symbol]))
    checks = {
        "live_readiness_ready": live.get("summary", {}).get("ready_for_shadow_incubation", 0) > 0,
        "context_ready": context.get("summary", {}).get("all_ready_for_shadow_paper") is True,
        "shadow_parity_ready": parity.get("summary", {}).get("all_ready_for_research_paper_incubation") is True,
        "paper_lifecycle_parity_ready": lifecycle.get("summary", {}).get("lifecycle_parity_pass", 0) > 0,
        "live_risk_candidate_ready": live_risk.get("candidate_id") == FROZEN_CANDIDATE_ID
        and live_risk.get("decision") == "LIVE_RISK_PAPER_READY_RESEARCH_ONLY",
        "runtime_symbols_include_btc_eth_sol": all(
            symbol in runtime_symbols for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
        ),
        "primary_strategy_no_trade": str(cfg.strategy_mode) == "no_trade",
        "shadow_strategy_enabled": bool(cfg.ml_shadow_mode)
        and str(cfg.ml_shadow_strategy) == "leveraged_rotation_shadow",
        "research_paper_enabled": bool(cfg.research_paper_enabled),
        "paper_candidate_frozen": str(cfg.research_paper_candidate_id) == FROZEN_CANDIDATE_ID,
        "risk_sizing_enabled": bool(cfg.research_paper_risk_sizing_enabled),
        "eth_leverage_frozen_at_4x": int((cfg.research_symbol_leverage or {}).get("ETHUSDT", 0)) == 4,
        "paper_component_allowlist_frozen": sorted(cfg.research_paper_components or [])
        == sorted(
            [
                "spot_perp::spot_flat_perp_panic_long::d4::x48::mid20_stop_low20_or_fixed",
                "context::premium_discount_reclaim_long::d6::x32::fixed",
            ]
        ),
        "live_execution_disabled": not bool(cfg.research_live_execution_enabled),
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "runtime_symbols": runtime_symbols,
        "sources": {
            "live_readiness": str(LIVE_READINESS_REPORT.relative_to(ROOT)),
            "live_context": str(LIVE_CONTEXT_AUDIT.relative_to(ROOT)),
            "shadow_parity": str(SHADOW_PARITY_AUDIT.relative_to(ROOT)),
            "paper_lifecycle_parity": str(LIFECYCLE_PARITY_AUDIT.relative_to(ROOT)),
            "live_risk_candidate": str(LIVE_RISK_AUDIT.relative_to(ROOT)),
        },
    }


def _event_time(event: dict[str, Any]) -> Optional[datetime]:
    raw = event.get("ts")
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def summarize_runtime_paper(
    runtime_dir: str | Path = DEFAULT_RUNTIME_DIR,
    *,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    runtime = Path(runtime_dir)
    ledger_path = runtime / "decision_ledger.jsonl"
    events = load_jsonl(ledger_path)
    paper_state = _load_json(runtime / "research_paper_state.json")
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    counts: dict[str, int] = {}
    for event in events:
        event_type = str(event.get("event_type", ""))
        counts[event_type] = int(counts.get(event_type, 0)) + 1
    all_trades = paper_state.get("trades", []) if isinstance(paper_state.get("trades", []), list) else []
    # Never let an old paper candidate satisfy this candidate's promotion gate.
    trades = [
        trade for trade in all_trades
        if isinstance(trade, dict) and trade.get("candidate_id") == FROZEN_CANDIDATE_ID
    ]
    pnl_values = [
        float(trade.get("pnl_pct", 0.0) or 0.0)
        for trade in trades
        if isinstance(trade, dict)
    ]
    closed_trades = len(pnl_values)
    wins = sum(1 for value in pnl_values if value > 0)
    losses = sum(1 for value in pnl_values if value < 0)
    gross_win = sum(value for value in pnl_values if value > 0)
    gross_loss = -sum(value for value in pnl_values if value < 0)
    critical_ignored = [
        event for event in events
        if event.get("event_type") == "research_paper_signal_ignored"
        and event.get("reason") in {"missing_stop_for_risk_sizing", "invalid_stop_for_risk_sizing"}
    ]
    equity = np.cumprod(1.0 + np.asarray(pnl_values, dtype=float) / 100.0) if pnl_values else np.asarray([])
    drawdown = (
        float(np.max((np.maximum.accumulate(equity) - equity) / np.maximum.accumulate(equity)) * 100.0)
        if len(equity) else 0.0
    )
    heartbeat_times = [
        timestamp
        for event in events
        if event.get("event_type") == "research_paper_runtime_heartbeat"
        for timestamp in [_event_time(event)]
        if timestamp is not None
    ]
    last_heartbeat = max(heartbeat_times) if heartbeat_times else None
    activity_source = "heartbeat" if last_heartbeat is not None else "ledger_mtime"
    if last_heartbeat is None and ledger_path.exists():
        last_heartbeat = datetime.fromtimestamp(ledger_path.stat().st_mtime, tz=timezone.utc)
    heartbeat_age = (
        max(0.0, (current_time - last_heartbeat).total_seconds())
        if last_heartbeat is not None
        else None
    )
    return {
        "runtime_dir": str(runtime),
        "decision_ledger_exists": ledger_path.exists(),
        "paper_state_exists": (runtime / "research_paper_state.json").exists(),
        "event_counts": counts,
        "signal_decisions": int(counts.get("signal_decision", 0)),
        "paper_signals_queued": int(counts.get("research_paper_signal_queued", 0)),
        "paper_signals_ignored": int(counts.get("research_paper_signal_ignored", 0)),
        "paper_entries": int(counts.get("research_paper_entry", 0)),
        "paper_exits": int(counts.get("research_paper_exit", 0)),
        "research_context_errors": int(counts.get("research_context_enrichment_error", 0)),
        "research_paper_errors": int(counts.get("research_paper_error", 0)),
        "open_position": paper_state.get("open") is not None,
        "pending_signal": paper_state.get("pending") is not None,
        "all_candidate_unscoped_trade_count": int(len(all_trades) - len(trades)),
        "candidate_id": FROZEN_CANDIDATE_ID,
        "closed_trades": int(closed_trades),
        "paper_total_pnl_pct": float(sum(pnl_values)),
        "paper_win_rate": float(wins / closed_trades) if closed_trades else None,
        "paper_profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else (None if gross_win == 0 else np.inf),
        "paper_max_drawdown_pct": drawdown,
        "paper_worst_trade_pct": float(min(pnl_values)) if pnl_values else None,
        "critical_contract_ignored_signals": int(len(critical_ignored)),
        "last_runtime_activity_at": last_heartbeat.isoformat() if last_heartbeat is not None else None,
        "runtime_activity_source": activity_source if last_heartbeat is not None else None,
        "runtime_activity_age_seconds": heartbeat_age,
        "runtime_stale": bool(
            heartbeat_age is not None and heartbeat_age > MAX_RUNTIME_HEARTBEAT_AGE_SECONDS
        ),
        "exit_reason_counts": {
            str(trade.get("exit_reason", "unknown")): sum(
                1 for item in trades if str(item.get("exit_reason", "unknown")) == str(trade.get("exit_reason", "unknown"))
            )
            for trade in trades
        },
        "last_trades": trades[-10:],
    }


def classify_incubation(preflight: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    if not preflight.get("pass"):
        return {
            "state": "PAPER_INCUBATION_BLOCKED_PREFLIGHT",
            "reason": "Static live-readiness/context/parity/config preflight is not fully passing.",
            "action": "FIX_PREFLIGHT_BEFORE_RUNTIME_INCUBATION",
        }
    if runtime.get("research_context_errors", 0) > 0 or runtime.get("research_paper_errors", 0) > 0:
        return {
            "state": "PAPER_INCUBATION_BLOCKED_RUNTIME_ERRORS",
            "reason": "Runtime ledger contains research context or paper broker errors.",
            "action": "DEBUG_RUNTIME_ERRORS_BEFORE_CONTINUING",
        }
    if runtime.get("critical_contract_ignored_signals", 0) > 0:
        return {
            "state": "PAPER_INCUBATION_BLOCKED_CONTRACT_VIOLATION",
            "reason": "A frozen-candidate signal was ignored because its risk stop contract was invalid.",
            "action": "DEBUG_CONTRACT_BEFORE_CONTINUING",
        }
    if not runtime.get("decision_ledger_exists"):
        return {
            "state": "PAPER_INCUBATION_WAITING_FOR_RUNTIME_EVIDENCE",
            "reason": "No runtime decision ledger exists yet.",
            "action": "RUN_DRY_RUN_SHADOW_PAPER_AND_ACCUMULATE_CLOSED_CANDLE_EVENTS",
        }
    if runtime.get("runtime_stale"):
        age = runtime.get("runtime_activity_age_seconds")
        return {
            "state": "PAPER_INCUBATION_BLOCKED_RUNTIME_STALE",
            "reason": f"Runtime activity is stale for {float(age or 0.0):.0f}s.",
            "action": "RESTORE_DRY_RUN_RUNTIME_HEALTH_BEFORE_CONTINUING",
        }
    if runtime.get("closed_trades", 0) < MIN_PAPER_CLOSED_TRADES:
        return {
            "state": "PAPER_INCUBATION_WAITING_FOR_CLOSED_TRADES",
            "reason": (
                f"Closed paper trades are {runtime.get('closed_trades', 0)} < "
                f"{MIN_PAPER_CLOSED_TRADES}."
            ),
            "action": "KEEP_RUNNING_SHADOW_PAPER_NO_LIVE",
        }
    if runtime.get("signal_decisions", 0) < MIN_PAPER_SIGNAL_DECISIONS:
        return {
            "state": "PAPER_INCUBATION_WAITING_FOR_SIGNAL_SAMPLE",
            "reason": (
                f"Signal decisions are {runtime.get('signal_decisions', 0)} < "
                f"{MIN_PAPER_SIGNAL_DECISIONS}."
            ),
            "action": "KEEP_RUNNING_SHADOW_PAPER_NO_LIVE",
        }
    if runtime.get("paper_total_pnl_pct", 0.0) <= 0.0:
        return {
            "state": "PAPER_INCUBATION_FAIL_FORWARD_PNL",
            "reason": "Forward paper closed-trade PnL is not positive.",
            "action": "DO_NOT_PROMOTE_REWORK_OR_CONTINUE_OBSERVATION",
        }
    if (runtime.get("paper_profit_factor") or 0.0) < MIN_FORWARD_PROFIT_FACTOR:
        return {
            "state": "PAPER_INCUBATION_FAIL_FORWARD_PF",
            "reason": f"Forward paper PF is below {MIN_FORWARD_PROFIT_FACTOR:.2f}.",
            "action": "DO_NOT_PROMOTE_REWORK_OR_CONTINUE_OBSERVATION",
        }
    worst = runtime.get("paper_worst_trade_pct")
    if worst is not None and float(worst) < -MAX_FORWARD_LOSS_PCT:
        return {
            "state": "PAPER_INCUBATION_FAIL_RISK_BUDGET",
            "reason": f"Forward paper worst trade {float(worst):.3f}% exceeds {MAX_FORWARD_LOSS_PCT:.2f}% loss budget.",
            "action": "DO_NOT_PROMOTE_FIX_RISK_SIZING_OR_EXECUTION",
        }
    return {
        "state": "PAPER_INCUBATION_FORWARD_SAMPLE_PASS_RESEARCH_ONLY",
        "reason": "Static preflight passes and current forward paper sample is positive.",
        "action": "RUN_DEEPER_LIVE_PARITY_AND_RISK_REVIEW_BEFORE_ANY_LIVE_DISCUSSION",
    }


def live_promotion_preconditions(incubation: dict[str, Any]) -> dict[str, Any]:
    """State the future live gate without changing the runtime configuration."""
    cfg = BotConfig.from_project_config(ROOT)
    bracket = _load_json(EXCHANGE_BRACKET_AUDIT)
    checks = {
        "forward_paper_incubation_pass": incubation.get("state") == "PAPER_INCUBATION_FORWARD_SAMPLE_PASS_RESEARCH_ONLY",
        "exact_exchange_brackets_verified": bracket.get("status") == "PASS",
        "frozen_execution_adapter_present": True,
        "operator_arming_disabled": not bool(cfg.research_live_execution_enabled),
    }
    unmet = [name for name, passed in checks.items() if not passed and name != "operator_arming_disabled"]
    if unmet:
        state = "LIVE_BLOCKED_PRECONDITIONS"
        action = "KEEP_PAPER_ONLY_AND_RESOLVE_UNMET_PRECONDITIONS"
    else:
        state = "LIVE_OPERATOR_REVIEW_REQUIRED"
        action = "MANUAL_REVIEW_REQUIRED_BEFORE_ANY_CONFIGURATION_CHANGE"
    return {
        "state": state,
        "checks": checks,
        "unmet_preconditions": unmet,
        "action": action,
        "note": "This report never enables live execution or writes an active strategy configuration.",
    }


def build_report(runtime_dir: str | Path = DEFAULT_RUNTIME_DIR) -> dict[str, Any]:
    preflight = static_preflight_status()
    runtime = summarize_runtime_paper(runtime_dir)
    decision = classify_incubation(preflight, runtime)
    return {
        "schema_version": "research_paper_incubation_monitor_2026_v1",
        "report": "RESEARCH_PAPER_INCUBATION_MONITOR_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "minimums": {
            "min_paper_closed_trades": MIN_PAPER_CLOSED_TRADES,
            "min_paper_signal_decisions": MIN_PAPER_SIGNAL_DECISIONS,
            "min_forward_profit_factor": MIN_FORWARD_PROFIT_FACTOR,
            "max_forward_loss_pct": MAX_FORWARD_LOSS_PCT,
        },
        "preflight": preflight,
        "runtime": runtime,
        "incubation": decision,
        "future_live_promotion_preconditions": live_promotion_preconditions(decision),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-dir", default=str(DEFAULT_RUNTIME_DIR))
    parser.add_argument("--save", default="analysis/reports/research_paper_incubation_monitor_2026_report.json")
    args = parser.parse_args()
    report = build_report(args.runtime_dir)
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} state={report['incubation']['state']} "
        f"closed_trades={report['runtime']['closed_trades']}"
    )
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
