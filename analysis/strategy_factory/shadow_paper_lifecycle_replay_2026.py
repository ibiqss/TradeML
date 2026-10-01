# -*- coding: utf-8 -*-
"""Historical lifecycle replay for the research paper broker.

Signal parity alone is insufficient: this audit runs accepted research events
through the actual paper state machine and compares fills, exits, costs and
risk scaling with the frozen portfolio ledger. It never touches live runtime
state and never promotes a strategy.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.shadow_paper_parity_audit_2026 import (  # noqa: E402
    enriched_symbol_frame,
    load_accepted_ledger,
    load_ready_candidates,
    shadow_decision_at,
)
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.research_paper import ResearchPaperBroker  # noqa: E402
from live_trading.core.risk_engine import RiskEngine  # noqa: E402


SYMBOL_ORDER = ("BTC", "SOL", "ETH")
LIVE_RISK_LEDGER = ROOT / "analysis" / "reports" / "live_risk_candidate_2026_ledger.parquet"
LIVE_RISK_CANDIDATE_ID = "CANDIDATE_SINGLE_SLEEVE_01_LIVE_RISK_V1"


def overlay_contract(expected: pd.DataFrame) -> dict[str, Any]:
    overlays = sorted(str(value) for value in expected.get("overlay", pd.Series(dtype=str)).dropna().unique())
    coherent = len(overlays) == 1
    overlay = overlays[0] if coherent else None
    return {
        "overlays": overlays,
        "coherent": coherent,
        "overlay": overlay,
        "reason": None if coherent else "Candidate mixes pre-applied risk overlays and has no single executable risk policy.",
    }


def _paper_config(overlay: str, components: list[str]) -> BotConfig:
    cfg = BotConfig()
    cfg.research_symbol_leverage = {"BTCUSDT": 5, "SOLUSDT": 4, "ETHUSDT": 5}
    cfg.research_overlay_enabled = overlay.startswith("cooldown_")
    cfg.research_overlay_loss_trigger_pct = -5.0
    cfg.research_overlay_cooldown_trades = 5
    cfg.research_overlay_cooldown_scale = 0.25
    cfg.research_paper_components = list(components)
    return cfg


def _live_risk_paper_config(components: list[str]) -> BotConfig:
    cfg = _paper_config("static_live_risk_v1", components)
    cfg.research_paper_candidate_id = LIVE_RISK_CANDIDATE_ID
    cfg.research_symbol_leverage = {"BTCUSDT": 5, "SOLUSDT": 4, "ETHUSDT": 4}
    cfg.risk_per_trade = 0.05
    cfg.research_paper_risk_budget_pct = 0.05
    cfg.research_paper_risk_sizing_enabled = True
    cfg.research_paper_wallet_utilization = 0.85
    cfg.research_paper_catastrophic_stop_pct = 0.065
    return cfg


def _expected_for_candidate(candidate_id: str, ledger: pd.DataFrame) -> pd.DataFrame:
    return ledger.loc[
        (ledger["portfolio_candidate_id"] == candidate_id)
        & (ledger["portfolio_decision"] == "PORTFOLIO_INCUBATION_READY_RESEARCH_ONLY")
    ].sort_values(["entry_time", "symbol", "component"], kind="mergesort").reset_index(drop=True)


def _decision_map(expected: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> dict[tuple[str, pd.Timestamp], dict[str, Any]]:
    decisions: dict[tuple[str, pd.Timestamp], dict[str, Any]] = {}
    for _, row in expected.iterrows():
        symbol = str(row["symbol"]).upper()
        signal_time = pd.Timestamp(row["signal_time"])
        decision = shadow_decision_at(symbol, signal_time, frames[symbol])
        metadata = decision.get("metadata") or {}
        if decision.get("signal") == "LONG" and metadata.get("component") == row["component"]:
            decisions[(symbol, signal_time)] = decision
    return decisions


def _compare_lifecycle(expected: pd.DataFrame, actual: pd.DataFrame) -> dict[str, Any]:
    fields = ("entry_time", "exit_time", "exit_reason", "entry_price", "exit_price", "portfolio_return_pct")
    mismatches: list[dict[str, Any]] = []
    matched = 0
    for _, row in expected.iterrows():
        if actual.empty:
            candidates = actual
        else:
            candidates = actual.loc[
                (actual["symbol_key"] == str(row["symbol"]).upper())
                & (actual["component"] == row["component"])
                & (pd.to_datetime(actual["entry_time"]) == pd.Timestamp(row["entry_time"]))
            ]
        if candidates.empty:
            mismatches.append({"symbol": row["symbol"], "entry_time": pd.Timestamp(row["entry_time"]).isoformat(), "reason": "missing_trade"})
            continue
        got = candidates.iloc[0]
        checks = {
            "exit_time": pd.Timestamp(got["exit_time"]) == pd.Timestamp(row["exit_time"]),
            "exit_reason": str(got["exit_reason"]) == str(row["exit_reason"]),
            "entry_price": bool(np.isclose(float(got["entry_price"]), float(row["entry_price"]), rtol=0.0, atol=1e-8)),
            "exit_price": bool(np.isclose(float(got["exit_price"]), float(row["exit_price"]), rtol=0.0, atol=1e-8)),
            "portfolio_return_pct": bool(np.isclose(float(got["pnl_pct"]), float(row["portfolio_return_pct"]), rtol=0.0, atol=1e-8)),
        }
        if all(checks.values()):
            matched += 1
        else:
            mismatches.append(
                {
                    "symbol": row["symbol"],
                    "entry_time": pd.Timestamp(row["entry_time"]).isoformat(),
                    "failed_fields": [name for name, ok in checks.items() if not ok],
                    "expected": {name: _json_safe(row[name]) for name in fields},
                    "actual": {
                        "entry_time": got["entry_time"],
                        "exit_time": got["exit_time"],
                        "exit_reason": got["exit_reason"],
                        "entry_price": got["entry_price"],
                        "exit_price": got["exit_price"],
                        "portfolio_return_pct": got["pnl_pct"],
                    },
                }
            )
    extra = max(0, int(len(actual) - matched))
    return {
        "expected_trades": int(len(expected)),
        "actual_trades": int(len(actual)),
        "matched_trades": int(matched),
        "mismatch_count": int(len(mismatches)),
        "extra_trade_count_upper_bound": extra,
        "match_rate": float(matched / len(expected)) if len(expected) else 1.0,
        "mismatches": mismatches[:25],
        "pass": matched == len(expected) and len(actual) == len(expected),
    }


def replay_candidate(
    candidate: dict[str, Any],
    ledger: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    runtime_root: Path,
) -> dict[str, Any]:
    candidate_id = str(candidate["candidate_id"])
    expected = _expected_for_candidate(candidate_id, ledger)
    contract = overlay_contract(expected)
    if not contract["coherent"]:
        return {
            "candidate_id": candidate_id,
            "overlay_contract": contract,
            "decision": "BLOCKED_MIXED_RISK_OVERLAYS",
            "lifecycle_parity": None,
        }

    runtime_dir = runtime_root / candidate_id
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    risk = RiskEngine(
        _paper_config(str(contract["overlay"]), sorted(expected["component"].astype(str).unique())),
        state_file=runtime_dir / "risk_state.json",
    )
    broker = ResearchPaperBroker(runtime_dir, risk)
    symbols = [symbol for symbol in SYMBOL_ORDER if symbol in set(expected["symbol"].astype(str).str.upper())]
    decisions = _decision_map(expected, frames)
    start = pd.Timestamp(expected["signal_time"].min())
    end = pd.Timestamp(expected["exit_time"].max())
    timeline = sorted(set().union(*(set(frames[symbol].loc[start:end].index) for symbol in symbols)))
    event_counts: dict[str, int] = {}
    for timestamp in timeline:
        for symbol in symbols:
            if timestamp not in frames[symbol].index:
                continue
            decision = decisions.get((symbol, pd.Timestamp(timestamp)))
            events = broker.process(
                f"{symbol}/USDT",
                timestamp,
                frames[symbol].loc[[timestamp]],
                decision,
            )
            for event in events:
                key = str(event.get("event_type", "unknown"))
                event_counts[key] = event_counts.get(key, 0) + 1
    actual = pd.DataFrame(broker.state.get("trades", []))
    if not actual.empty:
        actual["symbol_key"] = actual["symbol"].astype(str).str.upper().str.replace("/", "", regex=False).str.replace("USDT", "", regex=False)
    parity = _compare_lifecycle(expected, actual)
    return {
        "candidate_id": candidate_id,
        "overlay_contract": contract,
        "event_counts": event_counts,
        "lifecycle_parity": parity,
        "decision": "PAPER_LIFECYCLE_PARITY_PASS" if parity["pass"] else "PAPER_LIFECYCLE_PARITY_BLOCKED",
    }


def replay_live_risk_candidate(frames: dict[str, pd.DataFrame], runtime_root: Path) -> dict[str, Any]:
    if not LIVE_RISK_LEDGER.exists():
        return {
            "candidate_id": LIVE_RISK_CANDIDATE_ID,
            "decision": "PAPER_LIFECYCLE_PARITY_BLOCKED",
            "reason": "live_risk_ledger_missing",
            "lifecycle_parity": None,
        }
    expected = pd.read_parquet(LIVE_RISK_LEDGER).sort_values(
        ["entry_time", "symbol", "component"], kind="mergesort"
    ).reset_index(drop=True)
    runtime_dir = runtime_root / LIVE_RISK_CANDIDATE_ID
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    components = sorted(expected["component"].astype(str).unique())
    risk = RiskEngine(
        _live_risk_paper_config(components),
        state_file=runtime_dir / "risk_state.json",
    )
    broker = ResearchPaperBroker(runtime_dir, risk)
    symbols = [symbol for symbol in SYMBOL_ORDER if symbol in set(expected["symbol"].astype(str).str.upper())]
    decisions = _decision_map(expected, frames)
    start = pd.Timestamp(expected["signal_time"].min())
    end = pd.Timestamp(expected["exit_time"].max())
    timeline = sorted(set().union(*(set(frames[symbol].loc[start:end].index) for symbol in symbols)))
    event_counts: dict[str, int] = {}
    for timestamp in timeline:
        for symbol in symbols:
            if timestamp not in frames[symbol].index:
                continue
            events = broker.process(
                f"{symbol}/USDT",
                timestamp,
                frames[symbol].loc[[timestamp]],
                decisions.get((symbol, pd.Timestamp(timestamp))),
            )
            for event in events:
                key = str(event.get("event_type", "unknown"))
                event_counts[key] = event_counts.get(key, 0) + 1
    actual = pd.DataFrame(broker.state.get("trades", []))
    if not actual.empty:
        actual["symbol_key"] = (
            actual["symbol"].astype(str).str.upper().str.replace("/", "", regex=False).str.replace("USDT", "", regex=False)
        )
    parity = _compare_lifecycle(expected, actual)
    return {
        "candidate_id": LIVE_RISK_CANDIDATE_ID,
        "source_candidate_id": "CANDIDATE_SINGLE_SLEEVE_01",
        "risk_sizing_enabled": True,
        "event_counts": event_counts,
        "lifecycle_parity": parity,
        "decision": "PAPER_LIFECYCLE_PARITY_PASS" if parity["pass"] else "PAPER_LIFECYCLE_PARITY_BLOCKED",
    }


def build_report(runtime_root: Path | None = None) -> dict[str, Any]:
    candidates = load_ready_candidates()
    ledger = load_accepted_ledger()
    symbols = sorted(set(ledger.loc[ledger["portfolio_candidate_id"].isin([c["candidate_id"] for c in candidates]), "symbol"].astype(str)))
    frames = {symbol: enriched_symbol_frame(symbol) for symbol in symbols}
    runtime_root = runtime_root or ROOT / ".test_artifacts" / "shadow_paper_lifecycle_replay_2026"
    audits = [replay_candidate(candidate, ledger, frames, runtime_root) for candidate in candidates]
    audits.append(replay_live_risk_candidate(frames, runtime_root))
    passed = sum(row["decision"] == "PAPER_LIFECYCLE_PARITY_PASS" for row in audits)
    return {
        "schema_version": "shadow_paper_lifecycle_replay_2026_v1",
        "report": "SHADOW_PAPER_LIFECYCLE_REPLAY_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "summary": {
            "candidates_checked": len(audits),
            "lifecycle_parity_pass": int(passed),
            "lifecycle_parity_blocked": int(len(audits) - passed),
            "all_candidates_ready": passed == len(audits),
        },
        "candidate_audits": audits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/shadow_paper_lifecycle_replay_2026_report.json")
    args = parser.parse_args()
    report = build_report()
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} pass={report['summary']['lifecycle_parity_pass']} blocked={report['summary']['lifecycle_parity_blocked']}")
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
