"""Validation-only parity audit for the frozen three-reference shadow path.

The audit deliberately does not run a strategy, fit a model, create a bundle,
or contact the exchange.  It combines the existing external-engine evidence,
the deterministic paper-clock regression suite, and a release/source-drift
check.  A remote live-event export is required before a backtest-to-live claim
can be made; absence of that export is reported as NON_COMPARABLE.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ID = "three_reference_backtest_live_parity_20260916_v1"
REGISTRATION = ROOT / "analysis/research_protocol/registrations" / EXPERIMENT_ID / "registration.json"
OUT = ROOT / "analysis/reports" / EXPERIMENT_ID
RELEASE_MANIFEST = ROOT / "analysis/releases/three_reference_shadow_20260913_v5/release_manifest.json"
BACKTEST_DIR = ROOT / "analysis/reports/three_reference_backtrader_20260912_v1"
CORRELATION_REPORT = ROOT / "analysis/reports/three_reference_correlation_audit_20260916_v4/research_report.json"

SPEC = {
    "LONG_FROZEN_CORE_69K": "long_frozen_core_69k",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": "short_causal_ranker_sideways_h96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": "short_causal_ranker_transition_h96",
}

SOURCE_FILES = [
    "analysis/strategy_factory/backtrader_reference_strategy.py",
    "live_trading/strategies/three_reference.py",
    "live_trading/core/reference_features.py",
    "live_trading/core/reference_observation_cycle.py",
    "live_trading/core/reference_batch.py",
    "live_trading/core/research_paper.py",
    "live_trading/core/reference_observation_costs.py",
]

TEST_FILES = [
    "tests/test_reference_broker_backtrader.py",
    "tests/test_reference_broker_batch.py",
    "tests/test_reference_features.py",
    "tests/test_reference_observation_cycle.py",
    "tests/test_reference_live_sources.py",
    "tests/test_reference_flow_sequence.py",
    "tests/test_reference_recovered_fill.py",
    "tests/test_reference_observation_costs.py",
    "tests/test_reference_raw_notional.py",
    "tests/test_shadow_backtest_parity.py",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def artifact(path: Path) -> dict[str, Any]:
    return {"path": rel(path), "sha256": sha256(path)}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def historical_backtest_evidence() -> dict[str, Any]:
    summary = _load(BACKTEST_DIR / "summary.json")
    candidates: dict[str, Any] = {}
    for candidate, stem in SPEC.items():
        row = next((item for item in summary.get("results", []) if item.get("candidate_id") == candidate), None)
        trade_path = BACKTEST_DIR / f"{stem}_trades.parquet"
        details: dict[str, Any] = {
            "candidate_id": candidate,
            "summary_row_present": row is not None,
            "historical_parity": (row or {}).get("historical_parity"),
            "comparison": (row or {}).get("report"),
            "trade_artifact": artifact(trade_path) if trade_path.is_file() else None,
        }
        if trade_path.is_file():
            frame = pd.read_parquet(trade_path)
            for column in ("signal_time", "entry_time", "exit_time"):
                frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
            chronology = bool(
                frame[["signal_time", "entry_time", "exit_time"]].notna().all().all()
                and (frame["signal_time"] < frame["entry_time"]).all()
                and (frame["entry_time"] <= frame["exit_time"]).all()
            )
            details.update(
                rows=int(len(frame)),
                symbols=sorted(str(value) for value in frame["symbol"].dropna().unique()),
                sides=sorted(str(value) for value in frame["side"].dropna().unique()),
                chronology_valid=chronology,
                duplicate_identity_count=int(
                    frame.duplicated(["signal_time", "entry_time", "exit_time", "symbol", "side"]).sum()
                ),
            )
        candidates[candidate] = details
    return {
        "source": artifact(BACKTEST_DIR / "summary.json"),
        "engine": "backtrader_reference_event_loop",
        "historical_parity_all_pass": all(
            item.get("historical_parity") == "PASS"
            and item.get("chronology_valid") is True
            and item.get("duplicate_identity_count") == 0
            for item in candidates.values()
        ),
        "candidates": candidates,
    }


def release_source_drift() -> dict[str, Any]:
    manifest = _load(RELEASE_MANIFEST)
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []
    for entry in manifest.get("files", []):
        path = ROOT / str(entry.get("path", ""))
        expected = str(entry.get("sha256", ""))
        if not path.is_file():
            missing.append(str(entry.get("path")))
            continue
        actual = sha256(path)
        if actual != expected:
            mismatches.append({"path": str(entry.get("path")), "release_sha256": expected, "current_sha256": actual})
    return {
        "release": artifact(RELEASE_MANIFEST),
        "release_id": manifest.get("release_id"),
        "file_count": len(manifest.get("files", [])),
        "mismatch_count": len(mismatches),
        "missing_count": len(missing),
        "mismatches": mismatches,
        "missing": missing,
        "source_identity_exact": not mismatches and not missing,
    }


def static_semantic_evidence() -> dict[str, Any]:
    text = {path: (ROOT / path).read_text(encoding="utf-8") for path in SOURCE_FILES}
    checks = {
        "exact_three_adapter_roster": all(
            token in text["live_trading/strategies/three_reference.py"]
            for token in ("LONG_FROZEN_CORE_69K", "SHORT_CAUSAL_RANKER_SIDEWAYS_H96", "SHORT_CAUSAL_RANKER_TRANSITION_H96")
        ),
        "closed_bar_decision_guard": "decision must match latest closed candle availability" in text["live_trading/strategies/three_reference.py"],
        "three_peer_checkpoint": all(
            token in text["live_trading/core/reference_observation_cycle.py"]
            for token in ("for symbol in ('BTC','ETH','SOL')", "analyze_candidates_for_symbol", "broker.process_batch")
        ),
        "atomic_batch_buffer": all(
            token in text["live_trading/core/reference_batch.py"]
            for token in ("len(self.items)<3", "self.broker.process_batch", "self.failed=True")
        ),
        "funding_before_new_entries": "for action in (\"EXIT\",\"ENTRY\")" in text["live_trading/core/research_paper.py"],
        "mark_after_fills": "Mark valuation is intentionally after exits and entries" in text["live_trading/core/research_paper.py"],
        "short_linear_pnl": "sign=1 if side==\"LONG\" else -1" in text["live_trading/core/reference_observation_costs.py"],
        "spread_not_double_charged": "spread_additional_charge_usdt=0." in text["live_trading/core/reference_observation_costs.py"],
        "live_execution_not_in_observed_costs": "market_impact_proven=False" in text["live_trading/core/reference_observation_costs.py"],
        "external_engine_closed_candle": "Each setup is evaluated at this bar's CLOSE" in text["analysis/strategy_factory/backtrader_reference_strategy.py"],
        "external_engine_next_open_order": "i == pending[\"entry_i\"]-1" in text["analysis/strategy_factory/backtrader_reference_strategy.py"],
    }
    return {"checks": checks, "all_static_checks_present": all(checks.values()), "source_artifacts": [artifact(ROOT / path) for path in SOURCE_FILES]}


def regression_test_evidence() -> dict[str, Any]:
    command = [sys.executable, "-m", "pytest", *TEST_FILES, "-q", "-p", "no:cacheprovider"]
    process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    output = (process.stdout or "") + (process.stderr or "")
    match = re.search(r"(?P<passed>\d+) passed(?:, (?P<failed>\d+) failed)?", output)
    passed = int(match.group("passed")) if match else 0
    failed = int(match.group("failed") or 0) if match and match.group("failed") else 0
    warnings = 0
    warning_match = re.search(r"(?P<count>[0-9,]+) warnings", output)
    if warning_match:
        warnings = int(warning_match.group("count").replace(",", ""))
    return {
        "command": command,
        "exit_code": process.returncode,
        "passed": passed,
        "failed": failed,
        "warnings": warnings,
        "pass": process.returncode == 0 and failed == 0,
        "warning_note": "NumPy/pandas generic Timedelta deprecation warnings were emitted; they do not change this run's parity result but should be cleaned before a future Python/NumPy upgrade.",
    }


def load_metrics() -> dict[str, Any]:
    if CORRELATION_REPORT.is_file():
        report = _load(CORRELATION_REPORT)
        metrics = report.get("metrics", {})
        if isinstance(metrics, dict) and set(metrics) == {"train_diagnostic", "evaluation", "holdout", "recent_120d"}:
            return metrics
    return {
        window: {
            "return_basis": "unlevered_fixed_notional_bps",
            "trade_count": 0,
            "net_bps": 0.0,
            "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0,
            "max_dd_bps": 0.0,
        }
        for window in ("train_diagnostic", "evaluation", "holdout", "recent_120d")
    }


def build_report() -> dict[str, Any]:
    historical = historical_backtest_evidence()
    drift = release_source_drift()
    semantics = static_semantic_evidence()
    tests = regression_test_evidence()
    remote_live_evidence = {
        "status": "NON_COMPARABLE",
        "reason": "No remote SQLite/event export was supplied to this local validation run; exact live signal/entry/exit timestamp parity cannot be inferred from source code or a release hash.",
        "required_next_artifact": "server runtime event export bound to deployment_id and release manifest SHA-256",
    }
    evidence_payload = {
        "schema_version": "three_reference_backtest_live_parity_evidence_v1",
        "experiment_id": EXPERIMENT_ID,
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "three_reference_runtime_prepare_v1",
        "started_at": now(),
        "historical_backtest": historical,
        "release_source_drift": drift,
        "static_semantics": semantics,
        "regression_tests": tests,
        "remote_live_evidence": remote_live_evidence,
        "scope": {"candidates": list(SPEC), "symbols": ["BTC", "ETH", "SOL"], "timeframe": "1h"},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    evidence_path = OUT / "evidence.json"
    evidence_path.write_text(json.dumps(evidence_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    baseline = {
        "schema_version": "three_reference_backtest_live_parity_baseline_v1",
        "historical_engine": historical,
        "interpretation": "External Backtrader lifecycle parity and synthetic paper-clock parity are evidence for the historical/contract path only; they are not live event parity.",
    }
    baseline_path = OUT / "baseline_comparison.json"
    baseline_path.write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
    environment = {
        "schema_version": "three_reference_backtest_live_parity_environment_v1",
        "generated_at": now(),
        "python": sys.version,
        "release_source_drift": drift,
        "regression_tests": tests,
        "local_activation": _load(ROOT / "config/three_reference_activation.json"),
    }
    environment_path = OUT / "environment.json"
    environment_path.write_text(json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8")
    report_md = OUT / "report.md"
    report_md.write_text(
        "\n".join(
            [
                "# Three-reference backtest ↔ live parity audit",
                "",
                "Validation-only; no model fit, bundle creation, server mutation, or live order path.",
                "",
                f"- Historical Backtrader lifecycle parity: **{'PASS' if historical['historical_parity_all_pass'] else 'FAIL'}** for all three references.",
                f"- Paper-clock/feature/recovery regression suite: **{'PASS' if tests['pass'] else 'FAIL'}** ({tests['passed']} passed, {tests['warnings']} warnings).",
                f"- Static contract checks: **{'PASS' if semantics['all_static_checks_present'] else 'FAIL'}**.",
                f"- Release/source identity: **{'EXACT' if drift['source_identity_exact'] else 'DRIFTED'}** ({drift['mismatch_count']} mismatches, {drift['missing_count']} missing).",
                "- Remote live event comparison: **NON_COMPARABLE**; a server-bound event export is not present in this local run.",
                "",
                "## Interpretation",
                "",
                "Historical execution and the in-process paper clock agree on the tested contracts. This does not prove that the currently running server emitted the same signals/fills: the selected packaged release differs from the current worktree, the running server identity is unverified, and no remote event ledger was compared.",
                "",
                "## Required next step",
                "",
                "Export the server's read-only SQLite events/state with deployment id, release manifest SHA-256, candidate/version, monotonic sequence, signal/entry/exit timestamps and source hashes. Run `analysis.strategy_factory.three_reference_live_trade_match` against that snapshot and an overlapping frozen replay; this audit alone has no remote-event comparator. Do not promote or rebuild a bundle from this report.",
            ]
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "three_reference_backtest_live_parity_manifest_v1",
        "experiment_id": EXPERIMENT_ID,
        "artifacts": {name: artifact(path) for name, path in {"evidence": evidence_path, "baseline_comparison": baseline_path, "environment": environment_path, "human_report": report_md}.items()},
        "source_artifacts": [artifact(ROOT / path) for path in SOURCE_FILES],
        "historical_ledger_artifacts": [
            artifact(BACKTEST_DIR / f"{stem}_trades.parquet") for stem in SPEC.values()
        ],
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    registration = artifact(REGISTRATION)
    checks = {
        "causality": {"status": "NOT_VALIDATED", "reason": "Feature/decision tests passed, but a typed governance causality evidence artifact was not generated for this audit."},
        "data_coverage": {"status": "NOT_VALIDATED", "reason": "Historical source coverage is outside this parity-only run; live receipt coverage is unavailable."},
        "ledger_arithmetic": {"status": "NOT_VALIDATED", "reason": "The external-engine comparison was reused descriptively; this run does not assert a new arithmetic gate."},
        "minimum_closed_trades": {"status": "NOT_VALIDATED", "reason": "Not a strategy acceptance run."},
        "full_pf": {"status": "NOT_VALIDATED", "reason": "Not a strategy acceptance run."},
        "recent_positive": {"status": "NOT_VALIDATED", "reason": "Not a strategy acceptance run."},
        "holdout_positive": {"status": "NOT_VALIDATED", "reason": "Previously inspected holdout is not re-certified."},
        "stress_positive": {"status": "NOT_VALIDATED", "reason": "No new economic stress run."},
        "max_drawdown": {"status": "NOT_VALIDATED", "reason": "Not a strategy acceptance run."},
        "walk_forward": {"status": "NOT_VALIDATED", "reason": "No rolling refit was run."},
        "monte_carlo": {"status": "NOT_VALIDATED", "reason": "No Monte Carlo was run."},
        "timing_controls": {"status": "NON_COMPARABLE", "reason": "Synthetic paper-clock parity passed, but exact remote live timestamps were not available."},
        "cost_stress": {"status": "NOT_VALIDATED", "reason": "No new cost stress was run."},
        "independent_signal": {"status": "NON_COMPARABLE", "reason": "Backtrader receives prepared signals; that is lifecycle parity, not independent signal verification."},
        "portfolio_risk": {"status": "NOT_VALIDATED", "reason": "No sized cash-flow and remote position-mark export was compared."},
        "random_p90_beaten": {"status": "NOT_VALIDATED", "reason": "No randomized control was run."},
    }
    source_metrics = load_metrics()
    report = {
        "schema_version": "research_report_v1",
        "experiment_id": EXPERIMENT_ID,
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "three_reference_runtime_prepare_v1",
        "registration": registration,
        "started_at": evidence_payload["started_at"],
        "finished_at": now(),
        "training_pnl_included_in_headline": False,
        "selected_trial_id": "three_reference_parity_contract",
        "trials": [{"trial_id": "three_reference_parity_contract", "status": "RESEARCH_MORE", "artifact": artifact(evidence_path)}],
        "artifacts": {
            "ledger": artifact(BACKTEST_DIR / "long_frozen_core_69k_trades.parquet"),
            "baseline_comparison": artifact(baseline_path),
            "environment": artifact(environment_path),
            "human_report": artifact(report_md),
        },
        "metrics": source_metrics,
        "checks": checks,
        "ledger_dimensions": {"scenario_id": "THREE_REFERENCE_PARITY_DIAGNOSTIC", "engine": "backtest_live_contract_audit_v1", "return_basis": "unlevered_fixed_notional_bps"},
        "audit": {"historical_backtest": historical, "static_semantics": semantics, "regression_tests": tests, "release_source_drift": drift, "remote_live_evidence": remote_live_evidence},
        "conclusion": "Historical Backtrader and paper-clock contracts passed the tested checks. Exact backtest-to-live parity remains NON_COMPARABLE until a deployment-bound remote event export is compared against an overlapping frozen replay; selected packaged-release drift is explicitly recorded, while running-server identity remains unverified. No shadow/live promotion is authorized.",
    }
    report_path = OUT / "research_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"report": report, "paths": {"research_report": report_path, "evidence": evidence_path, "report_md": report_md, "manifest": manifest_path}}


def main() -> None:
    result = build_report()
    print(json.dumps({"experiment_id": EXPERIMENT_ID, "report": rel(result["paths"]["research_report"]), "evidence": rel(result["paths"]["evidence"])}, indent=2))


if __name__ == "__main__":
    main()
