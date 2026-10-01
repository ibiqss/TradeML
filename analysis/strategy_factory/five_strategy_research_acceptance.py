# -*- coding: utf-8 -*-
"""Package the five frozen strategy versions after reproducibility/economic gates.

This is a research-to-shadow packaging boundary.  It never updates the active
runtime registry, starts a process, promotes live execution, or places orders.
Bundles are deliberately emitted as SHADOW_PAUSED until runtime-v2 adapters and
prospective parity are completed.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash, sha256_file, write_json_atomic
from analysis.strategy_factory.research_orchestrator import (
    build_research_run,
    build_shadow_bundle,
    build_validation_snapshot,
    write_run_outputs,
)

CATALOG = ROOT / "analysis/reports/strategy_surface_20260903.json"
CORE_MANIFEST = ROOT / "analysis/reports/long_69k_raw_strategy_manifest_20260904.json"
REPLAY_ROOT = ROOT / "analysis/reports/independent_signal_replays"
OUTPUT_ROOT = ROOT / "analysis/reports/research_acceptance"
EXPECTED = (
    "LONG_FROZEN_CORE_69K",
    "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER",
    "LONG_TRANSITION_BARRIER_PATH_CLASSIFIER",
    "SHORT_70K_SIDEWAYS_FEATURE_GUARD",
    "SHORT_70K_TARGETED_CAUSAL_RANKER",
)

CONFIG: dict[str, dict[str, Any]] = {
    "LONG_FROZEN_CORE_69K": {
        "blueprint": "analysis/strategy_factory/blueprints/long_69k_parent_execution_v2.json",
        "side": "LONG", "sleeve": "LONG_CORE_SIDEWAYS_TRANSITION", "horizon": 96, "stop": 1000.0,
        "entry_rule": "closed 1h setup; frozen four-bar maturation; executable N+5 open",
        "exit_type": "routed_fixed_horizon", "time_stop": 96,
        "route": {"base_horizon_bars": 48, "extension_horizon_bars": 96, "extension": "SOL/BTC frozen H48 continuation mix; ETH exits H48"},
    },
    "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER": {
        "blueprint": "analysis/strategy_factory/blueprints/long_sideways_barrier_path_classifier_v2.json",
        "side": "LONG", "sleeve": "LONG_SIDEWAYS_LOWVOL", "horizon": 48, "stop": 650.0,
        "entry_rule": "U500/D300 q70 barrier path plus 6-bar confirmation and 36h loss pause",
    },
    "LONG_TRANSITION_BARRIER_PATH_CLASSIFIER": {
        "blueprint": "analysis/strategy_factory/blueprints/long_transition_barrier_path_classifier_v2.json",
        "side": "LONG", "sleeve": "LONG_TRANSITION", "horizon": 48, "stop": 650.0,
        "entry_rule": "U500/D300 q70 barrier path plus peer confirmation and 36h loss pause",
    },
    "SHORT_70K_SIDEWAYS_FEATURE_GUARD": {
        "blueprint": "analysis/strategy_factory/blueprints/short_sideways_feature_guard_v2.json",
        "side": "SHORT", "sleeve": "SHORT_SIDEWAYS_LOWVOL", "horizon": 72, "stop": 1000.0,
        "entry_rule": "q80 rank plus peer/range/ATR guard; symbol latency BTC2/ETH5/SOL4",
        "latency": {"BTC": 2, "ETH": 5, "SOL": 4},
    },
    "SHORT_70K_TARGETED_CAUSAL_RANKER": {
        "blueprint": "analysis/strategy_factory/blueprints/short_transition_targeted_causal_ranker_v2.json",
        "side": "SHORT", "sleeve": "SHORT_TRANSITION", "horizon": 96, "stop": 2000.0,
        "entry_rule": "transition q70 targeted ranker; symbol latency BTC2/ETH4/SOL4",
        "latency": {"BTC": 2, "ETH": 4, "SOL": 4},
    },
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _replay_manifest(candidate_id: str) -> Path:
    return REPLAY_ROOT / f"{candidate_id.lower()}_raw_replay.json"


def _parameters(candidate_id: str, selected: dict[str, Any], cost: dict[str, Any]) -> dict[str, Any]:
    cfg = CONFIG[candidate_id]
    fee = max(float(v["taker_bps"]) for v in cost["fees"].values())
    exit_policy = {
        "type": cfg.get("exit_type", "protective_stop_plus_fixed_horizon"),
        "max_horizon_bars": int(cfg["horizon"]),
        "stop_policy": "protective_fixed_bps",
        "stop_bps": float(cfg["stop"]),
        "target_policy": "none",
        "target_rr": 0.0,
        "time_stop_bars": int(cfg.get("time_stop", cfg["horizon"])),
        "same_bar_priority": "stop_before_target",
    }
    if cfg.get("route"):
        exit_policy["route"] = cfg["route"]
    return {
        "entry_policy": {
            "signal_source": candidate_id,
            "entry_rule": cfg["entry_rule"],
            "timeframe": "1h",
            "symbol_latency_bars": cfg.get("latency", {}),
        },
        "exit_policy": exit_policy,
        "risk_policy": {
            "sizing_mode": "fixed_fractional_stop_distance",
            "leverage": float(selected["leverage"]),
            "risk_sizing": True,
            "profile_id": "five_strategy_execution_stress_v3_selected",
            "risk_budget_pct": float(selected["risk_pct"]) / 100.0,
            "max_loss_pct": float(selected["risk_pct"]),
            "max_symbol_exposure": 0.10,
            "max_sleeve_exposure": 0.15,
        },
        "portfolio_policy": {
            "max_positions_per_symbol": 5,
            "reentry_cooldown_bars": 0,
            "conflict_policy": "allow_distinct_sleeves_with_symbol_direction_global_caps",
        },
        "data_policy": {
            "required_context": ["1h_ohlcv", "5m_ohlcv", "funding", "regime", "strategy_features"],
            "stale_policy": "fail_closed",
            "gap_policy": "non_comparable_and_pause",
        },
        "execution_policy": {
            "fee_bps_per_side": fee,
            "slippage_bps_per_side": 0.0,
            "slippage_model": "causal_5m_range_participation_v1_per_trade",
            "scenario": "S1_ACCOUNT_REALISTIC; qualified through S3_HOSTILE_100",
            "live_execution_enabled": False,
        },
    }


def run(economic_run: Path) -> Path:
    manifest_path = economic_run / "manifest.json"
    gate_path = economic_run / "gate_audit.json"
    portfolio_path = economic_run / "portfolio_summary.json"
    candidates_path = economic_run / "candidate_summary.json"
    cost_path = economic_run / "execution_cost_snapshot.json"
    ledger_path = economic_run / "scenario_trades.parquet"
    manifest, gate, portfolio, candidates, cost = map(_load, (manifest_path, gate_path, portfolio_path, candidates_path, cost_path))
    manifest_inputs = manifest.get("inputs") or {}
    if (economic_run / "INVALIDATED.json").exists():
        raise ValueError("economic evidence was invalidated by backtest audit")
    current_inputs = {
        "code_sha256": sha256_file(ROOT / "analysis/strategy_factory/five_strategy_execution_stress_lab.py"),
        "profile_sha256": sha256_file(ROOT / "analysis/strategy_factory/optimization_profiles/five_strategy_execution_stress_v2.json"),
        "economic_profile_sha256": sha256_file(ROOT / "analysis/strategy_factory/optimization_profiles/five_strategy_economic_lab_v2.json"),
        "catalog_sha256": sha256_file(CATALOG),
    }
    for key, actual in current_inputs.items():
        if str(manifest_inputs.get(key)) != str(actual):
            raise ValueError(f"economic manifest input drift: {key}")
    for record in (manifest.get("artifacts") or {}).values():
        artifact = ROOT / str(record["path"])
        if not artifact.is_file() or sha256_file(artifact) != str(record["sha256"]):
            raise ValueError(f"economic artifact hash mismatch: {record.get('path')}")
    if gate.get("decision") != "SHADOW_ECONOMIC_READY":
        raise ValueError("economic run is not SHADOW_ECONOMIC_READY")
    if int((manifest.get("inputs") or {}).get("bootstrap_paths", 0)) != 10_000:
        raise ValueError("economic acceptance requires exactly 10,000 bootstrap paths")
    selected = portfolio.get("portfolio_best_under_20pct_dd")
    if (
        not isinstance(selected, dict)
        or not selected.get("selection_eligible")
        or not selected.get("dd_gate_pass")
        or float(selected.get("max_drawdown_pct", 100.0)) > 20.0
        or int(selected.get("liquidation_events", -1)) != 0
    ):
        raise ValueError("economic portfolio selection is not eligible")
    catalog_ids = tuple(item["strategy_id"] for item in _load(CATALOG)["strategies"])
    if set(catalog_ids) != set(EXPECTED):
        raise ValueError("five-strategy catalog identity mismatch")

    replay_evidence: dict[str, dict[str, Any]] = {}
    for candidate_id in EXPECTED:
        if candidate_id == "LONG_FROZEN_CORE_69K":
            core = _load(CORE_MANIFEST)
            if core.get("status") != "RAW_STRATEGY_LOCATED_AND_RECONSTRUCTED":
                raise ValueError("core raw reconstruction is not verified")
            replay_evidence[candidate_id] = {"path": _rel(CORE_MANIFEST), "sha256": sha256_file(CORE_MANIFEST), "status": "PASS"}
        else:
            path = _replay_manifest(candidate_id)
            replay = _load(path)
            if replay.get("independent_signal_implementation") is not True:
                raise ValueError(f"independent signal implementation not verified: {candidate_id}")
            if replay.get("status") != "PASS" or (replay.get("reproducibility") or {}).get("status") != "PASS":
                raise ValueError(f"raw replay is not reproducible: {candidate_id}")
            replay_artifact = ROOT / str(replay.get("artifact_path"))
            if not replay_artifact.is_file() or sha256_file(replay_artifact) != str(replay.get("artifact_sha256")):
                raise ValueError(f"raw replay artifact hash mismatch: {candidate_id}")
            reference = replay.get("reproducibility") or {}
            reference_path = ROOT / str(reference.get("source_path"))
            if not reference_path.is_file() or sha256_file(reference_path) != str(reference.get("source_sha256")):
                raise ValueError(f"raw replay reference hash mismatch: {candidate_id}")
            replay_evidence[candidate_id] = {
                "path": _rel(path), "sha256": sha256_file(path), "status": "PASS",
                "historical_drift": (replay.get("historical_source_parity") or {}).get("status"),
                "input_snapshot_hash": replay.get("input_snapshot_hash"),
            }

    acceptance_inputs = {
        "economic_manifest_hash": manifest.get("manifest_hash"),
        "economic_gate_sha256": sha256_file(gate_path),
        "replays": replay_evidence,
        "catalog_sha256": sha256_file(CATALOG),
    }
    acceptance_id = "five_strategy_acceptance_" + canonical_hash(acceptance_inputs)[:16]
    target = OUTPUT_ROOT / acceptance_id
    existing_acceptance = target / "acceptance.json"
    if existing_acceptance.is_file() and not (target / "INVALIDATED.json").exists():
        existing = _load(existing_acceptance)
        unsigned = {key: value for key, value in existing.items() if key != "acceptance_hash"}
        if existing.get("acceptance_hash") != canonical_hash(unsigned):
            raise ValueError("existing acceptance hash mismatch")
        from live_trading.core.shadow_bundle import load_shadow_bundle

        for record in existing.get("bundles") or []:
            bundle_path = ROOT / str(record["bundle_path"])
            if sha256_file(bundle_path) != str(record["bundle_sha256"]):
                raise ValueError(f"existing bundle hash mismatch: {record.get('candidate_id')}")
            load_shadow_bundle(bundle_path, require_unfrozen=False, verify_manifest=True)
        return target
    ledgers = target / "ledgers"
    ledgers.mkdir(parents=True, exist_ok=True)
    economic_ledger = pd.read_parquet(ledger_path)
    bundle_records: list[dict[str, Any]] = []
    economic_candidates = candidates.get("candidates") or {}

    for candidate_id in EXPECTED:
        cfg = CONFIG[candidate_id]
        candidate_ledger = economic_ledger[(economic_ledger["candidate_id"] == candidate_id) & (economic_ledger["scenario_id"] == "S1_ACCOUNT_REALISTIC")].copy()
        if candidate_ledger.empty:
            raise ValueError(f"economic ledger missing: {candidate_id}")
        candidate_ledger_path = ledgers / f"{candidate_id.lower()}_s1.parquet"
        candidate_ledger.to_parquet(candidate_ledger_path, index=False)
        if candidate_id == "LONG_FROZEN_CORE_69K":
            replay_path = CORE_MANIFEST
            data_snapshot = sha256_file(CORE_MANIFEST)
            context_snapshot = manifest["inputs"]["cost_snapshot_hash"]
        else:
            replay_path = _replay_manifest(candidate_id)
            replay = _load(replay_path)
            data_snapshot = str(replay["input_snapshot_hash"])
            context_snapshot = str(replay.get("feature_snapshot_hash") or replay["input_snapshot_hash"])
        profile = ExecutionProfile(
            profile_id=f"{candidate_id.lower()}_economic_v3",
            timeframe="1h", horizon_bars=int(cfg["horizon"]),
            fee_bps_per_side=max(float(v["taker_bps"]) for v in cost["fees"].values()),
            slippage_bps_per_side=0.0, stress_bps=100.0,
            leverage=float(selected["leverage"]), sizing_mode="fixed_fractional_stop_distance",
            required_context=("1h_ohlcv", "5m_ohlcv", "funding", "regime", "strategy_features"),
        )
        params = _parameters(candidate_id, selected, cost)
        run_id = f"research_{candidate_id.lower()}_{acceptance_id[-12:]}"
        run_obj, artifact_manifest = build_research_run(
            root=ROOT, candidate_id=candidate_id, candidate_version="2.0.0",
            blueprint_path=cfg["blueprint"],
            report_paths=[replay_path, candidates_path, gate_path, manifest_path, cost_path],
            ledger_paths=[candidate_ledger_path], data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot, execution_profile=profile, parameters=params,
            scope="full", scenario="S1_ACCOUNT_REALISTIC", engine="canonical_economic_v3",
            run_id=run_id, strict_blueprint=True,
        )
        scenario_map = (economic_candidates.get(candidate_id) or {}).get("scenarios") or {}
        hard = {name: (scenario_map.get(name) or {}).get("status") for name in ("S1_ACCOUNT_REALISTIC", "S2_OPERATIONAL_P75", "S3_HOSTILE_100")}
        historical_drift = replay_evidence[candidate_id].get("historical_drift")
        gates = {
            "contract_pass": {"status": "PASS"},
            "safety_pass": {"status": "PASS"},
            "raw_signal_reproducibility": {"status": "PASS"},
            "economic_S1": {"status": hard["S1_ACCOUNT_REALISTIC"]},
            "economic_S2": {"status": hard["S2_OPERATIONAL_P75"]},
            "economic_S3": {"status": hard["S3_HOSTILE_100"]},
            "portfolio_risk": {"status": "PASS"},
            "prospective_shadow_lockbox": {"status": "WARN", "reason": "must be accumulated after runtime-v2 activation"},
        }
        if historical_drift and historical_drift != "PASS":
            gates["archived_discovery_ledger_drift"] = {"status": "WARN", "reason": "new 2.0.0 version is frozen from the current raw-data reference"}
        validation = build_validation_snapshot(
            run_obj,
            metrics={"economic": scenario_map, "selected_portfolio": selected}, gates=gates,
            source_artifact_hashes=[sha256_file(replay_path), sha256_file(manifest_path), sha256_file(candidate_ledger_path)],
        )
        bundle = build_shadow_bundle(
            run_obj, validation, execution_profile=profile, symbols=("BTC", "ETH", "SOL"),
            sleeve=cfg["sleeve"], component=candidate_id, side=cfg["side"], timeframe="1h",
            strategy_parameters=params,
            risk_cap={
                "mode": "fixed_fractional_stop_distance", "risk_budget_pct": float(selected["risk_pct"]) / 100.0,
                "leverage_cap": float(selected["leverage"]), "global_open_risk_cap_pct": float(selected["global_risk_cap_pct"]) / 100.0,
                "symbol_open_risk_cap_pct": 0.10, "same_direction_open_risk_cap_pct": 0.15,
                "wallet_utilization_pct": 0.85,
            },
            required_context=profile.required_context,
        )
        bundle = replace(
            bundle, status="SHADOW_PAUSED",
            validation_caveats=tuple(sorted(set(bundle.validation_caveats + ("runtime_v2_adapter_pending", "prospective_shadow_lockbox")))),
        )
        paths = write_run_outputs(ROOT, run_obj, artifact_manifest, validation, bundle, update_latest_pointer=False)
        bundle_path = Path(paths["bundle"])
        bundle_records.append({
            "candidate_id": candidate_id, "candidate_version": "2.0.0", "run_id": run_id,
            "status": "SHADOW_PAUSED", "bundle_path": _rel(bundle_path), "bundle_sha256": sha256_file(bundle_path),
            "validation_status": validation.validation_status,
        })

    acceptance = {
        "schema_version": "five_strategy_research_acceptance_v1",
        "acceptance_id": acceptance_id,
        "status": "RESEARCH_ACCEPTED_SHADOW_PACKAGED_RUNTIME_PENDING",
        "research_only": True, "live_execution_enabled": False,
        "economic_run": _rel(economic_run), "economic_decision": gate["decision"],
        "bootstrap_paths": 10_000, "candidate_count": len(bundle_records),
        "raw_signal_regeneration": "PASS", "immutable_shadow_bundles": "PASS",
        "prospective_shadow_lockbox": "REQUIRED", "active_runtime_registry_updated": False,
        "bundles": bundle_records, "inputs": acceptance_inputs,
    }
    acceptance["acceptance_hash"] = canonical_hash(acceptance)
    write_json_atomic(target / "acceptance.json", acceptance)
    write_json_atomic(target / "bundle_registry.json", {
        "schema_version": "passive_shadow_bundle_registry_v1", "status": "PACKAGED_RUNTIME_PENDING",
        "active": False, "live_execution_enabled": False, "candidates": bundle_records,
    })
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--economic-run", required=True)
    args = parser.parse_args()
    target = run(Path(args.economic_run).resolve())
    print(json.dumps({"status": "PASS", "output": str(target)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
