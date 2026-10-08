"""Prepare fresh, immutable v2 validation plans for the deployed trio.

This is deliberately a plan/artifact builder only. It does not register plans,
claim trials, run a strategy, or infer acceptance. Registration and execution
remain explicit research_governance CLI steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import (
    STRATEGY_IDENTITY_SCHEMA_VERSION, strategy_definition_inputs, NativeDiagnosticExecutionProfile,
)
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_long_execution import (
    LONG_REGISTERED_EXECUTION_VERSION,
    _IDENTITY_SOURCE_PATHS as LONG_IDENTITY_SOURCES,
    _REQUIRED_RUNTIME_SOURCE_PATHS as LONG_RUNTIME_SOURCES,
)
from analysis.strategy_factory.registered_short_execution import (
    SHORT_EXECUTION_CONTRACT,
    SHORT_REGISTERED_EXECUTION_VERSION,
    SHORT_REGISTERED_REGIMES,
    _IDENTITY_SOURCE_PATHS as SHORT_IDENTITY_SOURCES,
    _REQUIRED_RUNTIME_SOURCE_PATHS as SHORT_RUNTIME_SOURCES,
)
from analysis.strategy_factory.temporal_validation import walk_forward_schedule_hash
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS


SCOPE_START = "2023-12-08T00:00:00Z"
TARGET_WINDOW_START = "2024-08-22T09:00:00Z"
EVALUATION_START = "2025-02-01T00:00:00Z"
HOLDOUT_START = "2026-06-01T00:00:00Z"
SCOPE_END = "2026-08-22T09:00:00Z"
LONG_SOURCE_PATH = (
    "archive/strategy_surface_overflow_20260903/"
    "long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json"
)
LONG_GATES_PATH = (
    "archive/strategy_surface_overflow_20260903/"
    "long_50k_loss_gate_combo_search_730d_20260828.json"
)
SHORT_SOURCE_PATH = "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json"
CATALOG_PATH = "analysis/reports/strategy_surface_20260903.json"
BASELINE_DIR = "analysis/reports/three_reference_current_frozen_replay_20260919_v5"


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _ref(path: str | Path, role: str | None = None, **metadata: Any) -> dict[str, Any]:
    target = Path(path)
    if not target.is_absolute():
        target = ROOT / target
    resolved = target.resolve(strict=True)
    relative = resolved.relative_to(ROOT.resolve()).as_posix()
    value: dict[str, Any] = {"path": relative, "sha256": gov.file_hash(resolved)}
    if role is not None:
        value["role"] = role
    value.update(metadata)
    return value


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise ValueError(f"refusing to replace different plan input artifact: {path}")
        return path
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    return path


def _walk_forward_schedule(candidate_symbols: tuple[str, ...] = SYMBOLS, *, rolling_short: bool = False) -> dict[str, Any]:
    from datetime import datetime

    boundaries = [
        datetime.fromisoformat(value)
        for value in (
            "2025-02-01T00:00:00+00:00",
            "2025-05-01T00:00:00+00:00",
            "2025-08-01T00:00:00+00:00",
            "2025-11-01T00:00:00+00:00",
            "2026-02-01T00:00:00+00:00",
            "2026-05-01T00:00:00+00:00",
            "2026-06-01T00:00:00+00:00",
        )
    ]
    schedule: dict[str, Any] = {
        "schema_version": "registered_walk_forward_schedule_v1",
        "method": "purged_rolling_raw_execution_v1",
        "timeframe": "1h",
        "purge_bars": 100,
        "embargo_bars": 3,
        "label_horizon_bars": 96,
        "folds": [],
    }
    folds = [(test_start, test_end, datetime.fromisoformat(SCOPE_START.replace("Z", "+00:00")),
              test_start - timedelta(hours=103)) for test_start, test_end in zip(boundaries, boundaries[1:])]
    if rolling_short:
        # Match the adapter's actual rolling clock: fixed prior-year fit,
        # 30-day score calibration and 30-day forecast; no quarterly relabeling.
        origin = datetime.fromisoformat(SCOPE_START.replace("Z", "+00:00"))
        evaluation = datetime.fromisoformat(EVALUATION_START.replace("Z", "+00:00"))
        holdout = datetime.fromisoformat(HOLDOUT_START.replace("Z", "+00:00"))
        test_start = origin + timedelta(days=395)
        folds = []
        while test_start + timedelta(days=30) <= holdout:
            cutoff = test_start - timedelta(days=30)
            if test_start >= evaluation:
                folds.append((test_start, test_start + timedelta(days=30), cutoff - timedelta(days=365), cutoff))
            test_start += timedelta(days=30)
    for symbol in candidate_symbols:
        for index, (test_start, test_end, train_start, train_end) in enumerate(folds, start=1):
            schedule["folds"].append({
                "fold_id": f"{symbol.lower()}_fold_{index:02d}",
                "symbol": symbol,
                "train_start": _iso(train_start),
                "train_end_exclusive": _iso(train_end),
                "test_start": _iso(test_start),
                "test_end_exclusive": _iso(test_end),
            })
    schedule["schedule_sha256"] = walk_forward_schedule_hash(schedule)
    return schedule


def _market_inputs() -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        key = f"{symbol}USDT"
        refs.extend((
            _ref(
                f"data/historical/{key}_1h.parquet", "data",
                input_kind="ohlcv_1h", symbol=symbol, timeframe="1h",
                timestamp_column="timestamp",
            ),
            _ref(
                f"data/microstructure/{key}_aggtrades_1h.parquet", "context",
                input_kind="flow_1h", symbol=symbol, timestamp_column="timestamp",
            ),
            _ref(
                f"data/futures_context/{key}_metrics_5m.parquet", "context",
                input_kind="oi_metrics_5m", symbol=symbol, timestamp_column="create_time",
            ),
            _ref(
                f"data/futures_context/{key}_funding.parquet", "context",
                input_kind="funding", symbol=symbol, timestamp_column="timestamp",
            ),
        ))
    return refs


def _code_inputs(identity_paths: dict[str, str], runtime_paths: set[str]) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    required = set(runtime_paths) | set(identity_paths.values()) | {
        "analysis/strategy_factory/registered_control_replay.py",
        "analysis/strategy_factory/registered_control_frames.py",
        "analysis/strategy_factory/registered_walk_forward_execution.py",
        "analysis/strategy_factory/registered_monte_carlo_evidence.py",
        "analysis/strategy_factory/registered_portfolio_replay.py",
        "analysis/strategy_factory/registered_portfolio_execution.py",
        "analysis/strategy_factory/research_orchestrator.py",
        "analysis/strategy_factory/temporal_validation.py",
    }
    refs = [_ref(path, "code") for path in sorted(required)]
    hash_by_path = {item["path"]: item["sha256"] for item in refs}
    role_refs = {
        role: {"path": path, "sha256": hash_by_path[path]}
        for role, path in identity_paths.items()
    }
    return refs, role_refs


def _identity(
    candidate_id: str,
    candidate_version: str,
    blueprint: dict[str, Any],
    profile_hash: str,
    parameter_hash: str,
    source_refs: dict[str, dict[str, str]],
    inputs: list[dict[str, Any]],
) -> dict[str, Any]:
    value = {
        "schema_version": STRATEGY_IDENTITY_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "blueprint_hash": gov.digest(blueprint),
        "execution_profile_hash": profile_hash,
        "parameter_hash": parameter_hash,
        "executable_sources": {
            role: reference["sha256"] for role, reference in source_refs.items()
        },
        "definition_inputs": strategy_definition_inputs(inputs),
    }
    value["identity_hash"] = gov.digest(value)
    return value


def _common_plan(
    *,
    plan_dir: Path,
    experiment_prefix: str,
    candidate_id: str,
    candidate_version: str,
    regime: str,
    baseline_path: str,
    blueprint: dict[str, Any],
    profile: dict[str, Any],
    parameters: dict[str, Any],
    plan_inputs: list[dict[str, Any]],
    source_paths: dict[str, str],
    runtime_paths: set[str],
    seed: int,
    entry_latency_bars: int,
    fee_model: str,
    slippage_model: str,
    profile_id: str,
) -> dict[str, Any]:
    suffix = {
        IDS[0]: "long",
        IDS[1]: "short_sideways",
        IDS[2]: "short_transition",
    }[candidate_id]
    experiment_id = f"{experiment_prefix}_{suffix}"
    blueprint_path = _write_json(plan_dir / "blueprints" / f"{suffix}.json", blueprint)
    # The old wrapper and generic runtime profile used incompatible hash
    # domains. New plans use an explicit native diagnostic encoding; nothing
    # is silently converted into an operational stop/sizing policy.
    profile = NativeDiagnosticExecutionProfile.from_contract(profile_id, parameters["execution_contract"]).to_dict()
    profile_path = _write_json(plan_dir / "profiles" / f"{suffix}.json", profile)
    blueprint_ref = _ref(blueprint_path)
    profile_ref = _ref(profile_path, "execution")
    profile_hash = gov.digest(profile)
    parameter_hash = gov.digest(parameters)
    code_refs, source_refs = _code_inputs(source_paths, runtime_paths)
    catalog_ref = _ref(CATALOG_PATH, "catalog")
    baseline_ref = _ref(baseline_path)
    inputs = [*plan_inputs, *code_refs, profile_ref, catalog_ref]
    evaluated_periods = [{
        "period_id": "historical_validation_2024_08_to_2026_08",
        "start": TARGET_WINDOW_START,
        "end": SCOPE_END,
        "previously_seen": True,
    }]
    trial_spec = {
        "trial_id": "frozen_raw_rules",
        "parameters": parameters,
        "seed": seed,
        "trial_config_hash": gov.digest({"parameters": parameters, "seed": seed}),
    }
    identity = _identity(
        candidate_id, candidate_version, blueprint, profile_hash, parameter_hash, source_refs, inputs
    )
    execution = {
        "profile_id": profile_id,
        "profile_hash": profile_hash,
        "profile_encoding": "registered_native_diagnostic_profile_v1",
        "profile_artifact": profile_ref,
        "max_label_horizon_bars": 96,
        "entry_latency_bars": entry_latency_bars,
        "fee_model": fee_model,
        "slippage_model": slippage_model,
        "funding_model": "excluded_raw_diagnostic",
        "return_basis": "unlevered_fixed_notional_bps",
        "stress_additional_cost_bps": 20.0,
        "walk_forward_min_net_bps": 0.0,
        "timing_source_window_id": "full_scope",
    }
    if suffix != "long":
        execution["rolling_final_inference_policy"] = "score_observed_prefix"
    plan: dict[str, Any] = {
        "schema_version": "research_plan_v2",
        "experiment_id": experiment_id,
        "shadow_admission_policy": dict(gov.SHADOW_FORWARD_POLICY),
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "question": (
            "What auditable raw-data decisions and execution ledger does the frozen candidate rule produce "
            "on the registered historical validation window?"
        ),
        "hypothesis": (
            "The exact registered signal/entry/suppression/exit implementation can emit one complete "
            "per-bar decision trace and a reconciled execution ledger without consuming a prepared trade list."
        ),
        "falsification": (
            "Any source drift, missing decision bar, unsupported input, missing or inconsistent blocked-data "
            "decision, signal on an unavailable-context bar, decision-mask gap, or ledger mismatch rejects "
            "the run; source coverage gaps remain visible to the data-coverage gate."
        ),
        "change_scope": ["validation"],
        "baseline": baseline_ref,
        "blueprint": blueprint_ref,
        "inputs": inputs,
        "input_time_policy": {
            "naive_timezone": "UTC",
            "unknown_ohlcv_availability": "bar_close_assumed_diagnostic_only",
            "unknown_context_availability": "event_time_diagnostic_only",
            "oi_metrics_5m_max_age_seconds": 300,
        },
        "scope": {
            "symbols": list(SYMBOLS),
            "regimes": [regime],
            "timeframe": "1h",
            "start": SCOPE_START,
            "end": SCOPE_END,
        },
        "split": {
            "train_end": EVALUATION_START,
            "evaluation_start": EVALUATION_START,
            "holdout_start": HOLDOUT_START,
            "purge_bars": 100,
            "embargo_bars": 3,
            "holdout_previously_seen": True,
        },
        "walk_forward_schedule": _walk_forward_schedule(rolling_short=suffix != "long"),
        "execution": execution,
        "raw_control_replay": {
            "schema_version": "registered_raw_control_replay_plan_v1",
            "extra_latency_bars": 1,
            "random_runs": 1000,
            "seed": 20260929,
            "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
            "source_window_id": "full_scope",
            "implementation_artifact": next(
                {"path": item["path"], "sha256": item["sha256"]}
                for item in code_refs
                if item["path"] == "analysis/strategy_factory/registered_control_replay.py"
            ),
            "frames_serializer_artifact": next(
                {"path": item["path"], "sha256": item["sha256"]}
                for item in code_refs
                if item["path"] == "analysis/strategy_factory/registered_control_frames.py"
            ),
        },
        "selection": {
            "objective": "maximize_train_score",
            "threshold_source": "train_only",
            "max_trials": 1,
            "parameter_hash": parameter_hash,
            "metric": "train_score",
            "score_formula": "sum_net_bps",
            "direction": "max",
            "tie_breaker": "lexicographic_trial_id",
        },
        "trial_specs": [trial_spec],
        "seed": seed,
        "strategy_identity": identity,
        "executable_source_artifacts": source_refs,
        "candidate_family": candidate_id,
        "evaluated_periods": evaluated_periods,
        "migration_notes": {
            "purpose": "validation_only_existing_candidate_migration",
            "legacy_reports_are_comparison_only": True,
            "historical_holdout_previously_seen": True,
            "shadow_or_live_acceptance": False,
            "risk_and_sizing": "diagnostic_only; no stop, leverage, or common-wallet policy is inferred",
        },
    }
    gov.validate_plan(plan, ROOT)
    plan_path = plan_dir / f"{suffix}_research_plan_v2.json"
    _write_json(plan_path, plan)
    return plan


def build_plans(output_dir: str | Path) -> list[Path]:
    plan_dir = Path(output_dir)
    if not plan_dir.is_absolute():
        plan_dir = ROOT / plan_dir
    plan_dir = plan_dir.resolve()
    plan_dir.relative_to(ROOT.resolve())
    plan_dir.mkdir(parents=True, exist_ok=True)

    from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix

    long_source = gov.read(ROOT / LONG_SOURCE_PATH)
    long_gates = gov.read(ROOT / LONG_GATES_PATH)
    extensions = _extension_mix(
        "SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"
    )
    long_parameters = {
        "execution_contract": {
            "side": "LONG",
            "delay": 4,
            "horizon": 48,
            "extensions": extensions,
            "loss_pause": True,
            "legacy_reservations": False,
            "exit_mode": "next_open",
            "fee_bps_per_side": 5.0,
            "slippage_bps_per_side": 5.0,
            "funding_model": "excluded_raw_diagnostic",
        }
    }
    long_profile = {
        "schema_version": "registered_candidate_execution_profile_v1",
        "candidate_id": IDS[0],
        "candidate_version": LONG_REGISTERED_EXECUTION_VERSION,
        "engine": "shared_backtrader_raw_bar_v1",
        "return_basis": "unlevered_fixed_notional_bps",
        "execution_contract": long_parameters["execution_contract"],
        "risk_status": "diagnostic_only",
        "portfolio_sizing": "not_modeled",
        "funding": "excluded",
    }
    long_blueprint = {
        "candidate_id": IDS[0],
        "market_mechanism": "Frozen LONG structure/context rule; no new alpha search.",
        "setup": {
            "signal_source": {"path": LONG_SOURCE_PATH, "sha256": gov.file_hash(ROOT / LONG_SOURCE_PATH)},
            "exit_gate_source": {"path": LONG_GATES_PATH, "sha256": gov.file_hash(ROOT / LONG_GATES_PATH)},
            "choices": long_source["results"][0]["mechanism_research"]["choices"],
            "gates": long_gates["results"][0]["gates"],
            "extensions": extensions,
        },
        "trigger": "Registered closed-bar setup; entry schedule uses the fixed four-bar delay.",
        "confirmation": "Frozen source choices and gates; no threshold selection in this run.",
        "invalidation": (
            "A candle with required OI context older than the preregistered 300-second limit is BLOCKED; "
            "occupied lifecycle or configured loss pause suppresses entry."
        ),
        "exit_model": "H48 next-open checkpoint with fixed symbol extensions; no new stop is introduced.",
        "risk_model": "Unlevered fixed-notional diagnostic; no portfolio sizing or funding claim.",
        "validation_gates": "Full raw decision trace, engine execution, ledger arithmetic, and separate research gates.",
    }
    long_inputs = [*_market_inputs(),
        _ref(LONG_SOURCE_PATH, "context", input_kind="long_signal_source"),
        _ref(LONG_GATES_PATH, "context", input_kind="long_exit_gates"),
    ]
    long_baseline = f"{BASELINE_DIR}/long_frozen_core_69k_trades.parquet"
    _common_plan(
        plan_dir=plan_dir, experiment_prefix=plan_dir.name, candidate_id=IDS[0],
        candidate_version=LONG_REGISTERED_EXECUTION_VERSION, regime="ALL",
        baseline_path=long_baseline, blueprint=long_blueprint, profile=long_profile,
        parameters=long_parameters, plan_inputs=long_inputs,
        source_paths=LONG_IDENTITY_SOURCES, runtime_paths=set(LONG_RUNTIME_SOURCES),
        seed=20260929, entry_latency_bars=4,
        fee_model="5bps_per_side", slippage_model="5bps_per_side",
        profile_id="long_69k_raw_registered_unit_diagnostic_v1",
    )

    short_source = _ref(SHORT_SOURCE_PATH, "context", input_kind="short_signal_source")
    for candidate_id, regime in SHORT_REGISTERED_REGIMES.items():
        suffix = "short_sideways" if regime == "SIDEWAYS_LOWVOL" else "short_transition"
        parameters = {"execution_contract": dict(SHORT_EXECUTION_CONTRACT)}
        profile = {
            "schema_version": "registered_candidate_execution_profile_v1",
            "candidate_id": candidate_id,
            "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
            "engine": "shared_backtrader_raw_bar_v1",
            "return_basis": "unlevered_fixed_notional_bps",
            "execution_contract": dict(SHORT_EXECUTION_CONTRACT),
            "signal_fit": "purged_rolling_raw_refit",
            "rolling_final_inference_policy": "score_observed_prefix",
            "risk_status": "diagnostic_only",
            "portfolio_sizing": "fixed_unit_diagnostic_only",
            "funding": "excluded",
        }
        blueprint = {
            "candidate_id": candidate_id,
            "market_mechanism": f"Frozen H96 causal-ranker hypothesis scoped to {regime}.",
            "setup": {
                "canonical_source": {"path": SHORT_SOURCE_PATH, "sha256": short_source["sha256"]},
                "regime": regime,
                "quantiles": "canonical per-symbol quantiles from the registered source artifact",
            },
            "trigger": "Closed-bar score meets the preregistered calibration quantile after purged rolling refit.",
            "confirmation": f"Causal regime mask equals {regime}; per-symbol setup mask is recorded for every bar.",
            "invalidation": (
                "A target-regime candle with stale/missing required context is BLOCKED; insufficient rolling "
                "fit or incomplete candle clock rejects the run; occupied position suppresses entry."
            ),
            "exit_model": "Next-open entry, H96 time exit; no stop or take-profit is defined.",
            "risk_model": "Fixed-unit diagnostic only; no leverage, wallet, stop-risk, or funding claim.",
            "validation_gates": "Full raw signal mask and decision trace; scientific and portfolio gates remain separate.",
        }
        inputs = [*_market_inputs(), dict(short_source)]
        candidate_slug = (
            "short_causal_ranker_sideways_h96"
            if regime == "SIDEWAYS_LOWVOL"
            else "short_causal_ranker_transition_h96"
        )
        baseline = f"{BASELINE_DIR}/{candidate_slug}_trades.parquet"
        _common_plan(
            plan_dir=plan_dir, experiment_prefix=plan_dir.name, candidate_id=candidate_id,
            candidate_version=SHORT_REGISTERED_EXECUTION_VERSION, regime=regime,
            baseline_path=baseline, blueprint=blueprint, profile=profile,
            parameters=parameters, plan_inputs=inputs,
            source_paths=SHORT_IDENTITY_SOURCES, runtime_paths=set(SHORT_RUNTIME_SOURCES),
            seed=20260901, entry_latency_bars=0,
            fee_model="included_in_fixed_20bps_roundtrip",
            slippage_model="included_in_fixed_20bps_roundtrip",
            profile_id="short_h96_rolling_raw_unit_diagnostic_v1",
        )

    return sorted(plan_dir.glob("*_research_plan_v2.json"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="analysis/research_protocol/plans/three_reference_v2_migration_20260929",
    )
    args = parser.parse_args()
    try:
        paths = build_plans(args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"plan preparation failed closed: {exc}\n")
    for path in paths:
        print(f"PLAN {path.relative_to(ROOT).as_posix()} sha256={gov.file_hash(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
