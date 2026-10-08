# -*- coding: utf-8 -*-
"""Adapter boundary between research labs and shadow bundles.

The orchestrator does not run a backtest.  A lab supplies its already-produced
artifacts; this module validates lineage, creates a versioned manifest and
emits the only artifact the shadow runtime is allowed to consume.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

from analysis.pipeline_contracts import (
    ArtifactRecord,
    ExecutionProfile,
    ResearchRun,
    ShadowBundle,
    ValidationSnapshot,
    canonical_hash,
    describe_artifact,
    environment_fingerprint,
    load_json_object,
    new_run_id,
    sha256_file,
    utc_now,
    write_json_atomic,
)


DEFAULT_ROOT = Path(__file__).resolve().parents[2]

BLUEPRINT_REQUIRED_FIELDS = (
    "market_mechanism",
    "setup",
    "trigger",
    "confirmation",
    "invalidation",
    "exit_model",
    "risk_model",
    "validation_gates",
)


def _component_horizon(component: str | None) -> int | None:
    if not component:
        return None
    for token in reversed(str(component).split("::")):
        if token.lower().startswith("h") and token[1:].isdigit():
            return int(token[1:])
    return None


def _scope_symbol(value: str) -> str:
    """Canonicalize spot/perpetual symbol aliases for scope comparisons."""

    compact = re.sub(r"[^A-Z0-9]", "", str(value).upper())
    if compact.endswith("USDT"):
        compact = compact[:-4]
    return compact


def _research_run_directory(root: Path, run_id: str) -> Path:
    """Return a safe run output directory owned by ``analysis/runs``."""

    value = str(run_id)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("invalid research run id")
    root_path = root.resolve()
    runs_root = root_path / "analysis" / "runs"
    if not runs_root.resolve().is_relative_to(root_path):
        raise ValueError("research run root escapes project root")
    run_dir = runs_root / value
    if not run_dir.is_relative_to(runs_root):
        raise ValueError("research run output escapes analysis/runs")
    return run_dir


def _assert_no_reparse_components(path: Path, root: Path) -> None:
    """Reject symlinks/junctions along an output path before writing through it."""

    root_path = Path(os.path.abspath(root))
    target = Path(os.path.abspath(path))
    try:
        relative = target.relative_to(root_path)
    except ValueError as exc:
        raise ValueError(f"output path escapes project root: {path}") from exc
    current = root_path
    for part in relative.parts:
        current = current / part
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            continue
        is_junction = getattr(current, "is_junction", None)
        if (
            current.is_symlink()
            or (callable(is_junction) and is_junction())
            or (getattr(metadata, "st_file_attributes", 0) & 0x400) != 0
        ):
            raise ValueError(f"output path contains a symlink/junction: {current}")


def _json_bytes(payload: Any) -> bytes:
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n"
    return text.replace("\n", os.linesep).encode("utf-8")


def _assert_safe_json_write(path: Path, root: Path) -> None:
    _assert_no_reparse_components(path, root)
    temporary = path.with_suffix(path.suffix + ".tmp")
    backup = path.with_suffix(path.suffix + ".bak")
    backup_temporary = backup.with_suffix(backup.suffix + ".tmp")
    for sidecar in (temporary, backup, backup_temporary):
        _assert_no_reparse_components(sidecar, root)


def _validate_registered_scope(requested: str | dict[str, Any], registered: dict[str, Any]) -> str:
    """Bind the human scope label to the immutable registered scope."""

    if not isinstance(registered, dict):
        raise ValueError("registered research scope missing")
    if isinstance(requested, dict):
        if requested != registered:
            raise ValueError("requested scope differs from registered research scope")
        # Exact structured scope needs no invented duration/holdout label.
        # "registered" means precisely these bounds, not a two-year claim.
        label = requested.get("scope_id") or requested.get("scope_label") or requested.get("label") or "registered"
        if label not in {"registered", "full", "recent_270d", "recent_180d", "recent_120d", "holdout"}:
            raise ValueError("exact registered scope requires a supported scope label")
        requested_label = str(label)
    else:
        requested_label = str(requested)
        declared_label = next(
            (
                str(registered[key])
                for key in ("scope_id", "scope_label", "label")
                if registered.get(key) not in (None, "")
            ),
            None,
        )
        if declared_label is not None and requested_label != declared_label:
            raise ValueError("requested scope differs from registered research scope")
    if requested_label == "full":
        try:
            start = datetime.fromisoformat(str(registered["start"]).replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(registered["end"]).replace("Z", "+00:00"))
            if (end - start).total_seconds() < 365 * 24 * 60 * 60:
                raise ValueError("registered narrow scope cannot be packaged as full")
        except KeyError:
            raise ValueError("registered full scope requires start and end")
        except (TypeError, ValueError) as exc:
            if "registered narrow scope" in str(exc):
                raise
            raise ValueError("registered scope dates are invalid") from exc
    elif requested_label in {"recent_270d", "recent_180d", "recent_120d"}:
        required_days = int(requested_label.split("_")[1][:-1])
        try:
            start = datetime.fromisoformat(str(registered["start"]).replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(registered["end"]).replace("Z", "+00:00"))
            if (end - start).total_seconds() < required_days * 24 * 60 * 60:
                raise ValueError("registered narrow scope cannot be packaged as " + requested_label)
        except KeyError:
            raise ValueError("registered scoped run requires start and end")
        except (TypeError, ValueError) as exc:
            if "registered narrow scope" in str(exc):
                raise
            raise ValueError("registered scope dates are invalid") from exc
    return requested_label


def blueprint_completeness(payload: dict[str, Any]) -> dict[str, Any]:
    """Return an explicit completeness result instead of guessing from names."""

    missing = [field for field in BLUEPRINT_REQUIRED_FIELDS if not payload.get(field)]
    return {"complete": not missing, "required_fields": list(BLUEPRINT_REQUIRED_FIELDS), "missing_fields": missing}


def _gate_status(value: Any) -> str:
    """Normalize report gate values without treating metadata as policy."""

    if isinstance(value, dict):
        raw = value.get("status")
        return str(raw or "").upper()
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    return str(value or "").upper()


def _mutable_json_copy(value: Any) -> Any:
    """Detach immutable run evidence into containers owned by the snapshot."""

    if isinstance(value, dict):
        return {key: _mutable_json_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mutable_json_copy(item) for item in value]
    return deepcopy(value)


def _artifact_kind(path: Path) -> str:
    name = path.name.lower()
    if "validation" in name:
        return "validation_report"
    if "blueprint" in name:
        return "blueprint"
    if "trade" in name or path.suffix.lower() in {".parquet", ".csv"}:
        return "trade_ledger"
    if "report" in name:
        return "research_report"
    return "artifact"


def _iter_declared_artifact_refs(value: Any) -> Iterable[dict[str, Any]]:
    """Yield every explicit ``{path, sha256}`` reference in a report tree."""

    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            yield value
            return
        for child in value.values():
            yield from _iter_declared_artifact_refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_declared_artifact_refs(child)


def _replay_registered_trial_for_decision_trace(
    root: Path,
    plan: dict[str, Any],
    trial_spec: dict[str, Any],
    receipt: dict[str, Any],
) -> Any:
    """Rebuild one migrated candidate's engine trace from exact plan bytes."""

    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
    from analysis.strategy_factory import research_governance as gov

    refs = plan.get("inputs")
    if not isinstance(refs, list) or not refs:
        raise ValueError("registered raw input snapshots are unavailable")
    inputs = verify_registered_inputs(root, refs)
    if gov._is_registered_long_execution_plan(plan):
        from analysis.strategy_factory.registered_long_execution import (
            _verify_executable_source_bindings,
            execute_registered_long_trial,
        )

        _verify_executable_source_bindings(plan, inputs)
        return execute_registered_long_trial(plan, trial_spec, receipt, inputs)
    if gov._is_registered_short_execution_plan(plan):
        from analysis.strategy_factory.registered_short_execution import (
            _verify_executable_source_bindings,
            execute_registered_short_trial,
        )
        from analysis.strategy_factory.registered_short_input_adapter import (
            prepare_registered_short_inputs,
        )

        _verify_executable_source_bindings(plan, inputs)
        prepared = prepare_registered_short_inputs(plan, inputs)
        return execute_registered_short_trial(plan, trial_spec, receipt, inputs, prepared)
    raise ValueError("candidate version has no deterministic registered raw-input replay")


def _registered_decision_trace_gate(
    root: Path,
    report: dict[str, Any],
    registered: dict[str, Any],
) -> dict[str, Any]:
    """Re-verify complete raw-data decision traces for a migrated v2 candidate.

    This is a structural gate only. Scientific checks remain independent and
    shadow admission still requires every registered research check to PASS.
    """
    unresolved = {
        "status": "NOT_VALIDATED",
        "reason": "registered raw-data execution trace is missing or incomplete",
    }
    plan = registered.get("plan") if isinstance(registered, dict) else None
    if not isinstance(plan, dict):
        return {**unresolved, "reason": "registered v2 plan is unavailable"}
    from analysis.strategy_factory import research_governance as gov
    if plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1":
        from research.execution.rule_execution import validate_trace_roster
        return validate_trace_roster(root, report, registered)
    candidate_id = plan.get("candidate_id")
    candidate_version = plan.get("candidate_version")
    supported = gov._is_registered_long_execution_plan(plan) or gov._is_registered_short_execution_plan(plan)
    if not supported:
        return {**unresolved, "reason": "candidate version has no registered raw-data execution adapter"}

    trials = report.get("trials")
    if not isinstance(trials, list) or not trials:
        return {**unresolved, "reason": "v2 report contains no trial traces"}
    trial_specs = gov._trial_specs_by_id(plan)
    if not isinstance(trial_specs, dict) or not trial_specs:
        return {**unresolved, "reason": "registered trial roster is missing"}
    trial_ids = [item.get("trial_id") for item in trials if isinstance(item, dict)]
    if len(trial_ids) != len(trials) or set(trial_ids) != set(trial_specs):
        return {**unresolved, "reason": "report traces do not cover the complete preregistered trial roster"}
    if any(item.get("status") != "RESEARCH_MORE" for item in trials):
        return {**unresolved, "reason": "every migrated diagnostic trial must carry a raw execution trace"}

    from analysis.pipeline_contracts import StrategyIdentity
    from analysis.strategy_factory.decision_trace import deserialize_decision_trace
    import pandas as pd

    identity = StrategyIdentity.from_dict(plan.get("strategy_identity", {}))
    if identity.candidate_id != candidate_id or identity.candidate_version != candidate_version:
        raise ValueError("registered decision-trace StrategyIdentity differs from the plan")
    scope = plan.get("scope")
    if not isinstance(scope, dict) or not isinstance(scope.get("symbols"), list):
        return {**unresolved, "reason": "registered scope lacks a symbol roster"}
    start = pd.Timestamp(scope.get("start"))
    end = pd.Timestamp(scope.get("end"))
    if start.tzinfo is None or end.tzinfo is None or start.utcoffset().total_seconds() != 0 or end.utcoffset().total_seconds() != 0:
        raise ValueError("registered decision-trace scope must use explicit UTC timestamps")
    expected_clock = pd.date_range(start, end, freq="1h", inclusive="left")
    if expected_clock.empty or end <= start:
        raise ValueError("registered decision-trace scope must contain at least one candle")
    expected_keys = {
        (_scope_symbol(symbol), stamp.isoformat())
        for symbol in scope["symbols"]
        for stamp in expected_clock
    }
    if len(expected_keys) != len(scope["symbols"]) * len(expected_clock):
        raise ValueError("registered decision-trace scope contains duplicate canonical symbols")

    validated_trials: list[dict[str, Any]] = []
    for trial in trials:
        result_ref = trial.get("artifact")
        receipt = trial.get("receipt")
        if not isinstance(result_ref, dict) or not isinstance(receipt, dict):
            return {**unresolved, "reason": f"trial {trial['trial_id']} has no result artifact or durable receipt"}
        result = gov._read_verified_json(root, result_ref)
        artifacts = result.get("execution_artifacts")
        required_artifact_keys = {"execution", "decision_trace", "ledger"}
        if plan.get("raw_control_replay") is not None:
            required_artifact_keys.add("engine_frames_snapshot")
        if not isinstance(artifacts, dict) or not required_artifact_keys.issubset(artifacts):
            return {
                **unresolved,
                "reason": f"trial {trial['trial_id']} lacks the complete execution artifact set",
            }
        if "portfolio_diagnostic" not in artifacts:
            return {
                **unresolved,
                "reason": f"trial {trial['trial_id']} lacks its registered portfolio diagnostic",
            }
        gov.validate_registered_trial_result(root, result, receipt, plan)
        gov._validate_registered_portfolio_diagnostic(root, result, receipt, plan)
        expected_artifact_keys = {
            "execution", "decision_trace", "ledger", "portfolio_diagnostic"
        }
        if plan.get("raw_control_replay") is not None:
            expected_artifact_keys.add("engine_frames_snapshot")
        if not isinstance(artifacts, dict) or set(artifacts) != expected_artifact_keys:
            return {**unresolved, "reason": f"trial {trial['trial_id']} lacks the complete execution artifact set"}
        execution = gov._read_verified_json(root, artifacts["execution"])
        trace_payload = gov._read_verified_json(root, artifacts["decision_trace"])
        ledger = gov._read_verified_json(root, artifacts["ledger"])
        expected_binding = {
            "candidate_id": identity.candidate_id,
            "candidate_version": identity.candidate_version,
            "strategy_identity_hash": identity.identity_hash,
            "trial_id": trial["trial_id"],
            "receipt_hash": receipt.get("receipt_hash"),
        }
        if execution.get("artifact_kind") not in {
            "registered_long_execution",
            "registered_short_execution",
        } or any(execution.get(key) != value for key, value in expected_binding.items()):
            raise ValueError(f"trial {trial['trial_id']} execution artifact identity mismatch")
        if execution.get("execution_hash") != gov.digest(
            {key: value for key, value in execution.items() if key != "execution_hash"}
        ):
            raise ValueError(f"trial {trial['trial_id']} execution artifact hash mismatch")
        if (
            execution.get("decision_trace_artifact") != artifacts["decision_trace"]
            or execution.get("ledger_artifact") != artifacts["ledger"]
            or ledger.get("trial_id") != trial["trial_id"]
            or ledger.get("strategy_identity_hash") != identity.identity_hash
        ):
            raise ValueError(f"trial {trial['trial_id']} execution artifact edges are inconsistent")
        trace = deserialize_decision_trace(
            trace_payload,
            expected_strategy_identity_hash=identity.identity_hash,
            expected_engine_input_hash=execution.get("engine_input_hash"),
        )
        if (
            trace.trace_hash != execution.get("decision_trace_hash")
            or len(trace.rows) != execution.get("decision_count")
        ):
            raise ValueError(f"trial {trial['trial_id']} decision trace hash/count mismatch")
        trace_keys = {
            (_scope_symbol(row.record.symbol), pd.Timestamp(row.record.bar_open).isoformat())
            for row in trace.rows
        }
        if trace_keys != expected_keys:
            raise ValueError(f"trial {trial['trial_id']} decision trace does not cover every registered candle")
        if not isinstance(plan.get("inputs"), list) or not plan["inputs"]:
            return {
                **unresolved,
                "reason": "registered raw input snapshots are unavailable for decision-trace replay",
                "candidate_id": identity.candidate_id,
                "candidate_version": identity.candidate_version,
                "strategy_identity_hash": identity.identity_hash,
            }
        replayed = _replay_registered_trial_for_decision_trace(
            root, plan, trial_specs[trial["trial_id"]], receipt
        )
        replay_trace = replayed.decision_trace.to_dict()
        if replay_trace != trace_payload:
            raise ValueError(f"trial {trial['trial_id']} persisted decision trace disagrees with raw-input replay")
        replay_engine = replayed.engine_result
        if (
            replay_engine.get("engine_input_hash") != execution.get("engine_input_hash")
            or replay_engine.get("decisions") != execution.get("engine_decisions")
        ):
            raise ValueError(f"trial {trial['trial_id']} persisted engine decisions disagree with raw-input replay")
        # Decision parity alone is insufficient: it can prove that both runs
        # saw the same inputs without proving that the execution lifecycle and
        # accounting outputs were reproduced.  Compare every persisted engine
        # output plus the separately materialized ledger to the raw replay.
        from analysis.strategy_factory.registered_trial_runner import _json_safe

        replay_output_pairs = (
            ("engine_trades", "trades"),
            ("engine_events", "events"),
            ("engine_orders", "orders"),
            ("engine_unfinished", "unfinished"),
        )
        for persisted_key, replay_key in replay_output_pairs:
            if persisted_key not in execution or replay_key not in replay_engine:
                raise ValueError(
                    f"trial {trial['trial_id']} raw-input replay is missing {persisted_key}"
                )
            if _json_safe(replay_engine[replay_key]) != execution[persisted_key]:
                raise ValueError(
                    f"trial {trial['trial_id']} persisted {persisted_key} disagree with raw-input replay"
                )
        replay_ledger_rows = _json_safe(getattr(replayed, "ledger_rows", None))
        if not isinstance(replay_ledger_rows, list) or replay_ledger_rows != ledger.get("rows"):
            raise ValueError(
                f"trial {trial['trial_id']} persisted ledger rows disagree with raw-input replay"
            )
        validated_trials.append({
            "trial_id": trial["trial_id"],
            "receipt_hash": receipt.get("receipt_hash"),
            "execution_artifact": artifacts["execution"],
            "decision_trace_artifact": artifacts["decision_trace"],
            "ledger_artifact": artifacts["ledger"],
            "portfolio_diagnostic_artifact": artifacts["portfolio_diagnostic"],
            **({"engine_frames_snapshot_artifact": artifacts["engine_frames_snapshot"]}
               if "engine_frames_snapshot" in artifacts else {}),
            "decision_count": len(trace.rows),
            "trade_count": len(replay_ledger_rows),
            "trace_hash": trace.trace_hash,
            "raw_input_replay": "PASS",
            "execution_and_ledger_replay": "PASS",
        })

    return {
        "status": "PASS",
        "method": "registered_complete_raw_data_execution_ledger_replay_v3",
        "reason": "registered raw input bytes reproduced the full decision trace, engine lifecycle outputs, and trade ledger",
        "candidate_id": identity.candidate_id,
        "candidate_version": identity.candidate_version,
        "strategy_identity_hash": identity.identity_hash,
        "scope": {
            "symbols": list(scope["symbols"]),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "timeframe": "1h",
        },
        "trials": validated_trials,
    }


def build_research_run(
    *,
    root: str | Path,
    candidate_id: str,
    candidate_version: str,
    blueprint_path: str | Path,
    report_paths: Iterable[str | Path],
    ledger_paths: Iterable[str | Path] = (),
    data_snapshot_id: str,
    context_snapshot_id: str | None,
    execution_profile: ExecutionProfile,
    parameters: dict[str, Any],
    scope: str | dict[str, Any] = "full",
    scenario: str = "base",
    engine: str = "canonical",
    run_id: str | None = None,
    generated_at: str | None = None,
    strict_blueprint: bool = False,
    protocol_report_path: str | Path | None = None,
) -> tuple[ResearchRun, dict[str, Any]]:
    root_path = Path(root).resolve()
    profile_ok, profile_errors = execution_profile.validate()
    if not profile_ok:
        raise ValueError("invalid execution profile: " + ",".join(profile_errors))
    def _resolve_input(path: str | Path) -> Path:
        # Every immutable input must be owned by this research root.  Joining
        # an absolute Path happens to discard ``root_path`` in pathlib, so an
        # explicit containment check is required before the artifact can be
        # hashed or copied into a run.
        item = (root_path / Path(path)).resolve()
        if not item.is_relative_to(root_path):
            raise ValueError(f"research artifact outside project root: {path}")
        if any(part.lower().startswith(".env") or part.lower() == ".ssh" for part in item.parts):
            raise ValueError(f"secret file is not research evidence: {path}")
        return item

    blueprint = _resolve_input(blueprint_path)
    ledgers = [_resolve_input(path) for path in ledger_paths]
    sources = [
        blueprint,
        *(_resolve_input(path) for path in report_paths),
        *ledgers,
    ]
    missing = [str(path) for path in sources if not path.exists()]
    if missing:
        raise FileNotFoundError("missing research artifacts: " + ", ".join(missing))
    records = [describe_artifact(root_path, path, kind="trade_ledger" if path in ledgers else _artifact_kind(path)) for path in sources]
    governance = {"status": "LEGACY_UNREGISTERED", "shadow_packaging_allowed": False}
    parameter_hash = canonical_hash(parameters)
    registered_scope_descriptor: dict[str, Any] | None = None
    effective_scope = str(scope) if not isinstance(scope, dict) else str(scope.get("scope_id") or scope.get("scope_label") or "registered")
    if candidate_id.startswith("MECH_LONG_") and protocol_report_path is None:
        raise ValueError("mechanism pipeline receipt required")
    if protocol_report_path is not None:
        from analysis.strategy_factory.research_governance import CHECKS, validate_report, reference, registration
        protocol_path = _resolve_input(protocol_report_path)
        protocol_report = load_json_object(protocol_path)
        governance = validate_report(protocol_report, root_path)
        if protocol_report.get("schema_version") != "research_report_v2" and (
            candidate_id.startswith("MECH_LONG_") or protocol_report.get("mechanism_pipeline") is not None
        ):
            from analysis.strategy_factory.mechanism_pipeline.runner import verify_authority
            verify_authority(protocol_report, root_path)
        for key, expected in (("candidate_id", candidate_id), ("candidate_version", candidate_version)):
            if protocol_report.get(key) != expected:
                raise ValueError(f"protocol/run identity mismatch: {key}")
        registered_path = reference(root_path, protocol_report["registration"])
        registered = registration(root_path, registered_path)
        if protocol_report.get("schema_version") == "research_report_v2":
            from analysis.strategy_factory.trial_receipts import get_sealed_trial_receipt_artifacts

            receipt_artifact_refs = get_sealed_trial_receipt_artifacts(root_path, registered)
            if receipt_artifact_refs.get("terminal") is not True or "outcomes" not in receipt_artifact_refs:
                raise ValueError("v2 ResearchRun requires a terminal trial execution seal")
            for ref_key, kind in (
                ("manifest", "trial_receipt_manifest"),
                ("outcomes", "trial_execution_outcomes"),
                ("seal", "trial_receipt_seal"),
            ):
                receipt_ref = receipt_artifact_refs[ref_key]
                receipt_path = reference(root_path, receipt_ref)
                receipt_record = describe_artifact(root_path, receipt_path, kind=kind)
                if receipt_record.sha256 != receipt_ref["sha256"]:
                    raise ValueError(f"trial receipt {ref_key} changed while recording provenance")
                records.append(receipt_record)
        registered_scope_descriptor = dict(registered["plan"]["scope"])
        effective_scope = _validate_registered_scope(scope, registered_scope_descriptor)
        if registered["plan"]["execution"]["profile_id"] != execution_profile.profile_id:
            raise ValueError("protocol execution profile mismatch")
        if registered["plan"]["execution"]["profile_hash"] != canonical_hash(execution_profile.to_dict()):
            raise ValueError("protocol execution profile hash mismatch")
        if registered["plan"].get("experiment_mode") == "fixed_candidate_prospective_observation":
            selection = registered["plan"].get("selection", {})
            forward_contract = registered["plan"].get("forward_observation_contract", {})
            recipe_ref = forward_contract.get("deployed_recipe")
            if not isinstance(recipe_ref, dict):
                raise ValueError("fixed-candidate protocol recipe reference missing")
            recipe_path = reference(root_path, recipe_ref)
            recipe_inputs = [
                item for item in registered["plan"].get("inputs", [])
                if isinstance(item, dict)
                and item.get("path") == recipe_ref.get("path")
                and item.get("sha256") == recipe_ref.get("sha256")
            ]
            registered_parameter_hash = selection.get("parameter_hash")
            if (
                len(recipe_inputs) != 1
                or not isinstance(registered_parameter_hash, str)
                or recipe_ref.get("sha256") != registered_parameter_hash
                or load_json_object(recipe_path) != parameters
            ):
                raise ValueError("fixed-candidate protocol parameters differ from the registered recipe")
            # Fixed-candidate plans bind the selected recipe by its exact file
            # bytes. Preserve that identity even when JSON formatting differs
            # from the orchestrator's canonical object serialization.
            parameter_hash = registered_parameter_hash
        elif registered["plan"]["selection"]["parameter_hash"] != parameter_hash:
            raise ValueError("protocol parameter hash mismatch")
        if reference(root_path, registered["plan"]["blueprint"]).resolve() != blueprint.resolve():
            raise ValueError("protocol blueprint mismatch")
        protocol_ledger = reference(root_path, protocol_report["artifacts"]["ledger"])
        if protocol_ledger.resolve() not in {path.resolve() for path in sources if path != blueprint}:
            raise ValueError("protocol ledger must be an explicit run artifact")
        records.extend((
            describe_artifact(root_path, protocol_path, kind="governed_research_report"),
            describe_artifact(root_path, registered_path, kind="research_registration"),
        ))
        # Freeze the complete reference graph, not only the three minimum
        # contract checks.  Otherwise a report-level human/baseline/trial
        # artifact or a registered plan input can remain mutable outside the
        # run manifest while the report itself still looks immutable.
        known_artifacts = {Path(item.path).resolve(): item.sha256 for item in records}

        def freeze_declared_reference(ref: Any, kind: str) -> Path:
            path = reference(root_path, ref)
            existing_hash = known_artifacts.get(path.resolve())
            if existing_hash is not None:
                if existing_hash != ref["sha256"]:
                    raise ValueError(f"artifact hash conflict in research reference graph: {path}")
                return path
            records.append(describe_artifact(root_path, path, kind=kind))
            known_artifacts[path.resolve()] = ref["sha256"]
            return path

        # Report and registration payloads are themselves signed JSON roots;
        # every explicit artifact edge below them must be copied as well.  A
        # JSON evidence node can point to another JSON node, so walk the
        # complete reference graph rather than stopping at one level.
        for declared_ref in _iter_declared_artifact_refs(protocol_report):
            freeze_declared_reference(declared_ref, "governance_declared_source")
        for declared_ref in _iter_declared_artifact_refs(registered):
            freeze_declared_reference(declared_ref, "registered_plan_input")
        pending: list[tuple[dict[str, Any], str]] = []
        pending.extend((declared_ref, "governance_declared_source") for declared_ref in _iter_declared_artifact_refs(protocol_report))
        pending.extend((declared_ref, "registered_plan_input") for declared_ref in _iter_declared_artifact_refs(registered))
        for check_name, check in protocol_report["checks"].items():
            if check.get("status") == "PASS":
                pending.append((check.get("evidence"), f"governance_{check_name}_evidence"))
        expanded: set[Path] = set()
        while pending:
            declared_ref, kind = pending.pop()
            artifact_path = freeze_declared_reference(declared_ref, kind)
            if artifact_path in expanded or artifact_path.suffix.lower() != ".json":
                continue
            expanded.add(artifact_path)
            if (
                protocol_report.get("schema_version") == "research_report_v2"
                and registered["plan"].get("experiment_mode") == "fixed_candidate_prospective_observation"
                and artifact_path.name in {
                    "shadow_bundle.json", "artifact_manifest.json", "registration.json",
                    "research_plan.template.json",
                }
            ):
                # These fixed-candidate plan inputs are themselves hash-pinned.
                # Bundles contain local references; prior registrations and
                # manifests also point to historical artifacts outside this
                # plan's input set. The forward plan separately pins every
                # artifact needed to reconstruct this run.
                continue
            payload = load_json_object(artifact_path)
            pending.extend((nested_ref, f"{kind}_source") for nested_ref in _iter_declared_artifact_refs(payload))
    blueprint_payload = load_json_object(blueprint)
    blueprint_check = blueprint_completeness(blueprint_payload)
    if strict_blueprint and not blueprint_check["complete"]:
        raise ValueError("incomplete strategy blueprint: " + ",".join(blueprint_check["missing_fields"]))
    governance_gates: dict[str, Any] = {}
    if protocol_report_path is not None:
        if protocol_report.get("schema_version") == "research_report_v2":
            not_validated = {"status": "NOT_VALIDATED", "reason": "registered report unresolved"}
            governance_gates = {
                key: deepcopy(protocol_report["checks"].get(key, not_validated))
                for key in CHECKS
            }
            # Preserve report-level unresolved items that are protocol caveats
            # rather than members of the fixed scientific check matrix.
            for key in governance.get("unresolved", []):
                governance_gates.setdefault(
                    key,
                    deepcopy(protocol_report["checks"].get(key, not_validated)),
                )
        else:
            governance_gates = {
                key: deepcopy(protocol_report["checks"].get(
                    key, {"status": "NOT_VALIDATED", "reason": "registered report unresolved"}
                ))
                for key in governance.get("unresolved", [])
            }
    if protocol_report_path is None or protocol_report.get("schema_version") != "research_report_v2":
        governance_gates["protocol_v2"] = {
            "status": "NOT_VALIDATED", "reason": "new shadow requires a v2 registered report",
        }
    else:
        governance_gates["protocol_v2"] = {"status": "PASS"}
        governance_gates["canonical_decision_trace"] = _registered_decision_trace_gate(
            root_path, protocol_report, registered
        )
    run = ResearchRun(
        run_id=run_id or new_run_id(),
        candidate_id=str(candidate_id),
        candidate_version=str(candidate_version),
        blueprint_hash=canonical_hash(blueprint_payload),
        code_revision=environment_fingerprint(root_path).get("git_revision"),
        data_snapshot_id=str(data_snapshot_id),
        context_snapshot_id=context_snapshot_id,
        execution_profile_id=execution_profile.profile_id,
        parameter_hash=parameter_hash,
        artifacts=tuple(records),
        scope=effective_scope,
        scenario=str(scenario),
        engine=str(engine),
        generated_at=generated_at or utc_now(),
        as_of=max((record.modified_at or "" for record in records), default=None),
        execution_profile_hash=canonical_hash(execution_profile.to_dict()),
        governance_gates=governance_gates,
        registered_scope=registered_scope_descriptor,
    )
    manifest = {
        "schema_version": "artifact_manifest_v1",
        "run": run.to_dict(),
        "execution_profile": execution_profile.to_dict(),
        "parameters": parameters,
        "blueprint_validation": blueprint_check,
        "environment": environment_fingerprint(root_path),
        "research_governance": governance,
        "manifest_hash": canonical_hash({"run": run.to_dict(), "execution_profile": execution_profile.to_dict()}),
    }
    return run, manifest


def build_validation_snapshot(
    run: ResearchRun,
    metrics: dict[str, Any],
    gates: dict[str, dict[str, Any]],
    *,
    contract_ok: bool = False,
    safety_ok: bool = False,
    source_artifact_hashes: Iterable[str] = (),
) -> ValidationSnapshot:
    # Metadata booleans are not economic or contract checks. A missing status
    # is unresolved, never inferred from a truthy numeric/string value.
    gates = deepcopy({key: value for key, value in gates.items() if key not in {"research_only", "accepted", "live_promotion", "observation_allowed", "live_eligibility"}})
    # The registered report's unresolved evidence cannot be overwritten by callers.
    run_governance_gates = _mutable_json_copy(getattr(run, "governance_gates", {}))
    gates.update(run_governance_gates)
    contract_keys = {"contract_pass", "execution_profile_pass", "execution_profile_valid"}
    safety_keys = {"safety_pass", "execution_controls_pass", "runtime_safety_pass"}
    if any(key in gates and _gate_status(gates[key]) != "PASS" for key in contract_keys):
        contract_ok = False
    if any(key in gates and _gate_status(gates[key]) != "PASS" for key in safety_keys):
        safety_ok = False
    if not contract_ok:
        gates["contract_pass"] = {"status": "FAIL", "reason": "contract_check_failed"}
    else:
        # Permission must be represented by an explicit gate in the immutable
        # snapshot.  A caller-provided boolean is not sufficient evidence.
        gates["contract_pass"] = {"status": "PASS"}
    if not safety_ok:
        gates["safety_pass"] = {"status": "FAIL", "reason": "safety_check_failed"}
    else:
        # Keep the observation decision auditable and bind it to the same
        # snapshot that the runtime verifies before loading the bundle.
        gates["safety_pass"] = {"status": "PASS"}
    from analysis.strategy_factory.research_governance import CHECKS
    for key in CHECKS:
        gates.setdefault(key, {"status": "NOT_VALIDATED", "reason": "required evidence missing"})
    # Shadow is an observation boundary, but it is still a gated release
    # boundary for this project.  Every registered research check must be
    # explicitly PASS; NOT_VALIDATED/FAIL/UNKNOWN evidence must pause the
    # bundle.  Keeping this decision here prevents callers from treating the
    # contract/safety booleans as a substitute for WF, MC, timing, random
    # control, or portfolio-risk evidence.
    shadow_gate_blockers = [
        key for key in CHECKS
        if _gate_status(gates.get(key)) != "PASS"
    ]
    shadow_gate_blockers.extend(
        key for key, value in run_governance_gates.items()
        if _gate_status(value) != "PASS" and key not in shadow_gate_blockers
    )
    failed = [key for key, value in gates.items() if _gate_status(value) in {"FAIL", "FAILED", "BLOCKED"}]
    research_more = [key for key, value in gates.items() if _gate_status(value) not in {"PASS", "FAIL", "FAILED", "BLOCKED"}]
    from analysis.strategy_factory.research_governance import CHECKS
    research_more.extend(key for key in CHECKS if key not in gates)
    if not gates:
        research_more.append("validation_evidence_missing")
    if not contract_ok:
        failed.append("contract_pass")
    if not safety_ok:
        failed.append("safety_pass")
    validation_status = "FAILED" if failed else ("RESEARCH_MORE" if research_more else "PASS")
    allowed = bool(contract_ok and safety_ok and not shadow_gate_blockers
                   and validation_status == "PASS")
    return ValidationSnapshot(
        run_id=run.run_id,
        candidate_id=run.candidate_id,
        candidate_version=run.candidate_version,
        execution_profile_id=run.execution_profile_id,
        metrics=metrics,
        gates=gates,
        validation_status=validation_status,
        shadow_observation_allowed=allowed,
        scope=run.scope,
        scenario=run.scenario,
        engine=run.engine,
        source_artifact_hashes=tuple(str(item) for item in source_artifact_hashes),
    )


def build_fixed_candidate_forward_run(
    root: str | Path,
    report_ref: dict[str, Any],
) -> tuple[ResearchRun, dict[str, Any], ValidationSnapshot]:
    """Assemble a finalized forward report into pipeline models, fail-closed."""

    from analysis.strategy_factory import research_governance as gov

    root_path = Path(root).resolve()
    report_path = gov.reference(root_path, report_ref)
    report = gov.read(report_path)
    report_validation = gov.validate_report(report, root_path)
    if (
        report.get("schema_version") != "research_report_v2"
        or report_validation.get("schema_version") != "research_report_v2"
        or report_validation.get("observation_status") != "COMPLETE"
        or report_validation.get("shadow_observation_allowed") is not False
        or report_validation.get("live_eligibility") != "BLOCKED"
    ):
        raise ValueError("fixed-candidate forward report is not a fail-closed finalized observation")

    registration_ref = report.get("registration")
    if not isinstance(registration_ref, dict):
        raise ValueError("fixed-candidate forward report registration reference missing")
    registration_path = gov.reference(root_path, registration_ref)
    registered = gov.registration(root_path, registration_path)
    plan = registered["plan"]
    if plan.get("experiment_mode") != "fixed_candidate_prospective_observation":
        raise ValueError("forward run assembly requires a fixed-candidate prospective registration")

    checks = report.get("checks")
    if not isinstance(checks, dict) or set(checks) != set(gov.CHECKS):
        raise ValueError("fixed-candidate forward report must preserve every research gate")

    from analysis.strategy_factory.trial_receipts import get_sealed_trial_receipts

    sealed = get_sealed_trial_receipts(root_path, registered)
    trials = report.get("trials")
    if (
        sealed.get("terminal") is not True
        or report.get("trial_execution_seal_hash") != sealed.get("seal_hash")
        or not isinstance(trials, list)
        or len(trials) != 1
        or not isinstance(trials[0], dict)
    ):
        raise ValueError("forward report seal or selected trial differs from the registered execution")
    trial = trials[0]
    receipt = trial.get("receipt")
    result_ref = trial.get("artifact")
    if (
        not isinstance(receipt, dict)
        or not isinstance(result_ref, dict)
        or report.get("selected_trial_id") != receipt.get("trial_id")
        or receipt.get("receipt_hash") != sealed["receipts"][0].get("receipt_hash")
        or report.get("strategy_identity_hash") != plan["strategy_identity"].get("identity_hash")
    ):
        raise ValueError("forward report selected identity differs from the terminal registration")

    profile_refs = [
        item for item in plan.get("inputs", [])
        if isinstance(item, dict)
        and item.get("role") == "execution"
        and Path(str(item.get("path", ""))).name == "execution_profile.json"
    ]
    if len(profile_refs) != 1:
        raise ValueError("fixed-candidate registration must bind one execution profile")
    profile_payload = gov.read(gov.reference(root_path, profile_refs[0]))
    profile_fields = {
        name: profile_payload[name]
        for name in ExecutionProfile.__dataclass_fields__
        if name in profile_payload
    }
    profile_fields["required_context"] = tuple(profile_fields.get("required_context", ()))
    execution_profile = ExecutionProfile(**profile_fields)
    if canonical_hash(execution_profile.to_dict()) != plan["execution"]["profile_hash"]:
        raise ValueError("forward execution profile cannot be reconstructed exactly")

    forward_contract = plan.get("forward_observation_contract", {})
    recipe_ref = forward_contract.get("deployed_recipe")
    if (
        not isinstance(recipe_ref, dict)
        or recipe_ref.get("sha256") != plan.get("selection", {}).get("parameter_hash")
    ):
        raise ValueError("forward recipe hash differs from the registered selected identity")
    parameters = gov.read(gov.reference(root_path, recipe_ref))
    blueprint_path = gov.reference(root_path, plan["blueprint"])
    artifacts = report.get("artifacts", {})
    ledger_ref = artifacts.get("ledger") if isinstance(artifacts, dict) else None
    capture_ref = artifacts.get("forward_capture") if isinstance(artifacts, dict) else None
    if not isinstance(ledger_ref, dict) or not isinstance(capture_ref, dict):
        raise ValueError("forward report ledger or SQLite capture reference missing")
    capture = gov._read_verified_json(root_path, capture_ref)
    snapshot_manifest_ref = capture.get("snapshot_manifest")
    if not isinstance(snapshot_manifest_ref, dict):
        raise ValueError("forward capture snapshot manifest reference missing")
    snapshot_manifest = gov._read_verified_json(root_path, snapshot_manifest_ref)
    observed_snapshot_id = snapshot_manifest.get("snapshot_id")
    baseline_snapshot_id = forward_contract.get("baseline_snapshot_id")
    if not isinstance(observed_snapshot_id, str) or not isinstance(baseline_snapshot_id, str):
        raise ValueError("forward snapshot identity is missing")

    run, manifest = build_research_run(
        root=root_path,
        candidate_id=plan["candidate_id"],
        candidate_version=plan["candidate_version"],
        blueprint_path=blueprint_path,
        report_paths=(),
        ledger_paths=(gov.reference(root_path, ledger_ref),),
        data_snapshot_id=observed_snapshot_id,
        context_snapshot_id=baseline_snapshot_id,
        execution_profile=execution_profile,
        parameters=parameters,
        scope="forward_observation",
        scenario="fixed_candidate_prospective_observation",
        engine="three_reference_forward_sqlite_v1",
        run_id=f"forward_{plan['experiment_id']}",
        generated_at=report["finished_at"],
        strict_blueprint=True,
        protocol_report_path=report_path,
    )

    provenance = {
        "experiment_id": plan["experiment_id"],
        "registration_hash": registered["registration_hash"],
        "registration_artifact": registration_ref,
        "trial_execution_seal_hash": sealed["seal_hash"],
        "selected_trial_id": report["selected_trial_id"],
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_ref["sha256"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "forward_capture_evidence_artifact": capture_ref,
        "ledger_artifact": ledger_ref,
        "observed_snapshot_id": observed_snapshot_id,
        "observed_sqlite_sha256": snapshot_manifest["snapshot"]["sha256"],
        "report_sha256": report_ref["sha256"],
    }
    source_hashes = (
        registration_ref["sha256"],
        sealed["seal_hash"],
        receipt["receipt_hash"],
        result_ref["sha256"],
        plan["strategy_identity"]["identity_hash"],
        capture_ref["sha256"],
        ledger_ref["sha256"],
        snapshot_manifest["snapshot"]["sha256"],
    )
    gates = {key: deepcopy(checks[key]) for key in gov.CHECKS}
    gates["forward_observation_integrity"] = {
        "status": "PASS",
        "registration_hash": registered["registration_hash"],
        "trial_execution_seal_hash": sealed["seal_hash"],
        "selected_trial_id": report["selected_trial_id"],
        "selected_result_sha256": result_ref["sha256"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
    }
    validation = build_validation_snapshot(
        run,
        {
            "forward_observation": provenance,
            "observed_metrics": deepcopy(report.get("metrics", {})),
            "forward_capture_summary": {
                "status": "STRUCTURAL_CAPTURE_ONLY",
                "captured_at": report["forward_observation"]["captured_at"],
            },
        },
        gates,
        contract_ok=True,
        safety_ok=False,
        source_artifact_hashes=source_hashes,
    )
    validation = replace(validation, generated_at=report["finished_at"])
    for key in gov.CHECKS:
        if run.governance_gates.get(key) != checks[key] or validation.gates.get(key) != checks[key]:
            raise ValueError(f"forward research gate status changed during run assembly: {key}")
    if validation.shadow_observation_allowed or validation.live_eligibility != "LIVE_INELIGIBLE":
        raise ValueError("forward observation assembly must remain shadow-paused and live-ineligible")
    if (
        manifest.get("run", {}).get("run_id") != run.run_id
        or manifest.get("run", {}).get("parameter_hash") != plan["selection"]["parameter_hash"]
        or run.execution_profile_hash != plan["execution"]["profile_hash"]
    ):
        raise ValueError("assembled forward ResearchRun differs from registered identity")
    return run, manifest, validation


def build_native_report_validation(
    run: ResearchRun,
    report: dict[str, Any],
    *,
    execution_profile: ExecutionProfile,
    report_artifact_ref: dict[str, Any] | None = None,
) -> ValidationSnapshot:
    """Convert a contract-native report into the common validation snapshot.

    This adapter is intentionally read-only. It does not rerun research and
    it never promotes a candidate. A report whose lineage/profile/status is
    incompatible becomes a failed contract gate, so the caller cannot package
    it into a shadow bundle by accident.
    """

    expected_hash = canonical_hash(execution_profile.to_dict())
    lineage = report.get("lineage") if isinstance(report.get("lineage"), dict) else {}
    spec_payload = report.get("spec") if isinstance(report.get("spec"), dict) else {}
    native_profile = spec_payload.get("execution_profile") if isinstance(spec_payload.get("execution_profile"), dict) else {}
    reported_hash = lineage.get("execution_profile_hash") or native_profile.get("profile_hash")
    gates = dict(report.get("gates") or {})
    profile_match = bool(reported_hash and str(reported_hash) == expected_hash)
    reported_report_hash = report.get("report_hash")
    report_without_hash = {key: value for key, value in report.items() if key != "report_hash"}
    report_hash_match = bool(
        isinstance(reported_report_hash, str)
        and re.fullmatch(r"[0-9a-f]{64}", reported_report_hash)
        and reported_report_hash == canonical_hash(report_without_hash)
    )
    registered_report_match = False
    if isinstance(report_artifact_ref, dict) and isinstance(report_artifact_ref.get("path"), str):
        try:
            registered_report_match = any(
                str(Path(item.path).as_posix()) == str(Path(report_artifact_ref["path"]).as_posix())
                and item.sha256 == report_artifact_ref.get("sha256")
                for item in run.artifacts
            )
        except (TypeError, ValueError):
            registered_report_match = False
    reported_candidate_id = report.get("candidate_id") or spec_payload.get("candidate_id")
    reported_candidate_version = report.get("candidate_version") or spec_payload.get("candidate_version")
    identity_match = (
        str(reported_candidate_id) == str(run.candidate_id)
        and str(reported_candidate_version) == str(run.candidate_version)
    )
    gates["contract_report_identity"] = {
        "status": "PASS" if identity_match else "FAIL",
        "expected_candidate_id": run.candidate_id,
        "reported_candidate_id": reported_candidate_id,
        "expected_candidate_version": run.candidate_version,
        "reported_candidate_version": reported_candidate_version,
    }
    gates["contract_profile_match"] = {
        "status": "PASS" if profile_match else "FAIL",
        "expected_hash": expected_hash,
        "reported_hash": reported_hash,
    }
    gates["contract_report_hash"] = {
        "status": "PASS" if report_hash_match else "FAIL",
        "reported_report_hash": reported_report_hash,
    }
    gates["contract_report_artifact"] = {
        "status": "PASS" if registered_report_match else "FAIL",
        "reported_artifact": report_artifact_ref,
    }
    if str(report.get("status", "")).upper() == "NON_COMPARABLE":
        gates["contract_report_comparable"] = {"status": "FAIL", "errors": report.get("errors", [])}
    else:
        gates["contract_report_comparable"] = {"status": "PASS"}
    metrics = {
        "pooled": report.get("pooled", {}),
        "per_symbol": report.get("per_symbol", {}),
        "lineage": lineage,
        "report_status": report.get("status"),
    }
    return build_validation_snapshot(
        run,
        metrics,
        gates,
        contract_ok=(
            identity_match
            and profile_match
            and report_hash_match
            and registered_report_match
            and str(report.get("status", "")).upper() != "NON_COMPARABLE"
        ),
        # A native research report is evidence about the research run, not an
        # authority for runtime safety.  Accepting a caller-controlled
        # ``safety_pass`` field here would let a forged report manufacture
        # observation permission.  Runtime safety must be supplied by the
        # separate, immutable deployment/safety path.
        safety_ok=False,
        source_artifact_hashes=[str(lineage.get("execution_profile_hash"))] if lineage.get("execution_profile_hash") else (),
    )


def _verify_observation_authority(
    root: str | Path,
    run: ResearchRun,
    validation: ValidationSnapshot,
) -> None:
    """Recompute v2 report authority instead of trusting caller-created gates."""
    from analysis.strategy_factory import research_governance as gov

    root_path = Path(root).resolve()

    def verified_record(kind: str) -> tuple[ArtifactRecord, Path]:
        matches = [item for item in run.artifacts if item.kind == kind]
        if len(matches) != 1:
            raise ValueError(f"observation requires exactly one {kind} artifact")
        record = matches[0]
        path = (root_path / record.path).resolve()
        if not path.is_relative_to(root_path) or not path.is_file():
            raise ValueError(f"registered {kind} artifact is missing or outside project root")
        current = describe_artifact(root_path, path, kind=kind)
        if current.sha256 != record.sha256:
            raise ValueError(f"registered {kind} artifact hash differs from research run")
        return record, path

    _, report_path = verified_record("governed_research_report")
    registration_record, registration_path = verified_record("research_registration")
    report = load_json_object(report_path)
    if report.get("schema_version") != "research_report_v2":
        raise ValueError("observation requires a registered v2 research report")
    report_registration = report.get("registration")
    if not isinstance(report_registration, dict):
        raise ValueError("registered report lacks its registration reference")
    report_registration_path = gov.reference(root_path, report_registration).resolve()
    if (
        report_registration_path != registration_path
        or report_registration.get("sha256") != registration_record.sha256
    ):
        raise ValueError("registered report and registration artifact identity/hash differ")

    registered = gov.registration(root_path, registration_path)
    plan = registered["plan"]
    for field in ("candidate_id", "candidate_version"):
        if report.get(field) != getattr(run, field) or plan.get(field) != getattr(run, field):
            raise ValueError(f"registered report/run identity mismatch: {field}")
    if run.registered_scope != plan.get("scope"):
        raise ValueError("registered scope differs from research run")
    _validate_registered_scope(run.scope, plan["scope"])
    if (
        plan.get("execution", {}).get("profile_hash") != run.execution_profile_hash
        or plan.get("selection", {}).get("parameter_hash") != run.parameter_hash
    ):
        raise ValueError("registered execution/parameter identity differs from research run")
    blueprint_path = gov.reference(root_path, plan["blueprint"])
    if canonical_hash(load_json_object(blueprint_path)) != run.blueprint_hash:
        raise ValueError("registered blueprint identity differs from research run")

    validated = gov.validate_report(report, root_path)
    if (
        validated.get("report_hash") != gov.digest(report)
        or validated.get("registration_hash") != registered.get("registration_hash")
    ):
        raise ValueError("registered report/registration hash verification failed")

    expected_gates = {
        key: deepcopy(report["checks"].get(
            key, {"status": "NOT_VALIDATED", "reason": "registered report unresolved"}
        ))
        for key in gov.CHECKS
    }
    for key in validated.get("unresolved", []):
        expected_gates.setdefault(
            key,
            deepcopy(report["checks"].get(
                key, {"status": "NOT_VALIDATED", "reason": "registered report unresolved"}
            )),
        )
    expected_gates["protocol_v2"] = {"status": "PASS"}
    expected_gates["canonical_decision_trace"] = _registered_decision_trace_gate(
        root_path, report, registered
    )
    run_gates = _mutable_json_copy(run.governance_gates)
    if run_gates != expected_gates:
        raise ValueError("research run gates differ from recomputed registered report evidence")
    for key, expected in expected_gates.items():
        if validation.gates.get(key) != expected:
            raise ValueError(f"validation snapshot gate differs from recomputed evidence: {key}")


def build_shadow_bundle(
    run: ResearchRun,
    validation: ValidationSnapshot,
    *,
    root: str | Path | None = None,
    execution_profile: ExecutionProfile,
    symbols: Iterable[str],
    sleeve: str,
    component: str | None = None,
    side: str,
    timeframe: str,
    strategy_parameters: dict[str, Any] | None = None,
    risk_cap: dict[str, Any] | None = None,
    required_context: Iterable[str] = (),
    expires_at: str | None = None,
) -> ShadowBundle:
    # A safety failure is still a valuable immutable research artifact, but it
    # must be emitted in PAUSED state so it cannot be consumed by shadow.  A
    # contract failure is different: without a valid clock/profile the
    # artifact cannot even be interpreted and is rejected outright.
    if type(validation.shadow_observation_allowed) is not bool:
        raise ValueError("validation observation permission must be boolean")
    from analysis.pipeline_contracts import NativeDiagnosticExecutionProfile
    diagnostic_native = isinstance(execution_profile, NativeDiagnosticExecutionProfile)
    if diagnostic_native and validation.shadow_observation_allowed:
        raise ValueError("native diagnostic profile cannot authorize shadow observation")
    if isinstance(symbols, (str, bytes)):
        raise ValueError("symbols must be an iterable of symbol strings")
    if isinstance(required_context, (str, bytes)):
        raise ValueError("required_context must be an iterable of context names")
    if strategy_parameters is None:
        strategy_parameters = {}
    elif not isinstance(strategy_parameters, dict):
        raise ValueError("strategy_parameters must be a JSON object")
    if risk_cap is not None and not isinstance(risk_cap, dict):
        raise ValueError("risk_cap must be a JSON object")
    try:
        normalized_symbols = tuple(symbols)
        normalized_context = tuple(required_context)
    except TypeError as exc:
        raise ValueError("symbols/required_context must be iterable") from exc
    if (
        not normalized_symbols
        or any(not isinstance(symbol, str) or not symbol.strip() for symbol in normalized_symbols)
        or len(set(normalized_symbols)) != len(normalized_symbols)
    ):
        raise ValueError("symbols must be unique non-empty strings")
    canonical_symbols = tuple(_scope_symbol(symbol) for symbol in normalized_symbols)
    if any(not symbol for symbol in canonical_symbols) or len(set(canonical_symbols)) != len(canonical_symbols):
        raise ValueError("symbols must be unique after canonical normalization")
    if (
        any(not isinstance(value, str) or not value.strip() for value in normalized_context)
        or len(set(normalized_context)) != len(normalized_context)
    ):
        raise ValueError("required_context must contain unique non-empty strings")
    normalized_side = str(side).upper().strip()
    if normalized_side not in {"LONG", "SHORT", "MIXED"}:
        raise ValueError("side must be LONG, SHORT or a registered MIXED rule portfolio")
    if normalized_side == "MIXED":
        from research.execution.rule_release import validate_portfolio_binding
        if execution_profile.to_dict().get("schema_version") != "registered_rule_execution_profile_v2":
            raise ValueError("mixed portfolio requires the exact v2 rule release profile")
        validate_portfolio_binding(strategy_parameters.get("rule_portfolio"),canonical_symbols)
        if strategy_parameters.get("execution_contract", {}).get("side") != "MIXED":
            raise ValueError("mixed portfolio differs from registered execution direction")
    normalized_timeframe = str(timeframe).lower().strip()
    if normalized_timeframe not in {"1h", "5m"}:
        raise ValueError("timeframe must be 1h or 5m")
    contract_status = _gate_status(validation.gates.get("contract_pass"))
    safety_status = _gate_status(validation.gates.get("safety_pass"))
    if validation.shadow_observation_allowed:
        if contract_status != "PASS" or safety_status != "PASS":
            raise ValueError("observation permission is not bound to contract/safety gates")
        from analysis.strategy_factory.research_governance import CHECKS
        unresolved_shadow_gates = [
            key for key in CHECKS
            if _gate_status(validation.gates.get(key)) != "PASS"
        ]
        if unresolved_shadow_gates:
            raise ValueError(
                "observation permission is not bound to research gates: "
                + ",".join(unresolved_shadow_gates)
            )
        if validation.validation_status != "PASS" or any(
                _gate_status(value) != "PASS" for value in validation.gates.values()):
            raise ValueError("observation permission requires a complete PASS snapshot")
        # A caller-supplied ValidationSnapshot cannot erase immutable run
        # caveats or claim v2/raw-trace authority that was never produced.
        required_run_gates = {"protocol_v2", "canonical_decision_trace"}
        run_gate_blockers = [
            key for key in sorted(required_run_gates | set(run.governance_gates))
            if _gate_status(run.governance_gates.get(key)) != "PASS"
            or _gate_status(validation.gates.get(key)) != "PASS"
        ]
        if run_gate_blockers:
            raise ValueError(
                "observation permission is not bound to registered run gates: "
                + ",".join(run_gate_blockers)
            )
        if root is None:
            raise ValueError("project root is required to verify observation authority")
        _verify_observation_authority(root, run, validation)
    contract_failures = {
        str(key)
        for key, value in validation.gates.items()
        if str(key) in {"contract_pass", "execution_profile_pass", "execution_profile_valid"}
        and _gate_status(value) in {"FAIL", "FAILED", "BLOCKED"}
    }
    if contract_failures:
        raise ValueError("contract gate failed; shadow bundle cannot be created")
    for key in ("run_id", "candidate_id", "candidate_version", "execution_profile_id", "scope", "scenario", "engine"):
        if getattr(run, key) != getattr(validation, key):
            raise ValueError(f"validation/run identity mismatch: {key}")
    if str(execution_profile.profile_id) != str(run.execution_profile_id):
        raise ValueError("execution profile id differs between research run and shadow bundle")
    if str(execution_profile.timeframe).lower().strip() != normalized_timeframe:
        raise ValueError("execution profile timeframe differs from shadow bundle timeframe")
    if int(execution_profile.horizon_bars) <= 0:
        raise ValueError("execution profile horizon must be positive")
    component_horizon = _component_horizon(component)
    if component_horizon is not None and int(execution_profile.horizon_bars) != component_horizon:
        raise ValueError(
            f"component horizon {component_horizon} differs from execution profile horizon {execution_profile.horizon_bars}"
        )
    from live_trading.core.entry_schedule import validate_schedule
    if diagnostic_native:
        valid, errors = execution_profile.validate()
        if not valid:
            raise ValueError("invalid native diagnostic profile: " + ','.join(errors))
        # A paused diagnostic artifact carries the native engine clock, not
        # an invented operational entry/risk policy. It cannot be activated.
    else:
        validate_schedule(execution_profile.to_dict(), strategy_parameters or {})
    if not any(str(artifact.kind) == "trade_ledger" for artifact in run.artifacts):
        raise ValueError("trade ledger artifact is required for a shadow bundle")
    kinds = {str(artifact.kind) for artifact in run.artifacts}
    if not {"governed_research_report", "research_registration"}.issubset(kinds):
        raise ValueError("registered research report required; legacy lab output cannot create a new shadow bundle")
    registered_scope = getattr(run, "registered_scope", None)
    if not isinstance(registered_scope, dict):
        raise ValueError("shadow bundle requires a structured registered scope")
    registered_symbols = registered_scope.get("symbols")
    if (
        not isinstance(registered_symbols, list)
        or not registered_symbols
        or any(not isinstance(symbol, str) or not _scope_symbol(symbol) for symbol in registered_symbols)
        or set(canonical_symbols) != {_scope_symbol(symbol) for symbol in registered_symbols}
    ):
        raise ValueError("shadow bundle symbols differ from the registered research scope")
    if not strategy_parameters:
        raise ValueError("strategy_parameters must be a non-empty JSON object")
    # Scientific gates are part of the shadow release boundary.  A paused
    # bundle may still be emitted as an auditable artifact, but an observation
    # permission cannot be emitted while any registered check is unresolved.
    if run.execution_profile_hash != canonical_hash(execution_profile.to_dict()):
        raise ValueError("execution profile hash differs from research run")
    if run.parameter_hash != canonical_hash(strategy_parameters or {}):
        raise ValueError("strategy parameter hash differs from research run")
    # A leveraged paper position must have an exchange-protectable loss
    # boundary.  Fixed-time-only leverage can remain a research artifact, but
    # it must not be emitted as an apparently runnable shadow bundle; the
    # runtime loader enforces the same invariant.
    parameters = strategy_parameters or {}
    if float(execution_profile.leverage or 1.0) > 1.0:
        exit_policy = parameters.get("exit_policy") if isinstance(parameters, dict) else None
        stop_policy = str((exit_policy or {}).get("stop_policy", "none")).lower() if isinstance(exit_policy, dict) else "none"
        stop_atr = (exit_policy or {}).get("stop_atr_mult") if isinstance(exit_policy, dict) else None
        stop_bps = (exit_policy or {}).get("stop_bps") if isinstance(exit_policy, dict) else None
        fixed_bps_ok = False
        if stop_policy in {"protective_fixed_bps", "fixed_bps"}:
            try:
                fixed_bps_ok = float(stop_bps) > 0
            except (TypeError, ValueError):
                fixed_bps_ok = False
        if stop_policy in {"none", "", "null"} or (stop_atr in {None, 0, 0.0, "0", "0.0"} and not fixed_bps_ok):
            raise ValueError("leveraged shadow bundle requires a protective stop")
    manifest_hash = canonical_hash({"run": run.to_dict(), "artifacts": [item.to_dict() for item in run.artifacts]})
    caveats = tuple(
        str(key)
        for key, value in validation.gates.items()
        if _gate_status(value) != "PASS"
    )
    bundle = ShadowBundle(
        bundle_id=f"shadow_{run.run_id}",
        run_id=run.run_id,
        candidate_id=run.candidate_id,
        candidate_version=run.candidate_version,
        blueprint_hash=run.blueprint_hash,
        artifact_manifest_hash=manifest_hash,
        execution_profile=execution_profile.to_dict(),
        symbols=tuple(sorted(normalized_symbols)),
        sleeve=str(sleeve),
        component=str(component or sleeve),
        side=normalized_side,
        timeframe=normalized_timeframe,
        strategy_parameters=parameters,
        required_context=tuple(sorted(normalized_context)),
        risk_cap=risk_cap or {"mode": "paper_only", "notional_multiple": 1.0},
        validation_status=validation.validation_status,
        validation_caveats=caveats,
        parity_scenario_id=f"{run.run_id}:{run.scenario}:{run.engine}",
        research_scenario_id=run.scenario,
        validation_snapshot_hash=canonical_hash(validation.to_dict()),
        research_scope=run.scope,
        research_engine=run.engine,
        research_as_of=run.as_of,
        status=("SHADOW_OBSERVATION_ALLOWED" if validation.shadow_observation_allowed else "SHADOW_PAUSED"),
        expires_at=expires_at,
    )
    valid, errors = bundle.validate()
    if not valid:
        raise ValueError("invalid shadow bundle: " + ",".join(errors))
    return bundle


def write_run_outputs(
    root: str | Path,
    run: ResearchRun,
    manifest: dict[str, Any],
    validation: ValidationSnapshot,
    bundle: ShadowBundle,
    *,
    update_latest_pointer: bool = True,
) -> dict[str, str]:
    root_path = Path(root).resolve()
    for artifact in run.artifacts:
        source = (root_path / Path(artifact.path)).resolve()
        if not source.is_relative_to(root_path):
            raise ValueError(f"source artifact outside project root: {artifact.path}")
        _assert_no_reparse_components(root_path / Path(artifact.path), root_path)
        if not source.is_file():
            raise ValueError(f"source artifact missing: {source}")
        if sha256_file(source) != artifact.sha256:
            raise ValueError(f"source artifact changed: {source}")
    if bundle is None or validation is None:
        raise ValueError("bundle and validation snapshot are required to write a research run")
    bundle_ok, bundle_errors = bundle.validate()
    if not bundle_ok:
        raise ValueError("invalid shadow bundle: " + ','.join(bundle_errors))
    diagnostic_native = bundle.execution_profile.get("schema_version") == "registered_native_diagnostic_profile_v1"
    observation_status = bundle is not None and bundle.status in {
        "SHADOW_OBSERVATION_ALLOWED",
        "SHADOW_RUNNING",
    }
    if not observation_status:
        # An audit artifact must not replace an admitted release pointer.
        update_latest_pointer = False
    if observation_status:
        if not validation.shadow_observation_allowed:
            raise ValueError("observation bundle is not backed by an allowed validation snapshot")
        for field in ("run_id", "candidate_id", "candidate_version"):
            if getattr(bundle, field) != getattr(run, field) or getattr(validation, field) != getattr(run, field):
                raise ValueError(f"observation bundle/run identity mismatch: {field}")
        if bundle.validation_snapshot_hash != canonical_hash(validation.to_dict()):
            raise ValueError("observation bundle validation snapshot hash mismatch")
        if bundle.artifact_manifest_hash != canonical_hash({
            "run": run.to_dict(),
            "artifacts": [item.to_dict() for item in run.artifacts],
        }):
            raise ValueError("observation bundle artifact manifest hash mismatch")
        _verify_observation_authority(root_path, run, validation)
    run_dir = _research_run_directory(root_path, run.run_id)
    _assert_no_reparse_components(run_dir, root_path)
    run_already_exists = run_dir.exists()
    (root_path / "analysis" / "runs").mkdir(parents=True, exist_ok=True)
    _assert_no_reparse_components(run_dir, root_path)
    run_dir.mkdir(exist_ok=run_already_exists)
    _assert_no_reparse_components(run_dir, root_path)
    if not run_dir.is_dir():
        raise ValueError(f"research run output is not a directory: {run_dir}")
    immutable_dir = run_dir / "artifacts"
    _assert_no_reparse_components(immutable_dir, root_path)
    immutable_dir.mkdir(parents=True, exist_ok=True)
    _assert_no_reparse_components(immutable_dir, root_path)
    manifest_path = run_dir / "artifact_manifest.json"
    validation_path = run_dir / "validation_snapshot.json"
    bundle_path = run_dir / "shadow_bundle.json"
    for output_path in (manifest_path, validation_path, bundle_path):
        _assert_safe_json_write(output_path, root_path)
    immutable_artifacts: list[dict[str, Any]] = []
    copied_sources: dict[Path, Path] = {}
    # A successor graph legitimately contains multiple research_report.json,
    # registration.json and ledger.json files. Preserve their distinct paths
    # through deterministic names rather than rejecting every composed run.
    sources_by_name: dict[str, set[Path]] = {}
    for artifact in run.artifacts:
        source = (root_path / Path(artifact.path)).resolve()
        sources_by_name.setdefault(source.name.casefold(), set()).add(source)
    for artifact in run.artifacts:
        source = (root_path / Path(artifact.path)).resolve()
        if not source.is_relative_to(root_path):
            raise ValueError(f"source artifact outside project root: {artifact.path}")
        if not source.exists() or not source.is_file():
            raise ValueError(f"source artifact missing: {source}")
        if describe_artifact(root_path, source, kind=artifact.kind).sha256 != artifact.sha256:
            raise ValueError(f"source artifact changed: {source}")
        copied_name = source.name
        if len(sources_by_name[source.name.casefold()]) > 1:
            copied_name = canonical_hash(source.relative_to(root_path).as_posix())[:16] + "--" + source.name
        target = immutable_dir / copied_name
        _assert_no_reparse_components(target, root_path)
        previous_source = copied_sources.get(target)
        if previous_source is not None and previous_source != source:
            raise ValueError(f"immutable artifact basename collision: {previous_source} vs {source}")
        if target.exists():
            if describe_artifact(root_path, target, kind=artifact.kind).sha256 != artifact.sha256:
                raise ValueError(f"immutable artifact collision: {target}")
        elif run_already_exists:
            raise ValueError(f"existing research run is incomplete; immutable artifact missing: {target}")
        else:
            shutil.copy2(source, target)
            _assert_no_reparse_components(target, root_path)
        target_record = describe_artifact(root_path, target, kind=artifact.kind)
        if target_record.sha256 != artifact.sha256 or target_record.byte_size != artifact.byte_size:
            raise ValueError(f"copied artifact changed: {target}")
        copied_sources[target] = source
        immutable_record = artifact.to_dict()
        immutable_record["path"] = target.relative_to(root_path).as_posix()
        immutable_artifacts.append(immutable_record)
    manifest = {**manifest, "immutable_artifacts": immutable_artifacts, "immutable_artifact_dir": str(immutable_dir.relative_to(root_path).as_posix())}
    output_payloads = {
        manifest_path: manifest,
        validation_path: validation.to_dict(),
        bundle_path: bundle.to_dict(),
    }
    if run_already_exists:
        expected_children = {"artifacts", *(path.name for path in output_payloads)}
        if {child.name for child in run_dir.iterdir()} != expected_children:
            raise ValueError(f"existing research run has unexpected or missing outputs: {run_dir}")
        expected_artifact_names = {target.name for target in copied_sources}
        if {child.name for child in immutable_dir.iterdir()} != expected_artifact_names:
            raise ValueError(f"existing immutable artifact set differs: {immutable_dir}")
        for output_path, payload in output_payloads.items():
            if not output_path.is_file():
                raise ValueError(f"existing research run output conflicts with retry: {output_path}")
            existing_bytes = output_path.read_bytes()
            if existing_bytes != _json_bytes(payload):
                try:
                    existing_payload = json.loads(existing_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    differing_fields = ["<unreadable-json>"]
                else:
                    differing_fields = sorted(
                        key for key in set(existing_payload) | set(payload)
                        if existing_payload.get(key) != payload.get(key)
                    ) if isinstance(existing_payload, dict) and isinstance(payload, dict) else ["<payload-shape>"]
                raise ValueError(
                    "existing research run output conflicts with retry: "
                    f"{output_path} (fields={differing_fields})"
                )
    else:
        for output_path, payload in output_payloads.items():
            write_json_atomic(output_path, payload)
    # Validate the serialized files, not only the in-memory dataclasses.  The
    # latest pointer is the hand-off from research to shadow; it must never be
    # advanced to a bundle whose artifact hashes or bundle hash fail on disk.
    from live_trading.core.shadow_bundle import load_shadow_bundle

    if diagnostic_native:
        # The diagnostic artifact has no operational risk policy and must
        # never reach the runtime loader or its latest activation pointer.
        # Verify the same immutable hashes/identity/snapshot for audit only.
        from live_trading.core.shadow_bundle import _verify_artifact_manifest, _verify_validation_snapshot, _verify_bundle_hash
        serialized = load_json_object(bundle_path)
        _verify_bundle_hash(serialized)
        _verify_artifact_manifest(bundle_path, serialized, root=root_path)
        _verify_validation_snapshot(bundle_path, serialized, root=root_path)
        update_latest_pointer = False
    else:
        load_shadow_bundle(bundle_path, require_unfrozen=False, verify_manifest=True, root=root_path)
    pointer = root_path / "analysis" / "runs" / "latest_shadow_bundle.json"
    if update_latest_pointer:
        _assert_safe_json_write(pointer, root_path)
        write_json_atomic(pointer, {"bundle_path": str(bundle_path.relative_to(root_path).as_posix()), "bundle_id": bundle.bundle_id, "updated_at": utc_now()})
    return {
        "run_dir": str(run_dir),
        "manifest": str(manifest_path),
        "validation": str(validation_path),
        "bundle": str(bundle_path),
        "latest_pointer": str(pointer),
    }


def _cli_execution_profile(parameters, *, timeframe, horizon_bars, protocol_report_path):
    """Never turn a funded rule release into the CLI's legacy default profile."""
    if "economic_profile" in parameters:
        from research.execution.rule_release import RuleExecutionProfile
        value = parameters["economic_profile"]
        if not isinstance(value, dict) or value.get("schema_version") not in {"registered_rule_execution_profile_v1", "registered_rule_execution_profile_v2"}:
            raise ValueError("CAPABILITY_REQUIRED: diagnostic economic profiles cannot be packaged as an operational release")
        if not protocol_report_path:
            raise ValueError("registered rule profile requires --protocol-report")
        profile = RuleExecutionProfile(value)
        if profile.timeframe != timeframe or (horizon_bars is not None and profile.horizon_bars != horizon_bars):
            raise ValueError("CLI timeframe/horizon differs from the exact registered rule profile")
        return profile
    return ExecutionProfile(timeframe=timeframe, horizon_bars=horizon_bars if horizon_bars is not None else 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a versioned research/shadow bundle from existing artifacts")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--candidate-version", required=True)
    parser.add_argument("--blueprint", required=True)
    parser.add_argument("--report", action="append", default=[])
    parser.add_argument("--ledger", action="append", default=[])
    parser.add_argument("--symbol", action="append", required=True)
    parser.add_argument("--sleeve", required=True)
    parser.add_argument("--side", required=True)
    parser.add_argument("--timeframe", required=True)
    parser.add_argument("--data-snapshot-id", required=True)
    parser.add_argument("--context-snapshot-id")
    parser.add_argument("--horizon-bars", type=int, default=None)
    parser.add_argument("--scope", choices=("registered", "full", "recent_270d", "recent_180d", "recent_120d", "holdout"))
    parser.add_argument("--metrics-json")
    parser.add_argument("--gates-json")
    parser.add_argument("--validation-report", help="Existing validation report JSON; metrics/gates are extracted without running research")
    parser.add_argument("--native-report", help="Contract-native report emitted by research_experiment.py")
    parser.add_argument("--protocol-report", help="Registered research_report_v2 required for new shadow admission; v1 is diagnostic-only")
    parser.add_argument("--component")
    parser.add_argument("--parameters-json")
    parser.add_argument("--required-context", action="append", default=[])
    parser.add_argument("--strict-blueprint", dest="strict_blueprint", action="store_true", default=True)
    parser.add_argument("--allow-incomplete-blueprint", dest="strict_blueprint", action="store_false", help="Audit-only migration mode; never use for a shadow bundle")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    strategy_parameters = (
        json.loads(Path(args.parameters_json).read_text(encoding="utf-8"))
        if args.parameters_json
        else {}
    )
    if not isinstance(strategy_parameters, dict):
        raise SystemExit("--parameters-json must contain a JSON object")
    if not strategy_parameters:
        raise SystemExit(
            "--parameters-json is required for a runnable shadow bundle; "
            "research metrics alone do not define entry/exit/risk policy"
        )
    profile = _cli_execution_profile(strategy_parameters, timeframe=args.timeframe,
        horizon_bars=args.horizon_bars, protocol_report_path=args.protocol_report)
    generic = profile.to_dict().get("schema_version") in {"registered_rule_execution_profile_v1", "registered_rule_execution_profile_v2"}
    if generic and args.native_report:
        raise SystemExit("registered rule releases require their governed --protocol-report, not a legacy --native-report")
    run, manifest = build_research_run(
        root=root,
        candidate_id=args.candidate_id,
        candidate_version=args.candidate_version,
        blueprint_path=args.blueprint,
        report_paths=args.report,
        ledger_paths=args.ledger,
        data_snapshot_id=args.data_snapshot_id,
        context_snapshot_id=args.context_snapshot_id,
        execution_profile=profile,
        parameters=strategy_parameters,
        strict_blueprint=args.strict_blueprint,
        protocol_report_path=args.protocol_report,
        scope=args.scope or ("registered" if generic else "full"),
    )
    native_report_payload = None
    if args.native_report:
        native_report_path = (root / Path(args.native_report)).resolve()
        if not native_report_path.is_relative_to(root) or not native_report_path.is_file():
            raise SystemExit("--native-report must point to a file inside --root")
        native_report_payload = load_json_object(native_report_path)
        if not isinstance(native_report_payload, dict):
            raise SystemExit("--native-report must be a JSON object")
        validation = build_native_report_validation(
            run,
            native_report_payload,
            execution_profile=profile,
            report_artifact_ref=describe_artifact(root, native_report_path, kind="research_report").to_dict(),
        )
    elif generic:
        if args.validation_report or args.metrics_json or args.gates_json:
            raise SystemExit("generic release metrics/gates come only from the verified --protocol-report")
        report = load_json_object(root / args.protocol_report)
        from research.execution.rule_release import runtime_safety
        safety = runtime_safety(strategy_parameters, profile.to_dict())
        validation = build_validation_snapshot(run, report["metrics"], report["checks"],
            contract_ok=manifest["research_governance"]["status"] == "REPORT_CONTRACT_PASS",
            safety_ok=safety["status"] == "PASS", source_artifact_hashes=[item.sha256 for item in run.artifacts if item.sha256])
    else:
        if args.validation_report:
            report = load_json_object(args.validation_report)
            metrics = report.get("metrics") or report.get("validation_metrics") or {}
            gates = report.get("gates") or report.get("validation_gates") or {}
        else:
            if not args.metrics_json or not args.gates_json:
                raise SystemExit("--metrics-json and --gates-json are required unless --validation-report or --native-report is supplied")
            metrics = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
            gates = json.loads(Path(args.gates_json).read_text(encoding="utf-8"))
        validation = build_validation_snapshot(
            run,
            metrics,
            gates,
            source_artifact_hashes=[item.sha256 for item in run.artifacts if item.sha256],
        )
    bundle = build_shadow_bundle(
        run,
        validation,
        root=root,
        execution_profile=profile,
        symbols=args.symbol,
        sleeve=args.sleeve,
        component=args.component,
        side=args.side,
        timeframe=args.timeframe,
        strategy_parameters=strategy_parameters,
        required_context=args.required_context,
    )
    print(json.dumps(write_run_outputs(root, run, manifest, validation, bundle), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
