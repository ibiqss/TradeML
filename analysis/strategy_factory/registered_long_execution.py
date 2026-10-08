"""Execution bridge for the explicitly versioned registered LONG adapter.

This bridge runs the shared Backtrader lifecycle from registered raw inputs,
binds the complete per-candle trace to the registered identity, and exposes a
trade ledger. It deliberately cannot return PASS: the supported legacy LONG
profile excludes cash-timed funding and portfolio-level risk.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping

from analysis.pipeline_contracts import StrategyIdentity
from analysis.strategy_factory.backtrader_reference_strategy import run_engine
from analysis.strategy_factory.decision_trace import (
    AVAILABILITY_BASIS,
    BoundDecisionTrace,
    _observed_availability_for_trace,
    bind_decision_trace,
    deserialize_decision_trace,
)
from analysis.strategy_factory.registered_long_input_adapter import (
    RegisteredLongInputs,
    prepare_registered_long_inputs,
)
from analysis.strategy_factory.registered_trial_inputs import RegisteredTrialInputs


LONG_REGISTERED_EXECUTION_VERSION = "long_69k_registered_raw_v1"
_EXECUTION_CONTRACT_KEYS = frozenset({
    "side",
    "delay",
    "horizon",
    "extensions",
    "loss_pause",
    "legacy_reservations",
    "exit_mode",
    "fee_bps_per_side",
    "slippage_bps_per_side",
    "funding_model",
})
_SUPPORTED_FUNDING_MODEL = "excluded_raw_diagnostic"
_RAW_CONTROL_FRAMES_SERIALIZER_PATH = "analysis/strategy_factory/registered_control_frames.py"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_IDENTITY_SOURCE_PATHS = {
    "signal": "research/strategies/long_core.py",
    "entry": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "suppression": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "exit": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "sizing": "analysis/strategy_factory/backtrader_reference_strategy.py",
    "risk": "analysis/strategy_factory/backtrader_reference_strategy.py",
}
# These first-party modules contribute to the raw-data LONG -> decision ->
# execution path. They are registered as code inputs so a trial cannot bind a
# candidate identity while silently executing a different local implementation.
_REQUIRED_RUNTIME_SOURCE_PATHS = frozenset({
    "research/__init__.py",
    "research/execution/__init__.py",
    "research/execution/registered_inputs.py",
    "research/execution/long_inputs.py",
    "research/execution/decision_trace.py",
    "research/features/__init__.py",
    "research/features/hourly.py",
    "research/features/context.py",
    "research/features/regimes.py",
    "research/strategies/__init__.py",
    "research/strategies/identities.py",
    "research/strategies/long_core.py",
    "research/validation/__init__.py",
    "research/validation/independent_signal.py",
    "research/validation/raw_reference.py",
    "research/validation/report_successor.py",
    "research/validation/correctness.py",
    "research/validation/walk_forward.py",
    "research/validation/monte_carlo.py",
    "research/validation/controls.py",
    "research/validation/portfolio.py",
    "research/validation/costs.py",
    "research/validation/economics.py",
    "research/validation/long_reference.py",
    "research/validation/long_independent_signal.py",
    "analysis/strategy_factory/registered_short_raw_reference.py",
    "analysis/__init__.py",
    "analysis/strategy_factory/__init__.py",
    "data/__init__.py",
    "data/historical_loader.py",
    "data/historical_schema.py",
    "data/candle_clock.py",
    "data/historical_snapshot_store.py",
    "analysis/pipeline_contracts.py",
    "analysis/strategy_factory/research_governance.py",
    "analysis/strategy_factory/registered_trial_runner.py",
    "analysis/strategy_factory/registered_trial_inputs.py",
    "analysis/strategy_factory/trial_receipts.py",
    "analysis/strategy_factory/registered_long_execution.py",
    "analysis/strategy_factory/registered_long_input_adapter.py",
    "analysis/strategy_factory/backtrader_reference_strategy.py",
    "analysis/strategy_factory/decision_trace.py",
    "analysis/strategy_factory/regime_contract.py",
})


class LongExecutionCapabilityRequired(ValueError):
    """A registered LONG profile needs an execution capability not implemented here."""


@dataclass(frozen=True)
class RegisteredLongExecution:
    """Execution artifacts and an explicit non-acceptance disposition."""

    prepared_inputs: RegisteredLongInputs
    engine_result: Mapping[str, Any]
    decision_trace: BoundDecisionTrace
    ledger_rows: tuple[Mapping[str, Any], ...]
    status: str
    reason: str
    cost_model: Mapping[str, Any]
    engine_frames_snapshot_base64: str | None = None


def _raw_control_frames_serializer(
    plan: Mapping[str, Any],
    *,
    inputs: RegisteredTrialInputs | None = None,
    root: str | Path | None = None,
):
    """Load the exact frame codec pinned by an optional raw-control contract."""
    replay = plan.get("raw_control_replay")
    if not isinstance(replay, Mapping):
        raise ValueError("registered LONG raw-control replay contract is malformed")
    pin = replay.get("frames_serializer_artifact")
    if (
        not isinstance(pin, Mapping)
        or set(pin) != {"path", "sha256"}
        or pin.get("path") != _RAW_CONTROL_FRAMES_SERIALIZER_PATH
        or not isinstance(pin.get("sha256"), str)
        or len(pin["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in pin["sha256"])
    ):
        raise ValueError("registered LONG raw-control frame serializer pin is missing or malformed")
    refs = plan.get("inputs")
    if not isinstance(refs, list):
        raise ValueError("registered LONG raw-control frame serializer input is missing")
    path_refs = [
        item for item in refs
        if isinstance(item, Mapping)
        and item.get("role") == "code"
        and item.get("path") == _RAW_CONTROL_FRAMES_SERIALIZER_PATH
    ]
    if len(path_refs) != 1 or path_refs[0].get("sha256") != pin["sha256"]:
        raise ValueError("registered LONG raw-control frame serializer pin is not uniquely registered")

    if inputs is not None:
        source_bytes = inputs.require(path_refs[0]).verified_bytes
    else:
        if root is None:
            raise ValueError("registered LONG raw-control serializer verification requires its input root")
        from analysis.strategy_factory import research_governance as gov

        _, source_bytes = gov._read_verified_bytes(
            Path(root), dict(pin), "registered LONG raw-control frame serializer"
        )
    if hashlib.sha256(source_bytes).hexdigest() != pin["sha256"]:
        raise ValueError("registered LONG raw-control frame serializer bytes differ from the plan pin")

    module = importlib.import_module("analysis.strategy_factory.registered_control_frames")
    expected_path = (_REPOSITORY_ROOT / _RAW_CONTROL_FRAMES_SERIALIZER_PATH).resolve(strict=True)
    try:
        loaded_path = Path(module.__file__).resolve(strict=True)
        loaded_bytes = loaded_path.read_bytes()
    except (AttributeError, OSError) as exc:
        raise ValueError("registered LONG raw-control serializer was not loaded from staged code") from exc
    if loaded_path != expected_path or loaded_bytes != source_bytes:
        raise ValueError("registered LONG raw-control serializer is not the staged pinned code input")
    return module


def _serialize_raw_control_frames(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    frames: Mapping[str, Any],
    expected_engine_input_hash: str,
    *,
    codec: Any = None,
) -> str | None:
    if "raw_control_replay" not in plan:
        return None
    if codec is None:
        codec = _raw_control_frames_serializer(plan, inputs=inputs)
    serialized = codec.serialize_engine_frames(frames)
    roundtrip = codec.deserialize_engine_frames(serialized)
    if codec.hash_engine_inputs(roundtrip) != expected_engine_input_hash:
        raise ValueError("registered LONG raw-control frame roundtrip hash differs from decision trace")
    return base64.b64encode(serialized).decode("ascii")


def _validate_raw_control_snapshot(
    root: str | Path,
    plan: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    execution: Mapping[str, Any],
    trace: BoundDecisionTrace,
) -> None:
    reference = artifacts.get("engine_frames_snapshot")
    if (
        not isinstance(reference, Mapping)
        or set(reference) != {"path", "sha256"}
        or execution.get("engine_frames_snapshot_artifact") != reference
    ):
        raise ValueError("registered LONG execution does not bind its exact engine frame snapshot artifact")
    codec = _raw_control_frames_serializer(plan, root=root)
    from analysis.strategy_factory import research_governance as gov

    _, snapshot_bytes = gov._read_verified_bytes(
        Path(root), dict(reference), "registered LONG engine frame snapshot"
    )
    frames = codec.deserialize_engine_frames(snapshot_bytes)
    if codec.hash_engine_inputs(frames) != execution.get("engine_input_hash"):
        raise ValueError("registered LONG engine frame snapshot hash differs from execution")
    trace_mask = {
        (row.record.symbol, row.record.bar_open): row.setup
        for row in trace.rows
    }
    frame_mask = {
        (symbol, stamp.isoformat()): bool(value)
        for symbol, frame in frames.items()
        for stamp, value in zip(frame.index, frame["setup"], strict=True)
    }
    if frame_mask != trace_mask:
        raise ValueError("registered LONG engine frame setup mask disagrees with decision trace")


def _validate_diagnostic_train_observations(result: Mapping[str, Any]) -> None:
    """Allow a separately governance-verified train-only score without acceptance."""
    score = result.get("train_score")
    reference = result.get("train_observations_artifact")
    if score is None and reference is None:
        return
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
        or not isinstance(reference, Mapping)
        or set(reference) != {"path", "sha256"}
        or not isinstance(reference.get("path"), str)
        or not reference["path"]
        or not isinstance(reference.get("sha256"), str)
        or len(reference["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in reference["sha256"])
        or result.get("score_window") != "train_only"
    ):
        raise ValueError("registered LONG diagnostic score requires a bound train-only observation artifact")


def _execution_contract(plan: Mapping[str, Any], trial_spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    parameters = trial_spec.get("parameters")
    if not isinstance(parameters, Mapping):
        raise ValueError("registered LONG trial parameters must be an object")
    contract = parameters.get("execution_contract")
    if not isinstance(contract, Mapping) or set(contract) != _EXECUTION_CONTRACT_KEYS:
        raise ValueError("registered LONG trial requires the exact execution_contract fields")
    value = dict(contract)
    fixed = {
        "side": "LONG",
        "delay": 4,
        "horizon": 48,
        "loss_pause": True,
        "legacy_reservations": False,
        "exit_mode": "next_open",
        "funding_model": _SUPPORTED_FUNDING_MODEL,
    }
    for name, expected in fixed.items():
        if value.get(name) != expected or type(value.get(name)) is not type(expected):
            raise LongExecutionCapabilityRequired(
                f"registered LONG execution contract does not support {name}={value.get(name)!r}"
            )
    for name in ("fee_bps_per_side", "slippage_bps_per_side"):
        number = value.get(name)
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
            raise ValueError(f"registered LONG {name} must be a finite nonnegative number")
    extensions = value.get("extensions")
    if not isinstance(extensions, Mapping):
        raise ValueError("registered LONG extensions must be an explicit symbol mapping")
    if set(extensions) != {"BTC", "ETH", "SOL"}:
        raise ValueError("registered LONG extensions must cover exactly BTC/ETH/SOL")
    for symbol, rule in extensions.items():
        if rule is None:
            continue
        if not isinstance(rule, Mapping):
            raise ValueError(f"registered LONG extension rule for {symbol} must be an object or null")
        conditions = rule.get("conditions")
        if not isinstance(conditions, (list, tuple)):
            raise ValueError(f"registered LONG extension conditions for {symbol} must be a list")
        for condition in conditions:
            if not isinstance(condition, Mapping):
                raise ValueError(f"registered LONG extension condition for {symbol} must be an object")
            feature = condition.get("feature")
            operator = condition.get("operator")
            threshold = condition.get("threshold")
            if feature in {"oi6", "shock"} and operator in {"ge", "le"}:
                if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
                    raise ValueError(f"registered LONG extension threshold for {symbol} must be finite")
                # prepare_long uses numeric zero only as a Backtrader-safe
                # sentinel for unavailable derived context. Such a sentinel
                # must never satisfy an extension rule.
                zero_satisfies = 0.0 >= float(threshold) if operator == "ge" else 0.0 <= float(threshold)
                if zero_satisfies:
                    raise LongExecutionCapabilityRequired(
                        f"registered LONG extension for {symbol} can pass on unavailable {feature} context"
                    )
    engine_config = {
        "side": value["side"],
        "delay": value["delay"],
        "horizon": value["horizon"],
        "extensions": dict(extensions),
        "loss_pause": value["loss_pause"],
        "legacy_reservations": value["legacy_reservations"],
        "exit_mode": value["exit_mode"],
        # Backtrader's current raw engine models one aggregate round-trip cost.
        # Explicit side rates are translated, not mislabeled as fills.
        "cost_bps": 2.0 * (float(value["fee_bps_per_side"]) + float(value["slippage_bps_per_side"])),
    }
    return value, engine_config


def _verify_executable_source_bindings(
    plan: Mapping[str, Any], inputs: RegisteredTrialInputs
) -> None:
    """Bind candidate roles and the executed first-party code closure to hashes."""

    from analysis.pipeline_contracts import validate_strategy_definition_binding
    validate_strategy_definition_binding(plan)
    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    source_artifacts = plan.get("executable_source_artifacts")
    refs = plan.get("inputs")
    if not isinstance(source_artifacts, Mapping) or not isinstance(refs, list):
        raise ValueError("registered LONG executable source artifacts and inputs are required")
    if set(source_artifacts) != set(identity.executable_sources):
        raise ValueError("registered LONG executable source roles differ from StrategyIdentity")

    expected_hash_by_path: dict[str, str] = {}
    for role, expected_path in _IDENTITY_SOURCE_PATHS.items():
        source_ref = source_artifacts.get(role)
        if not isinstance(source_ref, Mapping) or set(source_ref) != {"path", "sha256"}:
            raise ValueError(f"registered LONG executable source reference is missing or malformed: {role}")
        if source_ref.get("path") != expected_path:
            raise ValueError(f"registered LONG {role} source path does not match the static adapter")
        if source_ref.get("sha256") != identity.executable_sources[role]:
            raise ValueError(f"registered LONG {role} source hash differs from StrategyIdentity")
        expected_hash_by_path[expected_path] = identity.executable_sources[role]

    for relative in _REQUIRED_RUNTIME_SOURCE_PATHS:
        source_path = (_REPOSITORY_ROOT / Path(relative)).resolve(strict=True)
        try:
            source_path.relative_to(_REPOSITORY_ROOT)
        except ValueError as exc:
            raise ValueError("registered LONG runtime source escaped the repository root") from exc
        current_bytes = source_path.read_bytes()
        current_hash = hashlib.sha256(current_bytes).hexdigest()
        expected_hash = expected_hash_by_path.get(relative, current_hash)
        matches = [
            ref for ref in refs
            if isinstance(ref, Mapping)
            and ref.get("role") == "code"
            and ref.get("path") == relative
            and ref.get("sha256") == expected_hash
        ]
        if len(matches) != 1:
            raise ValueError(f"registered LONG runtime source is not uniquely registered: {relative}")
        captured = inputs.require(matches[0]).verified_bytes
        captured_hash = hashlib.sha256(captured).hexdigest()
        if captured_hash != expected_hash or captured != current_bytes:
            raise ValueError(f"registered LONG runtime source drifted from its registered hash: {relative}")

    for relative, expected_hash in expected_hash_by_path.items():
        current_bytes = (_REPOSITORY_ROOT / Path(relative)).read_bytes()
        if hashlib.sha256(current_bytes).hexdigest() != expected_hash:
            raise ValueError(f"registered LONG StrategyIdentity source drifted: {relative}")


def _verify_trial_claim(
    plan: Mapping[str, Any],
    trial_spec: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> StrategyIdentity:
    """Shared claim authentication for the native and fixed-rule forward paths."""

    if plan.get("candidate_version") != LONG_REGISTERED_EXECUTION_VERSION:
        raise ValueError("registered LONG execution version is not supported")
    if not isinstance(receipt, Mapping):
        raise ValueError("registered LONG durable receipt is required")
    trial_id = trial_spec.get("trial_id")
    if not isinstance(trial_id, str) or receipt.get("trial_id") != trial_id:
        raise ValueError("registered LONG trial spec and receipt identity disagree")
    seed = trial_spec.get("seed")
    parameters = trial_spec.get("parameters")
    if isinstance(seed, bool) or not isinstance(seed, int) or not isinstance(parameters, Mapping):
        raise ValueError("registered LONG trial spec is malformed")
    from analysis.strategy_factory import research_governance as gov

    expected_parameter_hash = gov.digest({"parameters": parameters, "seed": seed})
    if trial_spec.get("trial_config_hash") != expected_parameter_hash or receipt.get("parameter_hash") != expected_parameter_hash:
        raise ValueError("registered LONG durable receipt is not bound to its trial configuration")
    all_specs = gov._trial_specs_by_id(dict(plan))
    if all_specs is None or all_specs.get(trial_id) != dict(trial_spec):
        raise ValueError("registered LONG trial spec is not in the immutable plan roster")

    identity_payload = plan.get("strategy_identity")
    if not isinstance(identity_payload, Mapping):
        raise ValueError("registered LONG strategy identity is missing")
    identity = StrategyIdentity.from_dict(identity_payload)
    if (
        identity.candidate_id != plan.get("candidate_id")
        or identity.candidate_version != plan.get("candidate_version")
        or receipt.get("strategy_identity_hash") != identity.identity_hash
    ):
        raise ValueError("registered LONG identity does not match the candidate or receipt")
    return identity


def execute_registered_long_trial(
    plan: Mapping[str, Any],
    trial_spec: Mapping[str, Any],
    receipt: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
) -> RegisteredLongExecution:
    """Run a durably claimed, source-pinned LONG trial; never grant acceptance."""
    from analysis.strategy_factory import research_governance as gov

    identity = _verify_trial_claim(plan, trial_spec, receipt)

    _verify_executable_source_bindings(plan, inputs)
    frame_codec = (
        _raw_control_frames_serializer(plan, inputs=inputs)
        if "raw_control_replay" in plan
        else None
    )

    parameters_value, engine_config = _execution_contract(plan, trial_spec)
    prepared = prepare_registered_long_inputs(plan, inputs)
    engine_result = run_engine(prepared.engine_frames, **engine_config)
    observed_available_at = _observed_availability_for_trace(
        prepared.engine_frames,
        prepared.observed_available_at,
        unknown_ohlcv_availability=plan.get("input_time_policy", {}).get(
            "unknown_ohlcv_availability", "require_observed"
        ),
    )
    trace = bind_decision_trace(
        engine_result,
        prepared.engine_frames,
        identity,
        observed_available_at=observed_available_at,
    )
    engine_frames_snapshot_base64 = _serialize_raw_control_frames(
        plan,
        inputs,
        prepared.engine_frames,
        trace.engine_input_hash,
        codec=frame_codec,
    )

    fee_total = 2.0 * float(parameters_value["fee_bps_per_side"])
    slippage_total = 2.0 * float(parameters_value["slippage_bps_per_side"])
    ledger_rows: list[dict[str, Any]] = []
    for raw in engine_result["trades"]:
        row = dict(raw)
        row["fee_bps"] = fee_total
        row["slippage_bps"] = slippage_total
        # Funding is explicitly not modeled. Do not encode a fictitious zero
        # funding observation into train-selection evidence.
        row["funding_status"] = "NOT_MODELED"
        # Preserve the engine's original floating-point operation order; the
        # validator compares decomposed fees/slippage with a numeric tolerance.
        row["net_return_bps"] = float(raw["net_return_bps"])
        row["trade_id"] = gov.digest({
            "candidate_id": identity.candidate_id,
            "strategy_identity_hash": identity.identity_hash,
            "symbol": row.get("symbol"),
            "side": row.get("side"),
            "signal_time": row.get("signal_time"),
            "entry_time": row.get("entry_time"),
            "exit_time": row.get("exit_time"),
        })
        ledger_rows.append(row)

    return RegisteredLongExecution(
        prepared_inputs=prepared,
        engine_result=engine_result,
        decision_trace=trace,
        ledger_rows=tuple(ledger_rows),
        status="RESEARCH_MORE",
        reason=(
            "raw LONG execution and complete structural decision trace were produced; "
            "cash-timed funding, portfolio risk, independent signal, and scientific gates remain unresolved"
        ),
        engine_frames_snapshot_base64=engine_frames_snapshot_base64,
        cost_model={
            "fee_bps_per_side": float(parameters_value["fee_bps_per_side"]),
            "slippage_bps_per_side": float(parameters_value["slippage_bps_per_side"]),
            "funding_model": parameters_value["funding_model"],
            "funding_status": "NOT_MODELED",
        },
    )


def execute_registered_long_trial_isolated(
    plan: Mapping[str, Any],
    trial_spec: Mapping[str, Any],
    receipt: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    *,
    project_root: str | Path,
) -> Mapping[str, Any]:
    """Run the candidate in a fresh interpreter importing captured code bytes.

    Parent imports may outlive source edits. The registered code inputs are
    therefore staged into a private source tree and the trial runs in a new
    interpreter whose project packages resolve only from that tree. Market
    inputs stay in the original root and are read by the child after claim.
    """

    _verify_executable_source_bindings(plan, inputs)
    root = Path(project_root).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="tradebotu-long-trial-") as temporary:
        source_root = Path(temporary).resolve(strict=True)
        for reference in plan["inputs"]:
            if reference.get("role") != "code":
                continue
            entry = inputs.require(reference)
            relative = str(reference.get("path", "")).replace("\\", "/")
            parts = relative.split("/")
            if not relative or relative.startswith("/") or any(part in {"", ".", ".."} for part in parts):
                raise ValueError("registered LONG code input path is not a safe relative path")
            target = source_root.joinpath(*parts)
            resolved_target = target.resolve()
            try:
                resolved_target.relative_to(source_root)
            except ValueError as exc:
                raise ValueError("registered LONG code input escaped its isolated source tree") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(entry.verified_bytes)

        request_path = source_root / "trial_request.json"
        output_path = source_root / "trial_output.json"
        request_path.write_text(
            json.dumps(
                {
                    "project_root": str(root),
                    "plan": plan,
                    "trial_spec": trial_spec,
                    "receipt": receipt,
                    "output_path": str(output_path),
                },
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        child = r'''import importlib.machinery, json, os, sys, types
from pathlib import Path
source_root = Path(sys.argv[1]).resolve(strict=True)
project_root = Path(sys.argv[2]).resolve(strict=True)
sys.path.insert(0, str(source_root))
filtered = []
for item in sys.path[1:]:
    if not item:
        continue
    try:
        if Path(item).resolve() == project_root:
            continue
    except OSError:
        pass
    filtered.append(item)
sys.path[:] = [str(source_root), *filtered]
os.chdir(source_root)
def package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    module.__spec__.submodule_search_locations = [str(path)]
    sys.modules[name] = module
package("analysis", source_root / "analysis")
package("analysis.strategy_factory", source_root / "analysis" / "strategy_factory")
package("data", source_root / "data")
request = json.loads((source_root / "trial_request.json").read_text(encoding="utf-8"))
try:
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
    from analysis.strategy_factory.registered_long_execution import (
        LongExecutionCapabilityRequired,
        execute_registered_long_trial,
    )
    plan = request["plan"]
    gov.validate_plan(plan, Path(request["project_root"]))
    inputs = verify_registered_inputs(Path(request["project_root"]), plan["inputs"])
    executed = execute_registered_long_trial(plan, request["trial_spec"], request["receipt"], inputs)
    payload = {
        "status": executed.status,
        "reason": executed.reason,
        "decision_trace": executed.decision_trace.to_dict(),
        "engine_result": executed.engine_result,
        "ledger_rows": list(executed.ledger_rows),
        "point_in_time_status": executed.prepared_inputs.point_in_time_status,
        "context_point_in_time": executed.prepared_inputs.context_point_in_time,
        "cost_model": executed.cost_model,
    }
    if executed.engine_frames_snapshot_base64 is not None:
        payload["engine_frames_snapshot_base64"] = executed.engine_frames_snapshot_base64
except Exception as exc:
    status = "CAPABILITY_REQUIRED" if type(exc).__name__ == "LongExecutionCapabilityRequired" else "ERROR"
    payload = {"status": status, "reason": f"{type(exc).__name__}: {exc}"}
def json_default(value):
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    raise TypeError(f"unsupported JSON value {type(value).__name__}")
Path(request["output_path"]).write_text(
    json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, default=json_default),
    encoding="utf-8",
)
'''
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(source_root)
        environment["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
        completed = subprocess.run(
            [sys.executable, "-c", child, str(source_root), str(root)],
            cwd=source_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not output_path.is_file():
            detail = (completed.stderr or completed.stdout or "isolated LONG worker exited without a result")[-4000:]
            raise RuntimeError(f"isolated registered LONG worker failed: {detail}")
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("isolated registered LONG worker returned malformed output") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("isolated registered LONG worker output must be an object")
        if payload.get("status") == "CAPABILITY_REQUIRED":
            raise LongExecutionCapabilityRequired(payload.get("reason", "LONG capability required"))
        if payload.get("status") == "ERROR":
            raise RuntimeError(payload.get("reason", "isolated LONG worker error"))
        if payload.get("status") != "RESEARCH_MORE":
            raise RuntimeError("isolated registered LONG worker returned an unsupported status")
        return payload


def validate_registered_long_execution_artifacts(
    root: str | Path,
    result: Mapping[str, Any],
    receipt: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> None:
    """Recompute bindings and ledger arithmetic for a persisted LONG trial."""

    from analysis.strategy_factory import research_governance as gov

    artifacts = result.get("execution_artifacts")
    expected_artifact_keys = {"execution", "decision_trace", "ledger"}
    if "raw_control_replay" in plan:
        expected_artifact_keys.add("engine_frames_snapshot")
    if not isinstance(artifacts, Mapping) or set(artifacts) != expected_artifact_keys:
        raise ValueError("registered LONG result is missing its execution evidence artifacts")
    execution = gov._read_verified_json(root, artifacts["execution"])
    trace_payload = gov._read_verified_json(root, artifacts["decision_trace"])
    ledger = gov._read_verified_json(root, artifacts["ledger"])
    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    trial_specs = gov._trial_specs_by_id(dict(plan))
    spec = trial_specs.get(receipt["trial_id"]) if trial_specs is not None else None
    if spec is None:
        raise ValueError("registered LONG trial spec is missing during artifact validation")
    identity_fields = {
        "experiment_id": plan["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": identity.candidate_id,
        "candidate_version": identity.candidate_version,
        "strategy_identity_hash": identity.identity_hash,
    }
    if result.get("status") != "RESEARCH_MORE":
        raise ValueError("registered LONG execution artifact cannot imply PASS or quality acceptance")
    _validate_diagnostic_train_observations(result)
    if (
        execution.get("artifact_kind") != "registered_long_execution"
        or execution.get("schema_version") != LONG_REGISTERED_EXECUTION_VERSION
        or any(execution.get(key) != value for key, value in identity_fields.items())
    ):
        raise ValueError("registered LONG execution artifact identity/schema mismatch")
    if execution.get("execution_hash") != gov.digest(
        {key: value for key, value in execution.items() if key != "execution_hash"}
    ):
        raise ValueError("registered LONG execution artifact hash mismatch")
    if execution.get("execution_contract") != spec["parameters"].get("execution_contract"):
        raise ValueError("registered LONG execution contract differs from its registered trial")
    expected_inputs = sorted(
        ({"path": item["path"], "sha256": item["sha256"]} for item in plan["inputs"]),
        key=lambda item: (item["path"], item["sha256"]),
    )
    if execution.get("input_artifacts") != expected_inputs:
        raise ValueError("registered LONG execution inputs differ from the immutable plan")
    if execution.get("decision_trace_artifact") != artifacts["decision_trace"] or execution.get("ledger_artifact") != artifacts["ledger"]:
        raise ValueError("registered LONG execution does not bind its exact trace and ledger artifacts")
    if execution.get("point_in_time_status") != "NOT_VALIDATED":
        raise ValueError("registered LONG run overstates point-in-time availability")

    trace = deserialize_decision_trace(
        trace_payload,
        expected_strategy_identity_hash=identity.identity_hash,
        expected_engine_input_hash=execution.get("engine_input_hash"),
    )
    if execution.get("availability_basis") != trace.availability_basis:
        raise ValueError("registered LONG execution availability basis differs from its decision trace")
    if "raw_control_replay" in plan:
        _validate_raw_control_snapshot(root, plan, artifacts, execution, trace)
    if trace.trace_hash != execution.get("decision_trace_hash") or len(trace.rows) != execution.get("decision_count"):
        raise ValueError("registered LONG decision trace hash/count mismatch")
    import pandas as pd

    start = pd.Timestamp(plan["scope"]["start"])
    end = pd.Timestamp(plan["scope"]["end"])
    if start.tzinfo is None or end.tzinfo is None or start.utcoffset().total_seconds() != 0 or end.utcoffset().total_seconds() != 0:
        raise ValueError("registered LONG scope is not expressed in UTC")
    clock = pd.date_range(start, end, freq="1h", inclusive="left")
    expected_keys = {(symbol, stamp.isoformat()) for symbol in plan["scope"]["symbols"] for stamp in clock}
    trace_keys = {(row.record.symbol, row.record.bar_open) for row in trace.rows}
    if trace_keys != expected_keys:
        raise ValueError("registered LONG decision trace does not cover every registered candle")
    if set(execution.get("context_point_in_time", {})) != set(plan["scope"]["symbols"]):
        raise ValueError("registered LONG context availability map does not cover scope symbols")

    engine_decisions = execution.get("engine_decisions")
    if not isinstance(engine_decisions, list) or len(engine_decisions) != len(trace.rows):
        raise ValueError("registered LONG engine decision list is malformed")
    expected_decisions = {
        (row.record.symbol, row.record.bar_open): {
            "symbol": row.record.symbol,
            "bar_open": row.record.bar_open,
            "bar_close": row.record.bar_close,
            "decision_at": row.record.decision_at,
            "decision": row.record.decision,
            "reason": row.record.reason,
            "setup": row.setup,
            # Backtrader decisions remain bar-close-assumed internally; the
            # decision trace separately records observed source receipt clocks.
            "availability_basis": AVAILABILITY_BASIS,
        }
        for row in trace.rows
    }
    actual_decisions = {}
    for row in engine_decisions:
        if not isinstance(row, dict):
            raise ValueError("registered LONG engine decision row is malformed")
        key = (row.get("symbol"), row.get("bar_open"))
        if key in actual_decisions:
            raise ValueError("registered LONG engine decision list contains duplicates")
        actual_decisions[key] = row
    if actual_decisions != expected_decisions:
        raise ValueError("registered LONG engine decisions disagree with the bound trace")

    if (
        not isinstance(ledger, dict)
        or ledger.get("artifact_kind") != "registered_long_trade_ledger"
        or ledger.get("schema_version") != "registered_long_trade_ledger_v1"
        or any(ledger.get(key) != value for key, value in identity_fields.items())
    ):
        raise ValueError("registered LONG trade ledger identity/schema mismatch")
    rows = ledger.get("rows")
    engine_trades = execution.get("engine_trades")
    if not isinstance(rows, list) or not isinstance(engine_trades, list) or len(rows) != len(engine_trades):
        raise ValueError("registered LONG trade ledger row count mismatch")
    if ledger.get("ledger_hash") != gov.digest({key: value for key, value in ledger.items() if key != "ledger_hash"}):
        raise ValueError("registered LONG ledger hash mismatch")
    if execution.get("trade_count") != len(rows):
        raise ValueError("registered LONG execution trade count mismatch")
    contract = spec["parameters"]["execution_contract"]
    expected_fee = 2.0 * float(contract["fee_bps_per_side"])
    expected_slippage = 2.0 * float(contract["slippage_bps_per_side"])
    trade_ids: set[str] = set()
    for engine_trade, row in zip(engine_trades, rows, strict=True):
        if not isinstance(engine_trade, dict) or not isinstance(row, dict):
            raise ValueError("registered LONG ledger contains a malformed trade")
        if any(row.get(key) != value for key, value in engine_trade.items()):
            raise ValueError("registered LONG ledger trade differs from engine output")
        expected_trade_id = gov.digest({
            "candidate_id": identity.candidate_id,
            "strategy_identity_hash": identity.identity_hash,
            "symbol": row.get("symbol"),
            "side": row.get("side"),
            "signal_time": row.get("signal_time"),
            "entry_time": row.get("entry_time"),
            "exit_time": row.get("exit_time"),
        })
        trade_id = row.get("trade_id")
        if not isinstance(trade_id, str) or trade_id != expected_trade_id or trade_id in trade_ids:
            raise ValueError("registered LONG trade identity is missing or duplicated")
        trade_ids.add(trade_id)
        gross, fee, slippage, net = (row.get(key) for key in ("gross_return_bps", "fee_bps", "slippage_bps", "net_return_bps"))
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in (gross, fee, slippage, net)):
            raise ValueError("registered LONG trade contains non-finite cost or return values")
        entry_price, exit_price = row.get("entry_price"), row.get("exit_price")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            for value in (entry_price, exit_price)
        ):
            raise ValueError("registered LONG trade requires finite positive entry and exit fill prices")
        try:
            entry_price, exit_price = float(entry_price), float(exit_price)
        except OverflowError as exc:
            raise ValueError("registered LONG trade requires finite positive entry and exit fill prices") from exc
        if any(not math.isfinite(value) or value <= 0.0 for value in (entry_price, exit_price)):
            raise ValueError("registered LONG trade requires finite positive entry and exit fill prices")
        expected_gross = (exit_price / entry_price - 1.0) * 10000.0
        if not math.isfinite(expected_gross) or not math.isclose(
            float(gross), expected_gross, rel_tol=0.0, abs_tol=1e-8
        ):
            raise ValueError("registered LONG trade gross return does not match fill prices")
        raw_cost = row.get("cost_bps")
        if (fee != expected_fee or slippage != expected_slippage
                or isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float))
                or not math.isclose(float(raw_cost), expected_fee + expected_slippage, rel_tol=0.0, abs_tol=1e-12)
                or row.get("funding_status") != "NOT_MODELED"):
            raise ValueError("registered LONG trade cost/funding basis differs from its contract")
        if not math.isclose(float(net), float(gross) - expected_fee - expected_slippage, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("registered LONG trade net arithmetic mismatch")


__all__ = [
    "LONG_REGISTERED_EXECUTION_VERSION",
    "RegisteredLongExecution",
    "execute_registered_long_trial",
    "execute_registered_long_trial_isolated",
    "validate_registered_long_execution_artifacts",
]
