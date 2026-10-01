"""Build a registered calendar-block Monte Carlo path payload.

This payload generation is not scientific validation. It only resamples
already-produced MTM returns and records enough provenance for governance to
reproduce the sampling sequence.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import posixpath
import random
import re
from pathlib import Path
from typing import Any, Mapping


_BAR_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}
_RETURN_TIME_KEYS = (
    "signal_available_at",
    "signal_time",
    "decision_time",
    "test_time",
    "event_time",
    "timestamp",
    "time",
    "entry_time",
)
_EVENT_ID_KEYS = ("trade_id", "event_id", "signal_id", "id")


def _timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _iso_utc(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _number(value: Any, label: str) -> float:
    if type(value) not in {int, float}:
        raise ValueError(f"{label} must be a finite number")
    try:
        numeric = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be a finite number")
    return numeric


def _plan_window(
    plan: Mapping[str, Any],
) -> tuple[int, int, int, int, str, datetime, datetime, int]:
    seed = plan.get("seed")
    if type(seed) is not int:
        raise ValueError("registered plan requires an integer seed")

    execution = plan.get("execution")
    if not isinstance(execution, Mapping):
        raise ValueError("registered plan requires execution parameters")
    runs = execution.get("monte_carlo_runs")
    block_length = execution.get("monte_carlo_block_length_bars")
    path_length = execution.get("monte_carlo_path_length_bars")
    if type(runs) is not int or runs <= 0:
        raise ValueError("registered plan requires positive monte_carlo_runs")
    if type(block_length) is not int or block_length <= 0:
        raise ValueError("registered plan requires positive monte_carlo_block_length_bars")
    if type(path_length) is not int or path_length <= 0:
        raise ValueError("registered plan requires positive monte_carlo_path_length_bars")

    scope = plan.get("scope")
    split = plan.get("split")
    if not isinstance(scope, Mapping) or not isinstance(split, Mapping):
        raise ValueError("registered plan requires scope and split windows")
    scope_start = _timestamp(scope.get("start"), "registered scope start")
    scope_end = _timestamp(scope.get("end"), "registered scope end")
    evaluation_start = _timestamp(split.get("evaluation_start"), "registered evaluation start")
    holdout_start = _timestamp(split.get("holdout_start"), "registered holdout start")
    if not scope_start < scope_end:
        raise ValueError("registered scope must have positive duration")

    window_id = execution.get("monte_carlo_source_window_id", "full_scope")
    if not isinstance(window_id, str):
        raise ValueError("registered plan has an invalid monte_carlo source window")
    windows = {
        "full_scope": (scope_start, scope_end),
        "evaluation": (evaluation_start, scope_end),
        "holdout": (holdout_start, scope_end),
        "recent_120d": (
            max(scope_start, scope_end - timedelta(days=120), evaluation_start),
            scope_end,
        ),
    }
    if window_id not in windows:
        raise ValueError("registered plan requires a named Monte Carlo source window")
    window_start, window_end = windows[window_id]
    if not window_start < window_end:
        raise ValueError("registered Monte Carlo source window must have positive duration")

    timeframe = scope.get("timeframe")
    if not isinstance(timeframe, str):
        raise ValueError("registered plan requires a supported timeframe")
    bar_seconds = _BAR_SECONDS.get(timeframe)
    if bar_seconds is None:
        raise ValueError("registered plan requires a supported timeframe")
    return seed, runs, block_length, path_length, window_id, window_start, window_end, bar_seconds


def _artifact_ref(value: Any, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a hashed artifact reference")
    path = value.get("path")
    sha256 = value.get("sha256")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"{label} requires a non-empty artifact path")
    if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError(f"{label} requires a lowercase SHA-256 digest")
    return {"path": path, "sha256": sha256}


def _row_timestamp(row: Mapping[str, Any], index: int) -> datetime:
    for key in _RETURN_TIME_KEYS:
        if key in row and row[key] not in (None, ""):
            value = row[key]
            if isinstance(value, str):
                return _timestamp(value, f"source return row {index} timestamp")
            if isinstance(value, datetime):
                parsed = value
            elif hasattr(value, "to_pydatetime"):
                parsed = value.to_pydatetime()
            else:
                raise ValueError(f"source return row {index} timestamp must be ISO-8601")
            if not isinstance(parsed, datetime) or parsed.tzinfo is None:
                raise ValueError(f"source return row {index} timestamp must include a timezone")
            return parsed.astimezone(timezone.utc)
    raise ValueError(f"source return row {index} requires a timestamp")


def build_registered_monte_carlo_payload(
    source_points: list[Mapping[str, Any]],
    source_return_rows: list[Mapping[str, Any]],
    *,
    registered_plan: Mapping[str, Any],
    source_returns_artifact: Mapping[str, Any],
    source_ledger_artifact: Mapping[str, Any],
    source_mtm_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Resample existing MTM return rows under the parameters in a registered plan.

    The function does not calculate or infer portfolio returns, fills, funding,
    prices, or marks. It validates the complete registered-scope MTM timeline
    and return rows, then slices the preregistered source window and produces
    replayable sampled indices and synthetic equity paths.
    """

    if not isinstance(registered_plan, Mapping):
        raise ValueError("a preregistered plan is required")
    (
        seed,
        runs,
        block_length,
        path_length,
        window_id,
        expected_start,
        expected_end,
        bar_seconds,
    ) = _plan_window(registered_plan)
    full_scope = registered_plan.get("scope")
    if not isinstance(full_scope, Mapping):
        raise ValueError("registered plan requires a full portfolio scope")
    full_scope_start = _timestamp(full_scope.get("start"), "registered full scope start")
    full_scope_end = _timestamp(full_scope.get("end"), "registered full scope end")

    source_returns_ref = _artifact_ref(source_returns_artifact, "source returns artifact")
    source_ledger_ref = _artifact_ref(source_ledger_artifact, "source ledger artifact")
    source_mtm_ref = _artifact_ref(source_mtm_artifact, "source MTM artifact")
    source_paths = {
        posixpath.normpath(ref["path"].replace("\\", "/")).casefold()
        for ref in (source_returns_ref, source_ledger_ref, source_mtm_ref)
    }
    if len(source_paths) != 3:
        raise ValueError("source returns, ledger, and MTM artifacts must be distinct")

    if not isinstance(source_points, list) or not source_points:
        raise ValueError("non-empty MTM source points are required")
    if not isinstance(source_return_rows, list) or not source_return_rows:
        raise ValueError("non-empty source return rows are required")
    if len(source_points) != len(source_return_rows) + 1:
        raise ValueError("full-scope MTM timeline must contain one point per return plus its origin")

    mtm_times: list[datetime] = []
    mtm_equities: list[float] = []
    for index, point in enumerate(source_points):
        if not isinstance(point, Mapping):
            raise ValueError(f"MTM source point {index} must be an object")
        stamp = point.get("time", point.get("timestamp"))
        mtm_times.append(_timestamp(stamp, f"MTM source point {index} timestamp"))
        mtm_equities.append(_number(point.get("equity", point.get("equity_bps")), f"MTM source point {index} equity"))
        if index and mtm_times[index] <= mtm_times[index - 1]:
            raise ValueError("MTM source timestamps must be strictly increasing")
        if index and (mtm_times[index] - mtm_times[index - 1]).total_seconds() != bar_seconds:
            raise ValueError("MTM source timeline does not have the registered bar cadence")

    if mtm_times[0] != full_scope_start or mtm_times[-1] != full_scope_end:
        raise ValueError("MTM source timeline does not cover the full registered portfolio scope")
    if expected_start not in mtm_times or expected_end not in mtm_times:
        raise ValueError("registered Monte Carlo window is not aligned to the full MTM bar grid")
    initial_equity = mtm_equities[0]
    if initial_equity <= 0.0:
        raise ValueError("MTM source must start from positive portfolio equity")

    source_values: list[float] = []
    source_times: list[datetime] = []
    for index, row in enumerate(source_return_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"source return row {index} must be an object")
        if any(key in row for key in _EVENT_ID_KEYS):
            raise ValueError("source return rows cannot be closed-trade rows")
        if "mtm_return_bps" not in row:
            raise ValueError(f"source return row {index} requires mtm_return_bps")
        current_time = _row_timestamp(row, index)
        if source_times and current_time <= source_times[-1]:
            raise ValueError("source return timestamps must be strictly increasing")
        if current_time != mtm_times[index]:
            raise ValueError("source return timestamp disagrees with the MTM source timeline")
        value = _number(row["mtm_return_bps"], f"source return row {index} mtm_return_bps")
        mtm_delta_bps = (mtm_equities[index + 1] - mtm_equities[index]) / initial_equity * 10_000.0
        if not math.isclose(value, mtm_delta_bps, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("source return disagrees with the MTM source timeline")
        source_times.append(current_time)
        source_values.append(value)

    if len(source_times) > 1 and any(
        (current - previous).total_seconds() != bar_seconds
        for previous, current in zip(source_times, source_times[1:])
    ):
        raise ValueError("source returns do not have the registered bar cadence")

    start_index = mtm_times.index(expected_start)
    end_index = mtm_times.index(expected_end)
    selected_times = source_times[start_index:end_index]
    selected_values = source_values[start_index:end_index]
    if (
        not selected_times
        or selected_times[0] != expected_start
        or selected_times[-1] != expected_end - timedelta(seconds=bar_seconds)
    ):
        raise ValueError("registered Monte Carlo window has no complete source-return bar grid")
    minimum_source_length = min(block_length, path_length)
    if len(selected_values) < minimum_source_length:
        raise ValueError("source returns are too short for the registered sampled block")

    rng = random.Random(seed)
    sampled_indices: list[list[int]] = []
    paths: list[list[dict[str, Any]]] = []
    for _ in range(runs):
        indices: list[int] = []
        remaining = path_length
        while remaining:
            width = min(block_length, remaining)
            max_start = len(selected_values) - width
            start = rng.randrange(max_start + 1)
            indices.extend(range(start, start + width))
            remaining -= width

        path: list[dict[str, Any]] = []
        equity = 0.0
        for offset in range(path_length + 1):
            if offset:
                equity += selected_values[indices[offset - 1]]
                if not math.isfinite(equity):
                    raise ValueError("sampled MTM path contains non-finite equity")
            path_time = expected_start + timedelta(seconds=bar_seconds * offset)
            path.append({"timestamp": _iso_utc(path_time), "equity": equity})
        sampled_indices.append(indices)
        paths.append(path)

    return {
        "runs": runs,
        "seed": seed,
        "resampling_unit": "calendar_block",
        "block_length_bars": block_length,
        "paths": paths,
        "derivation": {
            "sampling_algorithm": "python_random_calendar_block_v1",
            "seed": seed,
            "block_length_bars": block_length,
            "sampled_source_indices": sampled_indices,
            "source_returns_artifact": source_returns_ref,
            "source_ledger_artifact": source_ledger_ref,
            "source_mtm_artifact": source_mtm_ref,
            "source_row_count": len(selected_values),
            "source_bar_seconds": bar_seconds,
            "source_initial_equity": initial_equity,
            "source_return_unit": "initial_equity_bps",
            "source_scope": {
                "window_id": window_id,
                "start": _iso_utc(expected_start),
                "end": _iso_utc(expected_end),
            },
        },
    }


def _publish_immutable_json(root: str | Path, relative_path: str, payload: Mapping[str, Any]) -> dict[str, str]:
    """Publish a JSON artifact under root; retries may only reuse identical bytes."""
    from analysis.strategy_factory.trial_receipts import (
        publish_root_relative_artifact,
        read_root_relative_artifact,
    )

    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    try:
        return publish_root_relative_artifact(root, relative_path, raw)
    except FileExistsError:
        reference, existing = read_root_relative_artifact(root, relative_path)
        if existing != raw:
            raise ValueError("immutable Monte Carlo artifact path already contains different content") from None
        return reference


def _verified_selected_trial_provenance(
    root: Path,
    registration: Mapping[str, Any],
    provenance: Mapping[str, Any],
    ledger_ref: Mapping[str, str],
) -> dict[str, Any]:
    """Resolve caller claims through the sealed receipt and result artifacts."""
    from analysis.strategy_factory.trial_receipts import get_sealed_trial_receipts

    trial_id = provenance.get("selected_trial_id")
    receipt_hash = provenance.get("selected_receipt_hash")
    result_hash = provenance.get("selected_result_sha256")
    if any(not isinstance(value, str) or not value.strip() for value in (trial_id, receipt_hash, result_hash)):
        raise ValueError("Monte Carlo evidence requires selected trial, receipt, and result identities")
    sealed = get_sealed_trial_receipts(root, dict(registration))
    if sealed.get("terminal") is not True:
        raise ValueError("Monte Carlo evidence requires a terminal sealed trial outcome set")
    receipts = sealed.get("receipts")
    outcomes = sealed.get("outcomes")
    if not isinstance(receipts, list) or not isinstance(outcomes, list):
        raise ValueError("sealed trial store is missing receipts or outcomes")
    matching_receipts = [item for item in receipts if isinstance(item, Mapping) and item.get("trial_id") == trial_id]
    matching_outcomes = [item for item in outcomes if isinstance(item, Mapping) and item.get("trial_id") == trial_id]
    if len(matching_receipts) != 1 or len(matching_outcomes) != 1:
        raise ValueError("selected Monte Carlo trial is not uniquely sealed with one terminal outcome")
    receipt = matching_receipts[0]
    outcome = matching_outcomes[0]
    if receipt.get("receipt_hash") != receipt_hash or outcome.get("receipt_hash") != receipt_hash:
        raise ValueError("selected Monte Carlo receipt hash disagrees with the sealed trial store")
    if outcome.get("status") not in {"PASS", "FAIL", "RESEARCH_MORE", "OBSERVATION_COMPLETE"}:
        raise ValueError("selected Monte Carlo trial has no completed executable result")
    result_ref = outcome.get("result_artifact")
    if not isinstance(result_ref, Mapping) or result_ref.get("sha256") != result_hash:
        raise ValueError("selected Monte Carlo result hash disagrees with the sealed outcome")
    from analysis.strategy_factory import research_governance as gov

    result = gov._read_verified_json(root, result_ref)
    if any(result.get(key) != expected for key, expected in (
        ("artifact_kind", "trial_result"),
        ("trial_id", trial_id),
        ("receipt_hash", receipt_hash),
        ("status", outcome.get("status")),
    )):
        raise ValueError("selected Monte Carlo result does not match its sealed receipt/outcome")
    result_ledger_ref = result.get("ledger_artifact")
    execution_artifacts = result.get("execution_artifacts")
    if result_ledger_ref is None and isinstance(execution_artifacts, Mapping):
        result_ledger_ref = execution_artifacts.get("ledger")
    if not isinstance(result_ledger_ref, Mapping) or not gov._artifact_ref_equal(root, result_ledger_ref, ledger_ref):
        raise ValueError("Monte Carlo ledger is not the ledger from the sealed selected trial result")

    verified: dict[str, Any] = {
        "selected_trial_id": trial_id,
        "selected_receipt_hash": receipt_hash,
        "selected_result_sha256": result_hash,
    }
    capture_ref = result.get("forward_capture_evidence_artifact")
    is_fixed_candidate = registration.get("plan", {}).get("experiment_mode") == "fixed_candidate_prospective_observation"
    supplied_capture = provenance.get("forward_capture_evidence_artifact")
    if is_fixed_candidate:
        normalized_capture = _artifact_ref(supplied_capture, "forward capture evidence artifact")
        if not isinstance(capture_ref, Mapping) or not gov._artifact_ref_equal(root, normalized_capture, capture_ref):
            raise ValueError("Monte Carlo forward-capture reference differs from the sealed selected trial result")
        from analysis.strategy_factory.three_reference_forward_evidence import validate_forward_capture_evidence

        validate_forward_capture_evidence(
            root,
            dict(capture_ref),
            registration=dict(registration),
            ledger_ref=dict(ledger_ref),
        )
        verified["forward_capture_evidence_artifact"] = dict(capture_ref)
    elif supplied_capture is not None:
        raise ValueError("non-prospective Monte Carlo evidence cannot claim forward-capture provenance")
    return verified


def publish_registered_monte_carlo_evidence(
    root: str | Path,
    *,
    registered_plan: Mapping[str, Any],
    registration_hash: str,
    payload: Mapping[str, Any],
    registered_ledger_artifact: Mapping[str, Any],
    trial_provenance: Mapping[str, Any] | None = None,
    artifact_directory: str | None = None,
) -> dict[str, Any]:
    """Persist MC paths/grid/evidence and return PASS only after governance revalidation.

    This does not create market marks, ledger rows, portfolio sizing, or funding
    inputs. Those must already exist as registered, hash-verifiable artifacts.
    A failed content check is persisted as NOT_VALIDATED, never as PASS.
    """
    from analysis.strategy_factory import research_governance as gov

    if not isinstance(registered_plan, Mapping) or not isinstance(payload, Mapping):
        raise ValueError("registered plan and Monte Carlo producer payload are required")
    candidate_id = registered_plan.get("candidate_id")
    candidate_version = registered_plan.get("candidate_version")
    experiment_id = registered_plan.get("experiment_id")
    if any(not isinstance(value, str) or not value.strip() for value in (
        candidate_id, candidate_version, experiment_id, registration_hash
    )):
        raise ValueError("Monte Carlo publisher requires registered candidate/experiment identity")
    if re.fullmatch(r"[0-9a-f]{64}", registration_hash) is None:
        raise ValueError("Monte Carlo publisher requires a lowercase registration SHA-256")
    if re.fullmatch(r"[a-z0-9_-]{1,100}", experiment_id) is None:
        raise ValueError("Monte Carlo publisher requires a canonical experiment identifier")
    root_path = Path(root)
    canonical_registration = gov.registration(
        root_path,
        root_path / gov.STORE / experiment_id / "registration.json",
    )
    if (
        canonical_registration.get("registration_hash") != registration_hash
        or canonical_registration.get("plan") != dict(registered_plan)
    ):
        raise ValueError("Monte Carlo plan/hash do not match the canonical registered plan")
    ledger_ref = _artifact_ref(registered_ledger_artifact, "registered report ledger")
    derivation = payload.get("derivation")
    paths = payload.get("paths")
    runs = payload.get("runs")
    seed = payload.get("seed")
    block_length = payload.get("block_length_bars")
    if (
        not isinstance(derivation, Mapping)
        or not isinstance(paths, list)
        or type(runs) is not int
        or runs <= 0
        or len(paths) != runs
        or type(seed) is not int
        or type(block_length) is not int
        or block_length <= 0
        or payload.get("resampling_unit") != "calendar_block"
    ):
        raise ValueError("Monte Carlo producer payload is incomplete or malformed")
    if not _artifact_ref(derivation.get("source_ledger_artifact"), "Monte Carlo source ledger") == ledger_ref:
        raise ValueError("Monte Carlo payload source ledger differs from the registered report ledger")
    if not isinstance(trial_provenance, Mapping):
        raise ValueError("Monte Carlo PASS requires verifiable selected-trial provenance")
    verified_trial_provenance = _verified_selected_trial_provenance(
        root_path,
        canonical_registration,
        trial_provenance,
        ledger_ref,
    )

    strategy_identity = registered_plan.get("strategy_identity")
    strategy_identity_hash = (
        strategy_identity.get("identity_hash")
        if isinstance(strategy_identity, Mapping)
        else None
    )
    if strategy_identity_hash is not None and (
        not isinstance(strategy_identity_hash, str)
        or len(strategy_identity_hash) != 64
        or any(character not in "0123456789abcdef" for character in strategy_identity_hash)
    ):
        raise ValueError("registered strategy identity hash is malformed")

    identity_fields: dict[str, Any] = {
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "registration_hash": registration_hash,
    }
    if strategy_identity_hash is not None:
        identity_fields["strategy_identity_hash"] = strategy_identity_hash
    relative_directory = artifact_directory or posixpath.join(
        "analysis/research_protocol/monte_carlo",
        experiment_id,
        strategy_identity_hash[:16] if strategy_identity_hash else registration_hash[:16],
    )
    relative_directory = posixpath.normpath(relative_directory.replace("\\", "/"))
    if relative_directory in {".", ".."} or relative_directory.startswith("../") or relative_directory.startswith("/"):
        raise ValueError("Monte Carlo artifact directory must be root-relative")

    finals: list[float] = []
    drawdowns: list[float] = []
    for index, path in enumerate(paths):
        points = path if isinstance(path, list) else None
        if not points or any(not isinstance(point, Mapping) for point in points):
            raise ValueError(f"Monte Carlo path {index} must contain persisted points")
        final_bps, drawdown = gov._equity_summary([dict(point) for point in points], f"Monte Carlo path {index}")
        finals.append(final_bps)
        drawdowns.append(drawdown)

    grid_points = [dict(point) for point in paths[0]]
    paths_payload = {
        "artifact_kind": "registered_monte_carlo_paths",
        "schema_version": "registered_monte_carlo_paths_v1",
        **identity_fields,
        "runs": runs,
        "seed": seed,
        "resampling_unit": "calendar_block",
        "block_length_bars": block_length,
        "paths": [list(path) for path in paths],
        "derivation": dict(derivation),
    }
    grid_payload = {
        "artifact_kind": "registered_monte_carlo_grid",
        "schema_version": "registered_monte_carlo_grid_v1",
        **identity_fields,
        "points": grid_points,
    }
    paths_ref = _publish_immutable_json(
        root, posixpath.join(relative_directory, "paths.json"), paths_payload
    )
    grid_ref = _publish_immutable_json(
        root, posixpath.join(relative_directory, "grid.json"), grid_payload
    )
    evidence: dict[str, Any] = {
        **identity_fields,
        "experiment_id": experiment_id,
        "check_id": "monte_carlo",
        "method": "calendar_block_path_preserving",
        "status": "PASS",
        "runs": runs,
        "seed": seed,
        "resampling_unit": "calendar_block",
        "block_length_bars": block_length,
        "paths_artifact": paths_ref,
        "mark_to_market_grid_artifact": grid_ref,
        "derivation": dict(derivation),
        "p05_final_bps": gov._quantile(finals, 0.05, "Monte Carlo final returns"),
        "max_drawdown_p95": gov._quantile(drawdowns, 0.95, "Monte Carlo drawdowns"),
    }
    evidence.update(verified_trial_provenance)
    execution = registered_plan.get("execution")
    drawdown_limit = (
        execution.get("monte_carlo_max_drawdown_p95_bps")
        if isinstance(execution, Mapping)
        else None
    )
    if type(drawdown_limit) in {int, float} and math.isfinite(float(drawdown_limit)) and float(drawdown_limit) >= 0.0:
        economic_pass = evidence["p05_final_bps"] > 0.0 and evidence["max_drawdown_p95"] <= float(drawdown_limit) + 1e-9
        evidence["status"] = "PASS" if economic_pass else "FAIL"
        if not economic_pass:
            evidence["reason"] = (
                "calendar-block Monte Carlo economic criteria failed: "
                f"p05_final_bps={evidence['p05_final_bps']}, "
                f"max_drawdown_p95={evidence['max_drawdown_p95']}, "
                f"registered_limit_bps={float(drawdown_limit)}"
            )

    try:
        gov._validate_pass_evidence(
            "monte_carlo",
            evidence,
            root_path,
            context={"plan": dict(registered_plan), "registered_ledger_ref": ledger_ref},
            expected_status=evidence["status"],
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        evidence["status"] = "NOT_VALIDATED"
        evidence["validation_error"] = f"{type(exc).__name__}: {exc}"
        evidence_ref = _publish_immutable_json(
            root, posixpath.join(relative_directory, "evidence_not_validated.json"), evidence
        )
        return {
            "status": "NOT_VALIDATED",
            "reason": evidence["validation_error"],
            "evidence": evidence_ref,
            "paths_artifact": paths_ref,
            "mark_to_market_grid_artifact": grid_ref,
        }

    if evidence["status"] == "FAIL":
        evidence_ref = _publish_immutable_json(
            root, posixpath.join(relative_directory, "evidence_failed.json"), evidence
        )
        return {
            "status": "FAIL",
            "reason": evidence["reason"],
            "evidence": evidence_ref,
            "paths_artifact": paths_ref,
            "mark_to_market_grid_artifact": grid_ref,
            "metrics": {
                "p05_final_bps": evidence["p05_final_bps"],
                "max_drawdown_p95": evidence["max_drawdown_p95"],
            },
        }

    evidence_ref = _publish_immutable_json(
        root, posixpath.join(relative_directory, "evidence.json"), evidence
    )
    return {
        "status": "PASS",
        "evidence": evidence_ref,
        "paths_artifact": paths_ref,
        "mark_to_market_grid_artifact": grid_ref,
        "metrics": {
            "p05_final_bps": evidence["p05_final_bps"],
            "max_drawdown_p95": evidence["max_drawdown_p95"],
        },
    }
