from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import random

import pytest

from analysis.strategy_factory.registered_monte_carlo_evidence import (
    build_registered_monte_carlo_payload,
    publish_registered_monte_carlo_evidence,
)


SOURCE_VALUES = [1.5, -2.0, 3.25, 4.0, -5.0, 0.5, 2.0]
SOURCE_START = datetime(2024, 1, 1, tzinfo=timezone.utc)
ARTIFACT_REFS = {
    "source_returns_artifact": {"path": "returns.json", "sha256": "a" * 64},
    "source_ledger_artifact": {"path": "ledger.json", "sha256": "b" * 64},
    "source_mtm_artifact": {"path": "mtm.json", "sha256": "c" * 64},
}


def _stamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _inputs(values=SOURCE_VALUES, *, gaps: dict[int, int] | None = None):
    gaps = gaps or {}
    times = [SOURCE_START]
    for index in range(len(values)):
        times.append(times[-1] + timedelta(hours=1 + gaps.get(index, 0)))
    points = [{"timestamp": _stamp(times[0]), "equity": 10000.0}]
    for value, stamp in zip(values, times[1:]):
        points.append({"timestamp": _stamp(stamp), "equity": points[-1]["equity"] + value})
    rows = [
        {"timestamp": _stamp(times[index]), "mtm_return_bps": value}
        for index, value in enumerate(values)
    ]
    return points, rows


def _plan(*, runs=2, seed=19, block=3, path=5, timeframe="1h", values=SOURCE_VALUES):
    points, _ = _inputs(values)
    return {
        "experiment_id": "registered_test_plan",
        "seed": seed,
        "scope": {
            "start": points[0]["timestamp"],
            "end": points[-1]["timestamp"],
            "timeframe": timeframe,
        },
        "split": {
            "evaluation_start": _stamp(SOURCE_START + timedelta(hours=2)),
            "holdout_start": _stamp(SOURCE_START + timedelta(hours=3)),
        },
        "execution": {
            "monte_carlo_runs": runs,
            "monte_carlo_block_length_bars": block,
            "monte_carlo_path_length_bars": path,
            "monte_carlo_source_window_id": "full_scope",
        },
    }


def _build(points=None, rows=None, plan=None, **refs):
    if points is None and rows is None:
        points, rows = _inputs()
    return build_registered_monte_carlo_payload(
        points,
        rows,
        registered_plan=plan or _plan(),
        **(refs or ARTIFACT_REFS),
    )


def test_seed_reproduces_registered_block_indices_and_paths():
    points, rows = _inputs()
    plan = _plan()

    first = _build(points, rows, plan)
    second = _build(points, rows, plan)

    assert first == second
    rng = random.Random(plan["seed"])
    expected_indices = []
    for _ in range(plan["execution"]["monte_carlo_runs"]):
        remaining = plan["execution"]["monte_carlo_path_length_bars"]
        indices = []
        while remaining:
            width = min(plan["execution"]["monte_carlo_block_length_bars"], remaining)
            start = rng.randrange(len(rows) - width + 1)
            indices.extend(range(start, start + width))
            remaining -= width
        expected_indices.append(indices)
    assert first["derivation"]["sampled_source_indices"] == expected_indices


def test_paths_have_registered_length_origin_deltas_and_regular_cadence():
    points, rows = _inputs()
    plan = _plan()
    payload = _build(points, rows, plan)
    derivation = payload["derivation"]

    assert payload["runs"] == plan["execution"]["monte_carlo_runs"]
    assert payload["seed"] == plan["seed"]
    assert payload["block_length_bars"] == plan["execution"]["monte_carlo_block_length_bars"]
    assert derivation["sampling_algorithm"] == "python_random_calendar_block_v1"
    assert derivation["source_returns_artifact"] == ARTIFACT_REFS["source_returns_artifact"]
    assert derivation["source_ledger_artifact"] == ARTIFACT_REFS["source_ledger_artifact"]
    assert derivation["source_mtm_artifact"] == ARTIFACT_REFS["source_mtm_artifact"]
    assert derivation["source_row_count"] == len(rows)
    assert derivation["source_bar_seconds"] == 3600
    assert derivation["source_scope"] == {
        "window_id": "full_scope",
        "start": points[0]["timestamp"],
        "end": points[-1]["timestamp"],
    }

    indices_by_path = derivation["sampled_source_indices"]
    assert len(payload["paths"]) == len(indices_by_path) == payload["runs"]
    for path, sampled_indices in zip(payload["paths"], indices_by_path):
        assert len(path) == plan["execution"]["monte_carlo_path_length_bars"] + 1
        assert path[0]["equity"] == 0.0
        path_times = [datetime.fromisoformat(point["timestamp"].replace("Z", "+00:00")) for point in path]
        assert all(
            (current - previous).total_seconds() == 3600
            for previous, current in zip(path_times, path_times[1:])
        )
        path_deltas = [
            current["equity"] - previous["equity"]
            for previous, current in zip(path, path[1:])
        ]
        assert path_deltas == pytest.approx([rows[index]["mtm_return_bps"] for index in sampled_indices])


def test_builder_rejects_empty_source():
    with pytest.raises(ValueError, match="non-empty MTM source points"):
        _build([], [], _plan())


def test_builder_rejects_source_too_short_for_sampled_block():
    values = [2.0, -1.0, 0.5, 3.0]
    points, rows = _inputs(values)
    with pytest.raises(ValueError, match="too short"):
        _build(points, rows, _plan(block=5, path=5, values=values))


def test_builder_rejects_gapped_mtm_timeline():
    points, rows = _inputs([1.0, 2.0, 3.0], gaps={1: 1})
    with pytest.raises(ValueError, match="registered bar cadence"):
        _build(points, rows, _plan(runs=1, block=1, path=2))


def test_builder_rejects_return_timeline_gap_and_mtm_delta_mismatch():
    points, rows = _inputs()
    rows[1]["timestamp"] = _stamp(SOURCE_START + timedelta(hours=3))
    with pytest.raises(ValueError, match="timestamp disagrees"):
        _build(points, rows, _plan())

    points, rows = _inputs()
    rows[1]["mtm_return_bps"] += 1.0
    with pytest.raises(ValueError, match="disagrees with the MTM source timeline"):
        _build(points, rows, _plan())


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("seed", True, "integer seed"),
        ("monte_carlo_runs", 0, "positive monte_carlo_runs"),
        ("monte_carlo_block_length_bars", 0, "positive monte_carlo_block_length_bars"),
        ("monte_carlo_path_length_bars", -1, "positive monte_carlo_path_length_bars"),
    ],
)
def test_builder_rejects_invalid_registered_plan_values(field, value, message):
    plan = deepcopy(_plan())
    if field == "seed":
        plan[field] = value
    else:
        plan["execution"][field] = value
    with pytest.raises(ValueError, match=message):
        _build(plan=plan)


def test_registered_sampling_parameters_are_required_from_plan_without_defaults():
    parameters = inspect.signature(build_registered_monte_carlo_payload).parameters
    assert "registered_plan" in parameters
    assert parameters["registered_plan"].default is inspect.Parameter.empty
    assert not {"seed", "block_length_bars", "path_length_bars"}.intersection(parameters)
    with pytest.raises(TypeError):
        build_registered_monte_carlo_payload([], [])


def test_builder_rejects_nonfinite_source_and_unhashed_artifact_reference():
    points, rows = _inputs()
    rows[0]["mtm_return_bps"] = float("nan")
    with pytest.raises(ValueError, match="finite number"):
        _build(points, rows, _plan())

    points, rows = _inputs()
    invalid_refs = dict(ARTIFACT_REFS)
    invalid_refs["source_mtm_artifact"] = {"path": "mtm.json", "sha256": "not-a-hash"}
    with pytest.raises(ValueError, match="SHA-256"):
        _build(points, rows, _plan(), **invalid_refs)

    duplicate_refs = dict(ARTIFACT_REFS)
    duplicate_refs["source_mtm_artifact"] = {
        "path": ARTIFACT_REFS["source_returns_artifact"]["path"],
        "sha256": "c" * 64,
    }
    with pytest.raises(ValueError, match="must be distinct"):
        _build(points, rows, _plan(), **duplicate_refs)


def test_output_is_json_safe_and_contains_no_acceptance_status():
    points, rows = _inputs()
    rows = [
        {**row, "timestamp": SOURCE_START + timedelta(hours=index)}
        for index, row in enumerate(rows)
    ]
    payload = _build(points, rows, _plan())

    encoded = json.dumps(payload, allow_nan=False)
    assert json.loads(encoded) == payload
    assert "status" not in payload
    assert "status" not in payload["derivation"]


def _write_artifact(root, relative_path, payload):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    path.write_bytes(raw)
    return {"path": relative_path, "sha256": hashlib.sha256(raw).hexdigest()}


def _publisher_fixture(
    root,
    *,
    source_window="full_scope",
    duplicate_trade_ids=False,
    returns_values=None,
    drawdown_limit=100.0,
):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.trial_receipts import claim_trial, record_trial_outcome, seal_trial_receipts
    from tests.test_research_governance_v2 import _plan as v2_plan

    returns_values = returns_values or [1.0] * len(SOURCE_VALUES)
    source_points, source_rows = _inputs(returns_values)
    scope_start = source_points[0]["timestamp"]
    scope_end = source_points[-1]["timestamp"]
    prices = [100.0]
    for value in returns_values:
        prices.append(prices[-1] + value)
    trades = [{
            "trade_id": "trade-1",
            "symbol": "BTC",
            "side": "LONG",
            "signal_time": scope_start,
            "entry_time": scope_start,
            "exit_time": scope_end,
            "entry_price": prices[0],
            "exit_price": prices[-1],
            "quantity": 1.0,
            "entry_fee_usd": 0.0,
            "exit_fee_usd": 0.0,
            "funding_pnl_usd": 0.0,
        }]
    if duplicate_trade_ids:
        trades.append({**trades[0], "side": "SHORT", "entry_price": 100.0, "exit_price": 100.0})
    ledger_ref = _write_artifact(root, "inputs/ledger.json", {"trades": trades})
    market_ref = _write_artifact(root, "inputs/market.json", {
        "rows": [
            {"timestamp": point["timestamp"], "symbol": "BTC", "close": price}
            for point, price in zip(source_points, prices)
        ],
    })
    funding_ref = _write_artifact(root, "inputs/funding_events.json", {"events": []})
    plan = v2_plan(root)
    plan["experiment_id"] = "registered_mc_test"
    plan["scope"] = {
        "start": scope_start,
        "end": scope_end,
        "symbols": ["BTC"],
        "regimes": ["TRANSITION"],
        "timeframe": "1h",
    }
    plan["split"] = {
        "train_end": _stamp(SOURCE_START + timedelta(hours=2)),
        "evaluation_start": _stamp(SOURCE_START + timedelta(hours=2)),
        "holdout_start": _stamp(SOURCE_START + timedelta(hours=3)),
        "purge_bars": 10,
        "embargo_bars": 0,
        "holdout_previously_seen": True,
    }
    plan["evaluated_periods"] = [{
        "period_id": "historical_fixture",
        "start": scope_start,
        "end": scope_end,
        "previously_seen": True,
    }]
    plan["selection"]["max_trials"] = 1
    plan["inputs"].extend([
        {**market_ref, "role": "context"},
        {**funding_ref, "role": "context"},
        {**ledger_ref, "role": "data"},
    ])
    plan["execution"]["portfolio_initial_equity_usd"] = 10000.0
    plan["execution"].update({
        "monte_carlo_runs": 2,
        "monte_carlo_block_length_bars": 3,
        "monte_carlo_path_length_bars": 5,
        "monte_carlo_source_window_id": source_window,
    })
    if drawdown_limit is not None:
        plan["execution"]["monte_carlo_max_drawdown_p95_bps"] = drawdown_limit
    registration_path = gov.register(plan, root)
    registration = gov.registration(root, registration_path)
    identity = {
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "registration_hash": registration["registration_hash"],
    }
    receipt = claim_trial(
        root,
        registration,
        "mc-selected-trial",
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        parameter_hash=plan["selection"]["parameter_hash"],
        candidate_family=plan["candidate_family"],
        evaluated_periods=plan["evaluated_periods"],
    )
    started_at = receipt["claimed_at"]
    claimed = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    finished_at = started_at
    result_ref = _write_artifact(root, "inputs/selected_trial_result.json", {
        "artifact_kind": "trial_result",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "status": "PASS",
        "started_at": started_at,
        "finished_at": finished_at,
        "ledger_artifact": ledger_ref,
    })
    record_trial_outcome(root, registration, receipt, result_ref)
    seal_trial_receipts(root, registration)
    trial_provenance = {
        "selected_trial_id": receipt["trial_id"],
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_ref["sha256"],
    }
    marked_points = []
    for index, (point, price) in enumerate(zip(source_points, prices)):
        is_open = index < len(prices) - 1
        marked_points.append({
            **point,
            "source_timestamp": point["timestamp"],
            "mark_price": price,
            "open_positions": int(is_open),
            "position_marks": ([{
                "trade_id": "trade-1",
                "symbol": "BTC",
                "quantity": 1.0,
                "mark_price": price,
            }] if is_open else []),
        })
    mtm_ref = _write_artifact(root, "inputs/mtm.json", {
        **identity,
        "artifact_kind": "mark_to_market_timeline",
        "valuation_basis": "bar_level_mark_to_market",
        "source_ledger_artifact": ledger_ref,
        "mark_to_market_source_artifact": {**market_ref, "role": "context"},
        "funding_events_artifact": {**funding_ref, "role": "context"},
        "scope": {"start": scope_start, "end": scope_end},
        "portfolio": {"initial_equity": 10000.0, "realized_pnl_usd": prices[-1] - prices[0]},
        "realized_pnl_usd": prices[-1] - prices[0],
        "points": marked_points,
    })
    returns_ref = _write_artifact(root, "inputs/returns.json", {
        **identity,
        "artifact_kind": "mark_to_market_returns",
        "source_mtm_artifact": mtm_ref,
        "rows": source_rows,
    })
    payload = build_registered_monte_carlo_payload(
        marked_points,
        source_rows,
        registered_plan=plan,
        source_returns_artifact=returns_ref,
        source_ledger_artifact=ledger_ref,
        source_mtm_artifact=mtm_ref,
    )
    return plan, ledger_ref, payload, registration["registration_hash"], trial_provenance


def test_publisher_only_emits_pass_after_governance_revalidates_hash_bound_sources(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(tmp_path)

    result = publish_registered_monte_carlo_evidence(
        tmp_path,
        registered_plan=plan,
        registration_hash=registration_hash,
        payload=payload,
        registered_ledger_artifact=ledger_ref,
        trial_provenance=trial_provenance,
    )

    assert result["status"] == "PASS"
    assert set(result["metrics"]) == {"p05_final_bps", "max_drawdown_p95"}
    assert result["evidence"]["path"].endswith("/evidence.json")
    assert result["paths_artifact"]["sha256"]
    assert result["mark_to_market_grid_artifact"]["sha256"]

    repeated = publish_registered_monte_carlo_evidence(
        tmp_path,
        registered_plan=plan,
        registration_hash=registration_hash,
        payload=payload,
        registered_ledger_artifact=ledger_ref,
        trial_provenance=trial_provenance,
    )
    assert repeated == result


def test_publisher_marks_tampered_path_not_validated_instead_of_pass(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(tmp_path)
    tampered = deepcopy(payload)
    tampered["paths"][0][-1]["equity"] += 1.0

    result = publish_registered_monte_carlo_evidence(
        tmp_path,
        registered_plan=plan,
        registration_hash=registration_hash,
        payload=tampered,
        registered_ledger_artifact=ledger_ref,
        trial_provenance=trial_provenance,
        artifact_directory="analysis/research_protocol/monte_carlo/tampered-case",
    )

    assert result["status"] == "NOT_VALIDATED"
    assert "sampled source returns" in result["reason"]
    assert result["evidence"]["path"].endswith("/evidence_not_validated.json")


def test_publisher_validates_full_portfolio_then_samples_registered_holdout_window(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(
        tmp_path, source_window="holdout"
    )

    assert payload["derivation"]["source_row_count"] == 4
    assert payload["derivation"]["source_scope"]["window_id"] == "holdout"
    assert payload["paths"][0][0]["timestamp"] == plan["split"]["holdout_start"]

    result = publish_registered_monte_carlo_evidence(
        tmp_path,
        registered_plan=plan,
        registration_hash=registration_hash,
        payload=payload,
        registered_ledger_artifact=ledger_ref,
        trial_provenance=trial_provenance,
        artifact_directory="analysis/research_protocol/monte_carlo/holdout-case",
    )

    assert result["status"] == "PASS"


def test_publisher_rejects_duplicate_trade_ids_before_portfolio_pass(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(
        tmp_path, duplicate_trade_ids=True
    )

    result = publish_registered_monte_carlo_evidence(
        tmp_path,
        registered_plan=plan,
        registration_hash=registration_hash,
        payload=payload,
        registered_ledger_artifact=ledger_ref,
        trial_provenance=trial_provenance,
        artifact_directory="analysis/research_protocol/monte_carlo/duplicate-ledger",
    )

    assert result["status"] == "NOT_VALIDATED"
    assert "duplicate trade identifiers" in result["reason"]


def test_publisher_rejects_caller_forged_selected_result_hash(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(tmp_path)
    trial_provenance["selected_result_sha256"] = "f" * 64

    with pytest.raises(ValueError, match="selected Monte Carlo result hash disagrees"):
        publish_registered_monte_carlo_evidence(
            tmp_path,
            registered_plan=plan,
            registration_hash=registration_hash,
            payload=payload,
            registered_ledger_artifact=ledger_ref,
            trial_provenance=trial_provenance,
        )


def test_publisher_rejects_ledger_substitution_against_sealed_trial(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(tmp_path)
    substituted_ledger = _write_artifact(
        tmp_path,
        "inputs/substituted_ledger.json",
        {"trades": [{"trade_id": "substituted"}]},
    )
    substituted_payload = deepcopy(payload)
    substituted_payload["derivation"]["source_ledger_artifact"] = substituted_ledger

    with pytest.raises(ValueError, match="Monte Carlo ledger is not the ledger from the sealed selected trial result"):
        publish_registered_monte_carlo_evidence(
            tmp_path,
            registered_plan=plan,
            registration_hash=registration_hash,
            payload=substituted_payload,
            registered_ledger_artifact=substituted_ledger,
            trial_provenance=trial_provenance,
        )


def test_consistently_losing_monte_carlo_paths_are_fail_not_pass(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(
        tmp_path, returns_values=[-1.0] * len(SOURCE_VALUES)
    )

    result = publish_registered_monte_carlo_evidence(
        tmp_path,
        registered_plan=plan,
        registration_hash=registration_hash,
        payload=payload,
        registered_ledger_artifact=ledger_ref,
        trial_provenance=trial_provenance,
        artifact_directory="analysis/research_protocol/monte_carlo/losing-case",
    )

    assert result["status"] == "FAIL"
    assert result["metrics"]["p05_final_bps"] < 0.0
    assert result["evidence"]["path"].endswith("/evidence_failed.json")


def test_monte_carlo_without_preregistered_drawdown_limit_stays_not_validated(tmp_path):
    plan, ledger_ref, payload, registration_hash, trial_provenance = _publisher_fixture(
        tmp_path, drawdown_limit=None
    )

    result = publish_registered_monte_carlo_evidence(
        tmp_path,
        registered_plan=plan,
        registration_hash=registration_hash,
        payload=payload,
        registered_ledger_artifact=ledger_ref,
        trial_provenance=trial_provenance,
        artifact_directory="analysis/research_protocol/monte_carlo/missing-limit",
    )

    assert result["status"] == "NOT_VALIDATED"
    assert "preregistered non-negative p95 drawdown limit" in result["reason"]
