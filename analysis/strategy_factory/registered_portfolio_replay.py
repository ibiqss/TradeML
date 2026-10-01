"""Deterministic common-wallet replay of hash-bound registered executions.

The replay is deliberately fail-closed. A PASS requires complete registered
marks, expected and cash-timed funding, explicitly sized fills, cost and stop
policies, depth capacity, and a declared liquidation stress model. It is a
portfolio risk result only; it does not establish research quality or shadow
observation permission.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from numbers import Real
from typing import Any


_FREQUENCIES = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}
_LIMIT_FIELDS = {
    "model", "maintenance_rates", "max_drawdown_pct", "max_margin_pct",
    "max_maintenance_utilization_pct", "max_gross_exposure_pct",
    "global_risk_pct", "symbol_risk_pct", "direction_risk_pct",
    "max_funding_debit_pct", "expected_funding_schedule_artifact",
}
_DEPTH_SCHEMA = "registered_depth_capacity_rows_v1"
_CASH_FUNDING_SCHEMA = "registered_actual_cash_timed_funding_events_v1"
_DEPTH_KIND = "depth_capacity"
_CASH_FUNDING_KIND = "actual_cash_timed_funding"


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _utc(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}:utc_timestamp_required")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}:utc_timestamp_required") from exc
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError(f"{label}:utc_timestamp_required")
    return stamp.astimezone(timezone.utc)


def _iso(stamp: datetime) -> str:
    return stamp.isoformat()


def _digest(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    return hashlib.sha256(raw).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _artifact_ref(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "sha256"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and _valid_sha256(value.get("sha256"))
    )


@dataclass(frozen=True)
class SizedPosition:
    trade_id: str
    candidate_id: str
    symbol: str
    side: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: float
    leverage: float
    stop_price: float
    entry_fee_usd: float
    exit_fee_usd: float
    close_cost_reserve_usd: float

    @property
    def direction(self) -> int:
        return 1 if self.side == "LONG" else -1


def _sized_position(
    row: Mapping[str, Any], index: int, candidate_ids: set[str], symbols: set[str]
) -> SizedPosition:
    label = f"ledger.rows[{index}]"
    required = (
        "trade_id", "candidate_id", "symbol", "side", "entry_time", "exit_time",
        "entry_price", "exit_price", "quantity", "leverage", "stop_price",
        "entry_fee_usd", "exit_fee_usd", "close_cost_reserve_usd",
    )
    missing = [key for key in required if key not in row or row.get(key) is None]
    if missing:
        raise ValueError(f"{label}:missing_fields:{','.join(missing)}")
    trade_id = row.get("trade_id")
    symbol = row.get("symbol")
    side = row.get("side")
    if not isinstance(trade_id, str) or not trade_id.strip():
        raise ValueError(f"{label}.trade_id:nonempty_text_required")
    if row.get("candidate_id") not in candidate_ids:
        raise ValueError(f"{label}.candidate_id:registered_candidate_mismatch")
    if not isinstance(symbol, str) or symbol not in symbols:
        raise ValueError(f"{label}.symbol:outside_registered_scope")
    if side not in {"LONG", "SHORT"}:
        raise ValueError(f"{label}.side:LONG_or_SHORT_required")
    entry_time = _utc(row.get("entry_time"), f"{label}.entry_time")
    exit_time = _utc(row.get("exit_time"), f"{label}.exit_time")
    if entry_time >= exit_time:
        raise ValueError(f"{label}.entry_exit_order:invalid")
    for key in ("entry_price", "exit_price", "quantity", "leverage", "stop_price"):
        if not _finite_number(row.get(key)) or float(row[key]) <= 0.0:
            raise ValueError(f"{label}.{key}:positive_finite_required")
    for key in ("entry_fee_usd", "exit_fee_usd", "close_cost_reserve_usd"):
        if not _finite_number(row.get(key)) or float(row[key]) < 0.0:
            raise ValueError(f"{label}.{key}:nonnegative_finite_required")
    direction = 1 if side == "LONG" else -1
    if direction * (float(row["entry_price"]) - float(row["stop_price"])) <= 0.0:
        raise ValueError(f"{label}.stop_price:must_be_adverse_to_entry")
    return SizedPosition(
        trade_id=trade_id,
        candidate_id=str(row["candidate_id"]),
        symbol=symbol,
        side=side,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=float(row["entry_price"]),
        exit_price=float(row["exit_price"]),
        quantity=float(row["quantity"]),
        leverage=float(row["leverage"]),
        stop_price=float(row["stop_price"]),
        entry_fee_usd=float(row["entry_fee_usd"]),
        exit_fee_usd=float(row["exit_fee_usd"]),
        close_cost_reserve_usd=float(row["close_cost_reserve_usd"]),
    )


def _validate_limits(plan: Mapping[str, Any], symbols: set[str]) -> tuple[float, Mapping[str, Any]]:
    execution = plan.get("execution")
    if not isinstance(execution, Mapping):
        raise ValueError("plan.execution:missing")
    initial_equity = execution.get("portfolio_initial_equity_usd")
    if not _finite_number(initial_equity) or float(initial_equity) <= 0.0:
        raise ValueError("plan.execution.portfolio_initial_equity_usd:positive_finite_required")
    limits = execution.get("portfolio_risk_limits")
    if not isinstance(limits, Mapping) or set(limits) != _LIMIT_FIELDS:
        raise ValueError("plan.execution.portfolio_risk_limits:complete_registered_contract_required")
    if limits.get("model") != "explicit_cross_margin_maintenance_rates_v1":
        raise ValueError("plan.execution.portfolio_risk_limits.model:unsupported")
    rates = limits.get("maintenance_rates")
    if not isinstance(rates, Mapping) or set(rates) != symbols:
        raise ValueError("plan.execution.portfolio_risk_limits.maintenance_rates:scope_mismatch")
    if any(not _finite_number(rate) or not 0.0 < float(rate) < 1.0 for rate in rates.values()):
        raise ValueError("plan.execution.portfolio_risk_limits.maintenance_rates:invalid")
    for key in (
        "max_drawdown_pct", "max_margin_pct", "global_risk_pct",
        "symbol_risk_pct", "direction_risk_pct",
    ):
        value = limits.get(key)
        if not _finite_number(value) or not 0.0 < float(value) <= 100.0:
            raise ValueError(f"plan.execution.portfolio_risk_limits.{key}:invalid")
    value = limits.get("max_maintenance_utilization_pct")
    if not _finite_number(value) or not 0.0 < float(value) < 100.0:
        raise ValueError("plan.execution.portfolio_risk_limits.max_maintenance_utilization_pct:invalid")
    gross_cap = limits.get("max_gross_exposure_pct")
    if not _finite_number(gross_cap) or float(gross_cap) <= 0.0:
        raise ValueError("plan.execution.portfolio_risk_limits.max_gross_exposure_pct:invalid")
    funding_cap = limits.get("max_funding_debit_pct")
    if not _finite_number(funding_cap) or float(funding_cap) < 0.0:
        raise ValueError("plan.execution.portfolio_risk_limits.max_funding_debit_pct:invalid")
    if not _artifact_ref(limits.get("expected_funding_schedule_artifact")):
        raise ValueError("plan.execution.portfolio_risk_limits.expected_funding_schedule_artifact:invalid")
    return float(initial_equity), limits


def _validate_policy(
    plan: Mapping[str, Any], symbols: set[str], registered_execution: Mapping[str, Any]
) -> dict[str, Any]:
    execution = plan.get("execution")
    assert isinstance(execution, Mapping)
    sizing = execution.get("sizing_policy")
    if not isinstance(sizing, Mapping) or set(sizing) != {
        "model", "risk_per_trade_pct", "max_notional_pct_equity", "quantity_step_by_symbol",
    }:
        raise ValueError("plan.execution.sizing_policy:complete_registered_contract_required")
    if sizing.get("model") != "shared_wallet_stop_risk_sizing_v1":
        raise ValueError("plan.execution.sizing_policy.model:unsupported")
    risk_pct = sizing.get("risk_per_trade_pct")
    notional_pct = sizing.get("max_notional_pct_equity")
    steps = sizing.get("quantity_step_by_symbol")
    if not _finite_number(risk_pct) or not 0.0 < float(risk_pct) <= 100.0:
        raise ValueError("plan.execution.sizing_policy.risk_per_trade_pct:invalid")
    if not _finite_number(notional_pct) or not 0.0 < float(notional_pct) <= 10000.0:
        raise ValueError("plan.execution.sizing_policy.max_notional_pct_equity:invalid")
    if not isinstance(steps, Mapping) or set(steps) != symbols or any(
        not _finite_number(value) or float(value) <= 0.0 for value in steps.values()
    ):
        raise ValueError("plan.execution.sizing_policy.quantity_step_by_symbol:scope_or_value_invalid")

    leverage = execution.get("leverage_policy")
    if not isinstance(leverage, Mapping) or set(leverage) != {"model", "leverage_by_symbol"}:
        raise ValueError("plan.execution.leverage_policy:complete_registered_contract_required")
    leverage_by_symbol = leverage.get("leverage_by_symbol")
    if (
        leverage.get("model") != "fixed_by_symbol_v1"
        or not isinstance(leverage_by_symbol, Mapping)
        or set(leverage_by_symbol) != symbols
        or any(not _finite_number(value) or float(value) < 1.0 for value in leverage_by_symbol.values())
    ):
        raise ValueError("plan.execution.leverage_policy:invalid")

    costs = execution.get("cost_policy")
    if not isinstance(costs, Mapping) or set(costs) != {
        "model", "entry_fee_bps", "exit_fee_bps", "close_cost_reserve_bps",
    }:
        raise ValueError("plan.execution.cost_policy:complete_registered_contract_required")
    if costs.get("model") != "notional_basis_points_v1" or any(
        not _finite_number(costs.get(key)) or float(costs[key]) < 0.0
        for key in ("entry_fee_bps", "exit_fee_bps", "close_cost_reserve_bps")
    ):
        raise ValueError("plan.execution.cost_policy:invalid")

    stop = execution.get("stop_model")
    if not isinstance(stop, Mapping) or set(stop) != {"model"} or stop.get("model") != "mark_cross_hard_fail_no_synthetic_fill_v1":
        raise ValueError("plan.execution.stop_model:unsupported_or_incomplete")

    liquidation = execution.get("exchange_liquidation_model")
    if not isinstance(liquidation, Mapping) or set(liquidation) != {
        "model", "liquidation_fee_bps", "liquidation_slippage_bps",
    }:
        raise ValueError("plan.execution.exchange_liquidation_model:complete_registered_contract_required")
    if liquidation.get("model") != "cross_margin_liquidation_stress_v1" or any(
        not _finite_number(liquidation.get(key)) or not 0.0 <= float(liquidation[key]) <= 10000.0
        for key in ("liquidation_fee_bps", "liquidation_slippage_bps")
    ):
        raise ValueError("plan.execution.exchange_liquidation_model:invalid")

    impact = execution.get("market_impact_model")
    if not isinstance(impact, Mapping) or set(impact) != {
        "model", "max_participation_pct", "impact_bps_per_1pct", "max_impact_bps",
    }:
        raise ValueError("plan.execution.market_impact_model:complete_registered_contract_required")
    if (
        impact.get("model") != "linear_depth_participation_v1"
        or not _finite_number(impact.get("max_participation_pct"))
        or not 0.0 < float(impact["max_participation_pct"]) <= 100.0
        or not _finite_number(impact.get("impact_bps_per_1pct"))
        or float(impact["impact_bps_per_1pct"]) < 0.0
        or not _finite_number(impact.get("max_impact_bps"))
        or float(impact["max_impact_bps"]) < 0.0
    ):
        raise ValueError("plan.execution.market_impact_model:invalid")

    depth_ref = execution.get("depth_capacity_source")
    if not _artifact_ref(depth_ref):
        raise ValueError("plan.execution.depth_capacity_source:registered_artifact_reference_required")
    limits = execution.get("portfolio_risk_limits")
    if not isinstance(limits, Mapping):
        raise ValueError("plan.execution.portfolio_risk_limits:missing")
    schedule_ref = limits.get("expected_funding_schedule_artifact")
    if not _artifact_ref(schedule_ref):
        raise ValueError("plan.execution.portfolio_risk_limits.expected_funding_schedule_artifact:invalid")

    return {
        "sizing": sizing,
        "leverage": leverage_by_symbol,
        "costs": costs,
        "liquidation": liquidation,
        "impact": impact,
        "depth_ref": depth_ref,
        "cash_funding_ref": registered_execution.get("actual_cash_timed_funding_events_artifact"),
    }


def _registered_embedded_rows(
    plan: Mapping[str, Any],
    execution: Mapping[str, Any],
    *,
    field: str,
    expected_ref: Mapping[str, Any],
    expected_kind: str,
    expected_schema: str,
) -> list[Mapping[str, Any]]:
    envelope = execution.get(field)
    if not isinstance(envelope, Mapping) or set(envelope) != {
        "path", "sha256", "schema_version", "rows",
    }:
        raise ValueError(f"execution.{field}:registered_payload_envelope_required")
    ref = {"path": envelope.get("path"), "sha256": envelope.get("sha256")}
    if not _artifact_ref(ref) or ref != dict(expected_ref):
        raise ValueError(f"execution.{field}:registered_reference_mismatch")
    if envelope.get("schema_version") != expected_schema:
        raise ValueError(f"execution.{field}:schema_mismatch")
    rows = envelope.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"execution.{field}.rows:array_required")
    try:
        content_hash = _digest({"schema_version": expected_schema, "rows": rows})
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"execution.{field}:canonical_json_required") from exc
    if ref["sha256"] != content_hash:
        raise ValueError(f"execution.{field}:registered_payload_hash_mismatch")

    inputs = plan.get("inputs")
    matches = [
        item for item in inputs
        if isinstance(item, Mapping)
        and item.get("path") == ref["path"]
        and item.get("sha256") == ref["sha256"]
    ] if isinstance(inputs, list) else []
    if len(matches) != 1:
        raise ValueError(f"execution.{field}:not_uniquely_registered_in_plan")
    source = matches[0]
    if (
        source.get("role") not in {"data", "context"}
        # These execution inputs are distinct from the three portfolio
        # snapshot source kinds allowlisted by research_governance. Keep their
        # immutable-plan metadata under a separate namespace so they remain
        # hash-pinned without falsely claiming to be mark/funding snapshots.
        or source.get("economic_input_kind") != expected_kind
        or source.get("economic_input_schema") != expected_schema
        or source.get("economic_input_availability") != "available"
    ):
        raise ValueError(f"execution.{field}:registered_source_contract_mismatch")
    return rows


def _capacity_map(
    rows: Sequence[Mapping[str, Any]], symbols: set[str], clock: Sequence[datetime]
) -> dict[tuple[str, datetime], tuple[float, float]]:
    capacity: dict[tuple[str, datetime], tuple[float, float]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or set(row) != {
            "symbol", "time", "bid_capacity_usd", "ask_capacity_usd",
        }:
            raise ValueError(f"depth_capacity.rows[{index}]:fields_mismatch")
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or symbol not in symbols:
            raise ValueError(f"depth_capacity.rows[{index}].symbol:outside_registered_scope")
        stamp = _utc(row.get("time"), f"depth_capacity.rows[{index}].time")
        bid, ask = row.get("bid_capacity_usd"), row.get("ask_capacity_usd")
        if not _finite_number(bid) or float(bid) <= 0.0 or not _finite_number(ask) or float(ask) <= 0.0:
            raise ValueError(f"depth_capacity.rows[{index}]:positive_finite_capacity_required")
        key = (symbol, stamp)
        if key in capacity:
            raise ValueError("depth_capacity:duplicate_symbol_time")
        capacity[key] = (float(bid), float(ask))
    expected = {(symbol, stamp) for symbol in symbols for stamp in clock}
    if set(capacity) != expected:
        raise ValueError("depth_capacity:complete_registered_scope_grid_required")
    if list(capacity) != sorted(capacity, key=lambda key: (key[1], key[0])):
        raise ValueError("depth_capacity:rows_not_canonical")
    return capacity


def _cash_funding_map(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, datetime], tuple[str, float]]:
    events: dict[tuple[str, datetime], tuple[str, float]] = {}
    previous: tuple[str, str, str] | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or set(row) != {
            "trade_id", "symbol", "time", "cash_delta_usd",
        }:
            raise ValueError(f"actual_cash_funding.rows[{index}]:fields_mismatch")
        trade_id, symbol = row.get("trade_id"), row.get("symbol")
        if not isinstance(trade_id, str) or not trade_id.strip() or not isinstance(symbol, str) or not symbol.strip():
            raise ValueError(f"actual_cash_funding.rows[{index}]:identity_invalid")
        stamp = _utc(row.get("time"), f"actual_cash_funding.rows[{index}].time")
        cash_delta = row.get("cash_delta_usd")
        if not _finite_number(cash_delta):
            raise ValueError(f"actual_cash_funding.rows[{index}].cash_delta_usd:finite_numeric_value_required")
        key = (trade_id, stamp)
        if key in events:
            raise ValueError("actual_cash_funding:duplicate_trade_time")
        sort_key = (stamp.isoformat(), trade_id, symbol)
        if previous is not None and sort_key < previous:
            raise ValueError("actual_cash_funding:rows_not_canonical")
        previous = sort_key
        events[key] = (symbol, float(cash_delta))
    return events


def _snapshot_map(
    rows: Sequence[Mapping[str, Any]], value_key: str, label: str, symbols: set[str]
) -> dict[tuple[str, datetime], float]:
    result: dict[tuple[str, datetime], float] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label}[{index}]:object_required")
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or symbol not in symbols:
            raise ValueError(f"{label}[{index}].symbol:outside_registered_scope")
        stamp = _utc(row.get("time"), f"{label}[{index}].time")
        value = row.get(value_key)
        if not _finite_number(value) or (value_key == "mark_price" and float(value) <= 0.0):
            raise ValueError(f"{label}[{index}].{value_key}:invalid")
        key = (symbol, stamp)
        if key in result:
            raise ValueError(f"{label}:duplicate_symbol_time")
        result[key] = float(value)
    return result


def _scope_clock(plan: Mapping[str, Any], symbols: set[str]) -> tuple[list[datetime], str]:
    scope = plan.get("scope")
    if not isinstance(scope, Mapping):
        raise ValueError("plan.scope:missing")
    scope_symbols = scope.get("symbols")
    if not isinstance(scope_symbols, list) or set(scope_symbols) != symbols:
        raise ValueError("plan.scope.symbols:invalid")
    start = _utc(scope.get("start"), "plan.scope.start")
    end = _utc(scope.get("end"), "plan.scope.end")
    timeframe = scope.get("timeframe")
    delta = _FREQUENCIES.get(timeframe)
    if delta is None or start >= end or (end - start).total_seconds() % delta.total_seconds():
        raise ValueError("plan.scope:start_end_timeframe_invalid")
    count = int((end - start) / delta)
    return [start + delta * index for index in range(count + 1)], timeframe


def _not_validated(reasons: Sequence[str]) -> dict[str, Any]:
    return {
        "status": "NOT_VALIDATED",
        "replay_status": "NOT_VALIDATED",
        "model_outcome": None,
        "reasons": sorted(set(reasons)),
        "unresolved_dimensions": [
            "registered_sizing_policy", "depth_capacity_source", "market_impact_model",
            "exchange_liquidation_model", "independent_cash_timed_funding_events_artifact",
        ],
        "warnings": [
            "Missing or unverifiable registered inputs prevent an economic replay result.",
            "A successful portfolio result is not strategy quality, live eligibility, or shadow observation permission.",
        ],
    }


def replay_registered_portfolio(
    plan: Mapping[str, Any],
    ledger: Mapping[str, Any],
    mark_rows: Sequence[Mapping[str, Any]],
    funding_rows: Sequence[Mapping[str, Any]],
    expected_funding_rows: Sequence[Mapping[str, Any]],
    *,
    snapshots_comparable: bool = False,
    snapshot_reasons: Sequence[str] = (),
    allowed_candidate_ids: Sequence[str] | None = None,
    registered_artifacts_verified: bool = False,
    registered_execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay exact registered fills on one synchronous wallet timeline.

    A caller must attest that the outer execution, ledger, and snapshot artifact
    bindings were verified. The replay independently checks the embedded depth
    and cash-funding payloads against their plan-pinned canonical hashes.
    """

    reasons = list(snapshot_reasons)
    try:
        scope = plan.get("scope")
        raw_symbols = scope.get("symbols") if isinstance(scope, Mapping) else None
        if (
            not isinstance(raw_symbols, list)
            or not raw_symbols
            or any(not isinstance(symbol, str) or not symbol for symbol in raw_symbols)
            or len(set(raw_symbols)) != len(raw_symbols)
        ):
            raise ValueError("plan.scope.symbols:unique_registered_symbols_required")
        symbols = set(raw_symbols)
        if not isinstance(plan.get("candidate_id"), str) or not plan["candidate_id"]:
            raise ValueError("plan.candidate_id:nonempty_text_required")
        if not all(isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) for rows in (
            mark_rows, funding_rows, expected_funding_rows,
        )):
            raise ValueError("registered_mark_funding_snapshots:row_sequences_required")
        initial_equity, limits = _validate_limits(plan, symbols)
        clock, timeframe = _scope_clock(plan, symbols)
        if not snapshots_comparable:
            raise ValueError("registered_mark_funding_snapshots:incomplete_or_non_comparable")
        if not registered_artifacts_verified:
            raise ValueError("registered_execution_ledger_and_snapshot_artifacts:not_verified")
        if not isinstance(registered_execution, Mapping):
            raise ValueError("registered_execution_artifact:required")
        policy = _validate_policy(plan, symbols, registered_execution)
        marks = _snapshot_map(mark_rows, "mark_price", "marks", symbols)
        expected_marks = {(symbol, stamp) for symbol in symbols for stamp in clock}
        if set(marks) != expected_marks:
            raise ValueError("marks:complete_registered_scope_grid_required")

        expected_funding = _snapshot_map(
            expected_funding_rows, "funding_rate", "expected_funding_schedule", symbols
        )
        actual_funding = _snapshot_map(funding_rows, "funding_rate", "funding", symbols)
        if set(expected_funding) != set(actual_funding) or any(
            not math.isclose(actual_funding[key], expected_funding[key], rel_tol=0.0, abs_tol=1e-15)
            for key in expected_funding
        ):
            raise ValueError("funding:registered_schedule_coverage_or_rate_mismatch")
        for symbol, stamp in expected_funding:
            if not clock[0] < stamp <= clock[-1] or stamp not in clock:
                raise ValueError("expected_funding_schedule:outside_registered_mark_grid")

        depth_rows = _registered_embedded_rows(
            plan, registered_execution, field="depth_capacity_artifact", expected_ref=policy["depth_ref"],
            expected_kind=_DEPTH_KIND, expected_schema=_DEPTH_SCHEMA,
        )
        cash_ref = policy["cash_funding_ref"]
        if not _artifact_ref(cash_ref):
            raise ValueError("execution.actual_cash_timed_funding_events_artifact:registered_artifact_required")
        cash_rows = _registered_embedded_rows(
            plan, registered_execution, field="actual_cash_timed_funding_events_payload",
            expected_ref=cash_ref, expected_kind=_CASH_FUNDING_KIND,
            expected_schema=_CASH_FUNDING_SCHEMA,
        )
        capacity = _capacity_map(depth_rows, symbols, clock)
        cash_funding = _cash_funding_map(cash_rows)

        raw_trades = ledger.get("rows")
        if not isinstance(raw_trades, list) or not raw_trades:
            raise ValueError("ledger.rows:nonempty_sized_fill_list_required")
        candidate_id = plan.get("candidate_id")
        if allowed_candidate_ids is None:
            candidate_ids = {candidate_id}
        else:
            if (
                isinstance(allowed_candidate_ids, (str, bytes))
                or not isinstance(allowed_candidate_ids, Sequence)
                or not allowed_candidate_ids
                or any(not isinstance(value, str) or not value.strip() for value in allowed_candidate_ids)
                or len(set(allowed_candidate_ids)) != len(allowed_candidate_ids)
                or candidate_id not in allowed_candidate_ids
            ):
                raise ValueError("registered_portfolio_candidate_roster:invalid")
            candidate_ids = set(allowed_candidate_ids)
        positions = [
            _sized_position(row, index, candidate_ids, symbols)
            for index, row in enumerate(raw_trades)
            if isinstance(row, Mapping)
        ]
        if len(positions) != len(raw_trades):
            raise ValueError("ledger.rows:each_row_must_be_an_object")
        if len({position.trade_id for position in positions}) != len(positions):
            raise ValueError("ledger.rows:duplicate_trade_id")
        clock_set = set(clock)
        for position in positions:
            if position.entry_time not in clock_set or position.exit_time not in clock_set:
                raise ValueError(f"ledger.trade[{position.trade_id}]:fill_time_outside_mark_grid")

        expected_cash_funding: dict[tuple[str, datetime], tuple[str, float]] = {}
        for position in positions:
            for (symbol, stamp), rate in expected_funding.items():
                if symbol != position.symbol or not position.entry_time < stamp <= position.exit_time:
                    continue
                amount = (
                    -position.direction * position.quantity * marks[(symbol, stamp)] * rate
                )
                expected_cash_funding[(position.trade_id, stamp)] = (symbol, amount)
        if set(cash_funding) != set(expected_cash_funding):
            raise ValueError("actual_cash_funding:coverage_differs_from_expected_schedule")
        for key, (symbol, amount) in expected_cash_funding.items():
            observed_symbol, observed_amount = cash_funding[key]
            if observed_symbol != symbol or not math.isclose(
                observed_amount, amount, rel_tol=1e-9, abs_tol=1e-6,
            ):
                raise ValueError("actual_cash_funding:amount_or_symbol_does_not_reconcile")

        return _replay_path(
            positions, marks, capacity, cash_funding, expected_funding, clock, timeframe,
            initial_equity, limits, policy,
        )
    except (TypeError, ValueError, OverflowError, KeyError) as exc:
        reasons.append(str(exc) or "registered_portfolio_replay:invalid_input")
        return _not_validated(reasons)


def _replay_path(
    positions: Sequence[SizedPosition],
    marks: Mapping[tuple[str, datetime], float],
    capacity: Mapping[tuple[str, datetime], tuple[float, float]],
    cash_funding: Mapping[tuple[str, datetime], tuple[str, float]],
    expected_funding: Mapping[tuple[str, datetime], float],
    clock: Sequence[datetime],
    timeframe: str,
    initial_equity: float,
    limits: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    execution = policy
    sizing = execution["sizing"]
    leverage_by_symbol = execution["leverage"]
    costs = execution["costs"]
    liquidation_model = execution["liquidation"]
    impact_model = execution["impact"]
    max_participation_pct = float(impact_model["max_participation_pct"])
    by_entry: dict[datetime, list[SizedPosition]] = {}
    by_exit: dict[datetime, list[SizedPosition]] = {}
    funding_by_time: dict[datetime, list[tuple[SizedPosition, float]]] = {}
    for position in positions:
        by_entry.setdefault(position.entry_time, []).append(position)
        by_exit.setdefault(position.exit_time, []).append(position)
        for (symbol, stamp), _rate in expected_funding.items():
            if symbol == position.symbol and position.entry_time < stamp <= position.exit_time:
                funding_by_time.setdefault(stamp, []).append(
                    (position, cash_funding[(position.trade_id, stamp)][1])
                )

    wallet = initial_equity
    peak = initial_equity
    cumulative_funding_debit = 0.0
    opened: dict[str, SizedPosition] = {}
    event_path: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    fee_total = math.fsum(p.entry_fee_usd + p.exit_fee_usd for p in positions)
    reserve_total = math.fsum(p.close_cost_reserve_usd for p in positions)
    funding_cash_total = 0.0
    impact_cost_total = 0.0
    capacity_usage: dict[tuple[str, datetime, str], float] = {}
    liquidation_stress: list[dict[str, Any]] = []

    def current_metrics(stamp: datetime) -> dict[str, Any]:
        unrealized = margin = maintenance = gross = open_risk = 0.0
        risk_by_symbol: dict[str, float] = {}
        risk_by_side: dict[str, float] = {}
        position_marks = []
        for trade_id in sorted(opened):
            position = opened[trade_id]
            price = marks[(position.symbol, stamp)]
            notional = price * position.quantity
            unrealized += position.direction * position.quantity * (price - position.entry_price)
            margin += notional / position.leverage
            maintenance += notional * float(limits["maintenance_rates"][position.symbol])
            gross += notional
            risk = (
                max(0.0, position.direction * (price - position.stop_price))
                * position.quantity + position.close_cost_reserve_usd
            )
            open_risk += risk
            risk_by_symbol[position.symbol] = risk_by_symbol.get(position.symbol, 0.0) + risk
            risk_by_side[position.side] = risk_by_side.get(position.side, 0.0) + risk
            position_marks.append({
                "trade_id": trade_id, "candidate_id": position.candidate_id,
                "symbol": position.symbol, "side": position.side,
                "quantity": position.quantity, "mark_price": price,
            })
        equity = wallet + unrealized
        return {
            "wallet": wallet, "equity": equity, "unrealized": unrealized,
            "margin": margin, "maintenance": maintenance, "gross": gross,
            "open_risk": open_risk, "risk_by_symbol": risk_by_symbol,
            "risk_by_side": risk_by_side, "position_marks": position_marks,
        }

    def record(stamp: datetime, stage: str) -> dict[str, Any]:
        nonlocal peak
        values = current_metrics(stamp)
        equity = values["equity"]
        peak = max(peak, equity)
        drawdown = (peak - equity) / peak * 100.0 if peak > 0.0 else 100.0
        margin_pct = values["margin"] / equity * 100.0 if equity > 0.0 else 10000.0
        gross_pct = values["gross"] / equity * 100.0 if equity > 0.0 else 10000.0
        maintenance_pct = values["maintenance"] / equity * 100.0 if equity > 0.0 else 10000.0
        funding_debit_pct = cumulative_funding_debit / initial_equity * 100.0
        open_risk_pct = values["open_risk"] / equity * 100.0 if equity > 0.0 else 10000.0
        problems: list[str] = []
        if equity <= 0.0:
            problems.append("WALLET_INSOLVENCY")
        if opened and equity <= values["maintenance"]:
            problems.append("LIQUIDATION_STRESS_TRIGGERED")
        if drawdown > float(limits["max_drawdown_pct"]):
            problems.append("DRAWDOWN_LIMIT_BREACH")
        if margin_pct > float(limits["max_margin_pct"]):
            problems.append("MARGIN_LIMIT_BREACH")
        if gross_pct > float(limits["max_gross_exposure_pct"]):
            problems.append("GROSS_EXPOSURE_LIMIT_BREACH")
        if maintenance_pct > float(limits["max_maintenance_utilization_pct"]):
            problems.append("MAINTENANCE_UTILIZATION_LIMIT_BREACH")
        if funding_debit_pct > float(limits["max_funding_debit_pct"]):
            problems.append("FUNDING_DEBIT_LIMIT_BREACH")
        if (
            values["open_risk"] > max(equity, 0.0) * float(limits["global_risk_pct"]) / 100.0
            or any(v > max(equity, 0.0) * float(limits["symbol_risk_pct"]) / 100.0 for v in values["risk_by_symbol"].values())
            or any(v > max(equity, 0.0) * float(limits["direction_risk_pct"]) / 100.0 for v in values["risk_by_side"].values())
        ):
            problems.append("OPEN_RISK_LIMIT_BREACH")
        if problems:
            violations.append({"time": _iso(stamp), "stage": stage, "reasons": problems})
        row = {
            "time": _iso(stamp), "stage": stage, "wallet": wallet,
            "equity": equity, "unrealized_pnl_usd": values["unrealized"],
            "margin": values["margin"], "maintenance": values["maintenance"],
            "gross_notional_usd": values["gross"], "open_risk": values["open_risk"],
            "drawdown_pct": drawdown, "exposure_pct": margin_pct,
            "gross_exposure_pct": gross_pct,
            "maintenance_utilization_pct": maintenance_pct,
            "cumulative_funding_debit_pct": funding_debit_pct,
            "open_risk_pct": open_risk_pct, "open_positions": len(opened),
            "position_marks": values["position_marks"],
        }
        event_path.append(row)
        return row

    def book_order(
        position: SizedPosition, stamp: datetime, *, is_entry: bool,
        price: float, fee_usd: float, order_notional: float,
    ) -> float:
        nonlocal impact_cost_total
        # A buy consumes ask capacity; a sell consumes bid capacity.
        is_buy = (position.side == "LONG") == is_entry
        book_side = "ask" if is_buy else "bid"
        bid_capacity, ask_capacity = capacity[(position.symbol, stamp)]
        available = ask_capacity if book_side == "ask" else bid_capacity
        key = (position.symbol, stamp, book_side)
        used = capacity_usage.get(key, 0.0)
        participation = (used + order_notional) / available * 100.0
        if participation > max_participation_pct + 1e-10:
            violations.append({
                "time": _iso(stamp), "stage": "capacity",
                "reasons": ["DEPTH_CAPACITY_LIMIT_BREACH"],
                "trade_id": position.trade_id, "book_side": book_side,
                "participation_pct": participation,
                "max_participation_pct": max_participation_pct,
            })
        capacity_usage[key] = used + order_notional
        impact_bps = min(
            float(impact_model["max_impact_bps"]),
            participation * float(impact_model["impact_bps_per_1pct"]),
        )
        impact_usd = order_notional * impact_bps / 10000.0
        impact_cost_total += impact_usd
        return fee_usd + impact_usd

    def validate_trade_costs(position: SizedPosition) -> None:
        expected_entry_fee = position.quantity * position.entry_price * float(costs["entry_fee_bps"]) / 10000.0
        expected_exit_fee = position.quantity * position.exit_price * float(costs["exit_fee_bps"]) / 10000.0
        expected_reserve = position.quantity * position.entry_price * float(costs["close_cost_reserve_bps"]) / 10000.0
        for label, actual, expected in (
            ("entry_fee_usd", position.entry_fee_usd, expected_entry_fee),
            ("exit_fee_usd", position.exit_fee_usd, expected_exit_fee),
            ("close_cost_reserve_usd", position.close_cost_reserve_usd, expected_reserve),
        ):
            if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError(f"ledger.trade[{position.trade_id}].{label}:does_not_match_registered_cost_policy")
        expected_leverage = float(leverage_by_symbol[position.symbol])
        if not math.isclose(position.leverage, expected_leverage, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"ledger.trade[{position.trade_id}].leverage:does_not_match_registered_policy")

    def check_liquidation_stress(stamp: datetime, *, evaluation_stage: str) -> None:
        """Check the aggregate wallet after marks and every exposure increase."""
        if not opened:
            return
        values = current_metrics(stamp)
        stress_fee = values["gross"] * float(liquidation_model["liquidation_fee_bps"]) / 10000.0
        stress_slippage = values["gross"] * float(liquidation_model["liquidation_slippage_bps"]) / 10000.0
        stress_equity = values["equity"] - stress_fee - stress_slippage
        if stress_equity <= values["maintenance"]:
            liquidation_stress.append({
                "time": _iso(stamp), "evaluation_stage": evaluation_stage,
                "equity_before_costs_usd": values["equity"],
                "maintenance_usd": values["maintenance"],
                "liquidation_fee_stress_usd": stress_fee,
                "liquidation_slippage_stress_usd": stress_slippage,
                "stressed_equity_usd": stress_equity,
            })
            violations.append({
                "time": _iso(stamp), "stage": "liquidation_stress",
                "evaluation_stage": evaluation_stage,
                "reasons": ["EXCHANGE_LIQUIDATION_STRESS_BREACH"],
            })

    def expected_quantity(position: SizedPosition, stamp: datetime, equity: float) -> float:
        stop_distance = abs(position.entry_price - position.stop_price)
        risk_quantity = equity * float(sizing["risk_per_trade_pct"]) / 100.0 / stop_distance
        notional_quantity = (
            equity * float(sizing["max_notional_pct_equity"]) / 100.0 / position.entry_price
        )
        is_buy = position.side == "LONG"
        book_side = "ask" if is_buy else "bid"
        bid_capacity, ask_capacity = capacity[(position.symbol, stamp)]
        depth = ask_capacity if book_side == "ask" else bid_capacity
        used = capacity_usage.get((position.symbol, stamp, book_side), 0.0)
        remaining_capacity = max(0.0, depth * max_participation_pct / 100.0 - used)
        capacity_quantity = remaining_capacity / position.entry_price
        unsnapped = min(risk_quantity, notional_quantity, capacity_quantity)
        step = float(sizing["quantity_step_by_symbol"][position.symbol])
        return math.floor(unsnapped / step + 1e-12) * step

    for stamp in clock:
        # Exact cash events settle before same-clock exits and entries. A newly
        # opened position cannot receive funding at its entry timestamp.
        for position, amount in sorted(funding_by_time.get(stamp, []), key=lambda item: item[0].trade_id):
            if position.trade_id in opened:
                wallet += amount
                funding_cash_total += amount
                if amount < 0.0:
                    cumulative_funding_debit += -amount
        pre_exit = record(stamp, "pre_exit")

        # Cross-wallet maintenance is evaluated from simultaneous marks and
        # every concurrent position. It is a declared liquidation stress model;
        # a trigger is a hard failure and does not invent an exchange fill.
        check_liquidation_stress(stamp, evaluation_stage="pre_exit")

        # A marked stop touch is explicitly a hard failure. No synthetic stop
        # price is substituted for the registered exit fill.
        breached = [
            position.trade_id for position in opened.values()
            if (position.side == "LONG" and marks[(position.symbol, stamp)] <= position.stop_price)
            or (position.side == "SHORT" and marks[(position.symbol, stamp)] >= position.stop_price)
        ]
        if breached:
            violations.append({
                "time": _iso(stamp), "stage": "stop_check",
                "reasons": ["STOP_BREACH_NO_SYNTHETIC_FILL"],
                "stop_breach_trade_ids": sorted(breached),
            })

        # Exits occur before entries at a shared clock. Capacity and impact are
        # charged against the same symbol/side depth budget as other orders.
        for position in sorted(by_exit.get(stamp, []), key=lambda item: item.trade_id):
            if position.trade_id not in opened:
                continue
            fee_and_impact = book_order(
                position, stamp, is_entry=False, price=position.exit_price,
                fee_usd=position.exit_fee_usd,
                order_notional=position.exit_price * position.quantity,
            )
            wallet += (
                position.direction * position.quantity * (position.exit_price - position.entry_price)
                - fee_and_impact
            )
            del opened[position.trade_id]
        record(stamp, "post_exit")

        for position in sorted(by_entry.get(stamp, []), key=lambda item: item.trade_id):
            validate_trade_costs(position)
            metrics = current_metrics(stamp)
            computed_qty = expected_quantity(position, stamp, metrics["equity"])
            if not math.isclose(position.quantity, computed_qty, rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError(
                    f"ledger.trade[{position.trade_id}].quantity:does_not_match_registered_shared_wallet_sizing"
                )
            fee_and_impact = book_order(
                position, stamp, is_entry=True, price=position.entry_price,
                fee_usd=position.entry_fee_usd,
                order_notional=position.entry_price * position.quantity,
            )
            wallet -= fee_and_impact
            opened[position.trade_id] = position
            record(stamp, "post_entry")
            # Evaluate immediately after each position is added. The initial
            # pre-exit stress check at this clock ran before this exposure
            # existed and cannot stand in for this post-entry check.
            check_liquidation_stress(stamp, evaluation_stage="post_entry")

    if opened:
        raise ValueError("ledger:open_positions_remain_after_registered_scope")
    if not event_path:
        raise ValueError("registered_portfolio_replay:event_path_empty")

    final_path_by_time = {row["time"]: row for row in event_path}
    final_path = [final_path_by_time[_iso(stamp)] for stamp in clock]
    max_bar_drawdown = 0.0
    bar_peak = initial_equity
    for row in final_path:
        bar_peak = max(bar_peak, row["equity"])
        max_bar_drawdown = max(
            max_bar_drawdown,
            (bar_peak - row["equity"]) / bar_peak * 100.0 if bar_peak > 0.0 else 100.0,
        )
    max_drawdown = max((row["drawdown_pct"] for row in event_path), default=0.0)
    max_margin = max((row["exposure_pct"] for row in event_path), default=0.0)
    max_gross = max((row["gross_exposure_pct"] for row in event_path), default=0.0)
    max_maintenance = max((row["maintenance_utilization_pct"] for row in event_path), default=0.0)
    max_open_risk = max((row["open_risk_pct"] for row in event_path), default=0.0)
    max_funding = max((row["cumulative_funding_debit_pct"] for row in event_path), default=0.0)
    passed = not violations
    return {
        "status": "PASS" if passed else "FAIL",
        "replay_status": "PASS" if passed else "FAIL",
        "model_outcome": "ALL_REGISTERED_PORTFOLIO_LIMITS_PASSED" if passed else "PORTFOLIO_LIMIT_OR_STRESS_BREACH",
        "method": "registered_common_wallet_economic_replay_v1",
        "scope": "registered_sized_fills_with_depth_capacity_and_liquidation_stress",
        "mark_frequency": timeframe,
        "initial_equity_usd": initial_equity,
        "final_equity_usd": wallet,
        "realized_pnl_usd": wallet - initial_equity,
        "total_entry_exit_fees_usd": fee_total,
        "close_cost_reserve_usd": reserve_total,
        "market_impact_cost_usd": impact_cost_total,
        "funding_cash_delta_usd": funding_cash_total,
        "max_drawdown_pct": max_drawdown,
        "max_bar_end_drawdown_pct": max_bar_drawdown,
        "max_margin_pct": max_margin,
        "max_gross_exposure_pct": max_gross,
        "max_maintenance_utilization_pct": max_maintenance,
        "max_open_risk_pct": max_open_risk,
        "max_funding_debit_pct": max_funding,
        "mark_path": final_path,
        "event_path": event_path,
        "violations": violations,
        "liquidation_stress": liquidation_stress,
        "capacity_model": "linear_depth_participation_v1",
        "liquidation_model": "cross_margin_liquidation_stress_v1",
        "economic_input_artifacts": {
            "depth_capacity": dict(policy["depth_ref"]),
            "actual_cash_timed_funding": dict(policy["cash_funding_ref"]),
        },
        "unresolved_dimensions": [],
        "warnings": [
            "A successful result means this registered portfolio replay met its declared models and limits; it is not strategy quality or shadow admission.",
            "The liquidation result is a registered stress model, not an exchange simulator certification.",
        ],
    }


__all__ = ["SizedPosition", "replay_registered_portfolio"]
