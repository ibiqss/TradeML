"""Deterministic raw-bar timing and setup-mask control replays.

This module is a computation primitive only. It does not assess scientific
validity or grant any research, gate, or observation status.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from typing import Any

import numpy as np
import pandas as pd

from analysis.strategy_factory.backtrader_reference_strategy import run_engine


_MASK_HASH_ALGORITHM = "sha256_canonical_setup_mask_v1"
_RAW_HASH_ALGORITHM = "sha256_canonical_raw_price_context_v2"
_SAMPLING_ALGORITHM = "sha256_ranked_raw_bar_clock_without_replacement_v1"
_RAW_PRICE_CONTEXT_COLUMNS = (
    "open", "high", "low", "close", "volume", "oi6", "shock",
    "context_available",
)
_MAX_EXTRA_LATENCY_BARS = 24
_MAX_RANDOM_RUNS = 1000


def _require_exact_positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive exact int")
    return value


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_number(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


def _mask_bits(frame: pd.DataFrame) -> list[int]:
    # run_engine has already validated that setup contains only 0/1 states.
    return [int(bool(value)) for value in frame["setup"].tolist()]


def available_setup_counts_by_symbol(
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, int]:
    """Count candidate setups that are actionable with available required context.

    A setup on a context-unavailable bar remains in the full decision mask as
    a blocked diagnostic, but is not part of the eligible random-control
    event count. Missing availability masks are legacy all-available frames.
    """
    counts: dict[str, int] = {}
    for symbol, frame in frames.items():
        available = (
            frame["context_available"].astype(bool).tolist()
            if "context_available" in frame.columns
            else [True] * len(frame)
        )
        counts[symbol] = sum(
            setup and context_ok
            for setup, context_ok in zip(_mask_bits(frame), available, strict=True)
        )
    return counts


def _setup_mask_hashes(frames: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    by_symbol: dict[str, str] = {}
    for symbol in sorted(frames):
        frame = frames[symbol]
        payload = {
            "algorithm": _MASK_HASH_ALGORITHM,
            "symbol": symbol,
            "bar_open_utc": [stamp.isoformat() for stamp in frame.index],
            "setup_mask": _mask_bits(frame),
        }
        by_symbol[symbol] = _canonical_hash(payload)
    aggregate = _canonical_hash({
        "algorithm": _MASK_HASH_ALGORITHM,
        "by_symbol": [{"symbol": symbol, "hash": by_symbol[symbol]} for symbol in sorted(by_symbol)],
    })
    return {"aggregate": aggregate, "by_symbol": by_symbol}


def _raw_price_context_hash(frames: Mapping[str, pd.DataFrame]) -> str:
    """Hash timestamps and engine-consumed raw OHLCV/context, excluding setup."""
    hasher = hashlib.sha256()
    hasher.update(_RAW_HASH_ALGORITHM.encode("ascii"))
    for symbol in sorted(frames):
        frame = frames[symbol]
        encoded_symbol = symbol.encode("utf-8")
        hasher.update(len(encoded_symbol).to_bytes(4, "big"))
        hasher.update(encoded_symbol)
        # DatetimeIndex.asi8 is expressed in the index's current storage unit
        # (ns/us/ms/s, depending on how it was constructed). Canonicalize to
        # nanoseconds so equivalent UTC clocks have the same provenance hash.
        normalized_index = frame.index.as_unit("ns")
        hasher.update(len(normalized_index).to_bytes(8, "big"))
        hasher.update(np.asarray(normalized_index.asi8, dtype="<i8").tobytes())
        for column in _RAW_PRICE_CONTEXT_COLUMNS:
            hasher.update(column.encode("ascii"))
            if column == "context_available":
                values = (
                    frame[column].to_numpy(dtype=np.uint8)
                    if column in frame
                    else np.ones(len(frame), dtype=np.uint8)
                )
                hasher.update(values.tobytes())
            else:
                values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype="<f8")
                hasher.update(values.tobytes())
    return hasher.hexdigest()


def _maximum_horizon(engine_config: Mapping[str, Any], symbol: str) -> int:
    horizon = int(engine_config.get("horizon", 96))
    extensions = engine_config.get("extensions")
    if isinstance(extensions, Mapping):
        rule = extensions.get(symbol)
        if isinstance(rule, Mapping):
            horizon = max(horizon, int(rule["horizon"]))
    return horizon


def _eligible_clock(
    frames: Mapping[str, pd.DataFrame], engine_config: Mapping[str, Any]
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Return indices that can finish the longest configured lifecycle.

    Eligibility uses each raw bar clock, the registered context-availability
    mask, and static execution configuration. Signal bars in the tail are
    excluded when the delay/horizon and broker completion cannot fit before
    the end of that symbol's supplied frame. A close exit needs a following
    bar for its broker notification; `next_open` needs a following bar to fill.
    """
    delay = int(engine_config.get("delay", 0))
    exit_extra = 1
    eligible: dict[str, list[int]] = {}
    counts: dict[str, int] = {}
    for symbol in sorted(frames):
        frame = frames[symbol]
        required_after_signal = delay + _maximum_horizon(engine_config, symbol) + exit_extra
        context_available = (
            frame["context_available"].to_numpy(dtype=bool)
            if "context_available" in frame.columns
            else np.ones(len(frame), dtype=bool)
        )
        eligible[symbol] = [
            index
            for index in range(max(0, len(frame) - required_after_signal))
            if context_available[index]
        ]
        counts[symbol] = len(eligible[symbol])
    return eligible, counts


def _rank_key(seed: int, run_index: int, symbol: str, stamp: str) -> bytes:
    # Decimal seed encoding and the fixed field layout make this independent of
    # Python's hash randomization and standard-library RNG implementation.
    payload = {
        "algorithm": _SAMPLING_ALGORITHM,
        "plan_seed": str(seed),
        "run_index": run_index,
        "symbol": symbol,
        "bar_open_utc": stamp,
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")).digest()


def _rank_keys(seed: int, run_index: int, symbol: str, stamps) -> list[bytes]:
    """``[_rank_key(seed, run_index, symbol, s) for s in stamps]``: only the stamp varies in the canonical payload."""
    marker = "@@bar_open_utc@@"
    template = json.dumps({
        "algorithm": _SAMPLING_ALGORITHM,
        "plan_seed": str(seed),
        "run_index": run_index,
        "symbol": symbol,
        "bar_open_utc": marker,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if template.count(marker) != 1:
        return [_rank_key(seed, run_index, symbol, stamp) for stamp in stamps]
    head, tail = template.split('"' + marker + '"')
    keys = []
    for stamp in stamps:
        # Printable ASCII without quotes/backslashes needs no JSON escaping; anything else takes the encoder.
        plain = stamp.isascii() and stamp.isprintable() and '"' not in stamp and "\\" not in stamp
        text = '"' + stamp + '"' if plain else json.dumps(stamp, ensure_ascii=False)
        keys.append(hashlib.sha256((head + text + tail).encode("utf-8")).digest())
    return keys


def _sample_setup_indices(index, eligible, count, symbol, *, seed: int, run_index: int, clock_stamps=None) -> set[int]:
    """Positions of the ``count`` eligible bars ranked first for this seed/run (the sampled setups).

    ``clock_stamps`` may carry the precomputed ``index[position].isoformat()`` of every eligible position.
    """
    if clock_stamps is None:
        clock_stamps = [index[position].isoformat() for position in eligible]
    keys = _rank_keys(seed, run_index, symbol, clock_stamps)
    ranked = sorted(zip(keys, clock_stamps, eligible))
    return {position for _key, _stamp, position in ranked[:count]}


def _sample_setup_frames(
    frames: Mapping[str, pd.DataFrame],
    eligible_indices: Mapping[str, list[int]],
    setup_counts: Mapping[str, int],
    *,
    seed: int,
    run_index: int,
) -> dict[str, pd.DataFrame]:
    sampled_frames: dict[str, pd.DataFrame] = {}
    for symbol in sorted(frames):
        source = frames[symbol]
        selected = _sample_setup_indices(source.index, eligible_indices[symbol], setup_counts[symbol], symbol,
                                         seed=seed, run_index=run_index)
        sampled = source.copy(deep=True)
        sampled["setup"] = [int(index in selected) for index in range(len(source))]
        sampled_frames[symbol] = sampled
    return sampled_frames


def _unfinished_details(result: Mapping[str, Any]) -> dict[str, Any] | None:
    unfinished = result.get("unfinished")
    if not isinstance(unfinished, Mapping):
        return {"malformed_unfinished_state": True}
    required = {"open", "pending", "broker_positions"}
    if not required.issubset(unfinished):
        return {"malformed_unfinished_state": True, "missing_fields": sorted(required - set(unfinished))}
    open_positions = unfinished.get("open")
    pending_entries = unfinished.get("pending")
    broker_positions = unfinished.get("broker_positions")
    if open_positions or pending_entries or broker_positions:
        return {
            "open": list(open_positions or []),
            "pending": list(pending_entries or []),
            "broker_positions": dict(broker_positions or {}),
        }
    return None


def _compact_engine_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep replay evidence bounded while committing to the full engine output.

    A raw-bar null run has one decision per symbol/bar. Persisting all those
    rows for every replicate scales as bars × runs and can exhaust memory. The
    canonical full-result hash commits to those rows; closed trade rows and
    trace counts/hashes remain available for compact downstream verification.
    A gate must still recompute the replay from its registered inputs before
    treating this summary as evidence.
    """
    trades = result.get("trades")
    decisions = result.get("decisions")
    events = result.get("events")
    orders = result.get("orders")
    if not all(isinstance(rows, list) for rows in (trades, decisions, events, orders)):
        raise ValueError("raw-control engine returned a malformed trace")
    return {
        "engine_input_hash": result.get("engine_input_hash"),
        "engine_result_hash": _canonical_hash(dict(result)),
        "decision_count": len(decisions),
        "decision_rows_hash": _canonical_hash(decisions),
        "event_count": len(events),
        "event_rows_hash": _canonical_hash(events),
        "order_count": len(orders),
        "order_rows_hash": _canonical_hash(orders),
        "trades": trades,
        "unfinished": result.get("unfinished"),
        "broker_gross_cash_pnl": result.get("broker_gross_cash_pnl"),
        "reconstructed_gross_cash_pnl": result.get("reconstructed_gross_cash_pnl"),
        "broker_cash_match": result.get("broker_cash_match"),
    }


def _scenario(
    frames: Mapping[str, pd.DataFrame],
    config: Mapping[str, Any],
    *,
    name: str,
    reasons: list[dict[str, Any]],
) -> dict[str, Any]:
    result = run_engine(frames, **dict(config))
    unfinished = _unfinished_details(result)
    if unfinished is not None:
        reasons.append({"code": "UNFINISHED_LIFECYCLE", "scenario": name, "details": unfinished})
    if result.get("broker_cash_match") is False:
        reasons.append({"code": "BROKER_CASH_MISMATCH", "scenario": name})
    return {
        "engine_config": dict(config),
        "setup_mask_hashes": _setup_mask_hashes(frames),
        "result": _compact_engine_result(result),
    }


def replay_registered_controls(
    frames: Mapping[str, pd.DataFrame],
    engine_config: Mapping[str, Any],
    plan_seed: int,
    extra_latency_bars: int,
    random_runs: int,
) -> dict[str, Any]:
    """Run base, delayed-entry, and seeded raw-bar setup-mask controls.

    Candidate counts are taken from the supplied setup masks. Each null run
    places that many setups uniformly without replacement per symbol on the
    symbol's eligible raw bar clock. No event returns, outcomes, or fabricated
    trade rows enter sampling; every scenario is executed by ``run_engine``.
    """
    if type(plan_seed) is not int:
        raise ValueError("plan_seed must be an exact int")
    latency = _require_exact_positive_int(extra_latency_bars, "extra_latency_bars")
    run_count = _require_exact_positive_int(random_runs, "random_runs")
    if latency > _MAX_EXTRA_LATENCY_BARS:
        raise ValueError(f"extra_latency_bars must be <= {_MAX_EXTRA_LATENCY_BARS}")
    if run_count > _MAX_RANDOM_RUNS:
        raise ValueError(f"random_runs must be <= {_MAX_RANDOM_RUNS}")
    if not isinstance(engine_config, Mapping):
        raise ValueError("engine_config must be a mapping")

    exact_frames = dict(frames) if isinstance(frames, Mapping) else frames
    base_config = dict(engine_config)
    reasons: list[dict[str, Any]] = []

    # The shared engine owns exact symbol, frame, and configuration validation.
    base = _scenario(exact_frames, base_config, name="base", reasons=reasons)
    shifted_config = dict(base_config)
    shifted_config["delay"] = int(base_config.get("delay", 0)) + latency
    shifted = _scenario(exact_frames, shifted_config, name="shifted_entry", reasons=reasons)

    # At this point run_engine has validated the non-empty symbol set and all
    # required columns/types, so mask counts can be read without weakening its
    # input contract.
    setup_counts = available_setup_counts_by_symbol(exact_frames)
    eligible_indices, eligible_counts = _eligible_clock(exact_frames, base_config)
    infeasible = [
        {"code": "NO_FEASIBLE_RANDOM_PLACEMENTS", "symbol": symbol,
         "candidate_setup_count": setup_counts[symbol], "eligible_bar_count": eligible_counts[symbol]}
        for symbol in sorted(exact_frames)
        if setup_counts[symbol] > eligible_counts[symbol]
    ]
    reasons.extend(infeasible)

    raw_hash = _raw_price_context_hash(exact_frames)
    random_results: list[dict[str, Any]] = []
    if not infeasible:
        for run_index in range(run_count):
            mask_frames = _sample_setup_frames(
                exact_frames,
                eligible_indices,
                setup_counts,
                seed=plan_seed,
                run_index=run_index,
            )
            scenario = _scenario(
                mask_frames,
                base_config,
                name=f"random_{run_index}",
                reasons=reasons,
            )
            random_results.append({
                "run_index": run_index,
                "setup_counts_by_symbol": dict(setup_counts),
                "setup_mask_hashes": scenario["setup_mask_hashes"],
                "result": scenario["result"],
            })

    return {
        "schema_version": "registered_raw_control_replay_v1",
        "status": "NON_COMPARABLE" if reasons else "COMPARABLE",
        "scientific_status": "NOT_ASSESSED",
        "reasons": reasons,
        "plan_seed": plan_seed,
        "extra_latency_bars": latency,
        "random_runs_requested": run_count,
        "random_runs_completed": len(random_results),
        "engine_config": base_config,
        "raw_price_context_hash": raw_hash,
        "sampling": {
            "algorithm": _SAMPLING_ALGORITHM,
            "setup_mask_hash_algorithm": _MASK_HASH_ALGORITHM,
            "seed_derivation": "SHA-256 over plan_seed, zero-based run index, symbol, and eligible UTC bar timestamp",
            "selection": "lowest SHA-256 ranks, sampled without replacement independently per symbol",
            "eligible_clock_rule": (
                "raw bar timestamps with enough subsequent bars for configured delay, longest configured horizon, "
                "and engine completion (close-exit notification or next_open fill)"
            ),
            "eligible_bar_counts_by_symbol": eligible_counts,
            "candidate_setup_counts_by_symbol": setup_counts,
        },
        "base": base,
        "shifted_entry": shifted,
        "random_runs": random_results,
    }


def validate_control_replay_payload(
    payload: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    expected_engine_config: Mapping[str, Any],
    actual_engine_input_hash: str,
    decision_count: int,
    setup_counts_by_symbol: Mapping[str, int],
    trusted_eligible_bar_counts_by_symbol: Mapping[str, int],
    trial_seed: int,
    plan_contract_hash: str,
) -> None:
    """Validate the structural/provenance envelope, not scientific validity.

    Report-level timing/random gates must independently recompute this replay
    from registered prepared inputs. This check only prevents malformed or
    cross-trial control payloads from being accepted as registered execution
    artifacts.
    """
    if not isinstance(payload, Mapping) or payload.get("schema_version") != "registered_raw_control_replay_v1":
        raise ValueError("registered raw-control replay payload schema is missing")
    if payload.get("scientific_status") != "NOT_ASSESSED":
        raise ValueError("raw-control replay cannot declare scientific acceptance")
    expected_metadata = {
        "plan_seed": contract.get("seed"),
        "extra_latency_bars": contract.get("extra_latency_bars"),
        "random_runs_requested": contract.get("random_runs"),
        "source_window_id": contract.get("source_window_id"),
        "implementation_artifact": contract.get("implementation_artifact"),
        "trial_seed": trial_seed,
        "plan_contract_hash": plan_contract_hash,
    }
    if "frames_serializer_artifact" in contract:
        expected_metadata["frames_serializer_artifact"] = contract["frames_serializer_artifact"]
    if any(payload.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("raw-control replay metadata differs from its preregistered contract")
    if payload.get("status") not in {"COMPARABLE", "NON_COMPARABLE"}:
        raise ValueError("raw-control replay status is invalid")
    reasons = payload.get("reasons")
    if not isinstance(reasons, list) or (payload["status"] == "COMPARABLE") != (not reasons):
        raise ValueError("raw-control replay comparability status disagrees with its reasons")
    raw_hash = payload.get("raw_price_context_hash")
    if not isinstance(raw_hash, str) or len(raw_hash) != 64 or any(ch not in "0123456789abcdef" for ch in raw_hash):
        raise ValueError("raw-control replay raw-price hash is malformed")
    if (
        type(payload.get("random_runs_completed")) is not int
        or not isinstance(payload.get("random_runs"), list)
        or payload["random_runs_completed"] != len(payload["random_runs"])
    ):
        raise ValueError("raw-control replay completed-run count disagrees with results")
    if payload.get("random_runs_completed", 0) > contract["random_runs"]:
        raise ValueError("raw-control replay exceeds its preregistered run budget")
    if payload["status"] == "COMPARABLE" and payload["random_runs_completed"] != contract["random_runs"]:
        raise ValueError("comparable raw-control replay must complete its full preregistered run count")

    sampling = payload.get("sampling")
    symbols = set(setup_counts_by_symbol)
    candidate_counts = sampling.get("candidate_setup_counts_by_symbol") if isinstance(sampling, Mapping) else None
    eligible_counts = sampling.get("eligible_bar_counts_by_symbol") if isinstance(sampling, Mapping) else None
    if (
        not isinstance(sampling, Mapping)
        or sampling.get("algorithm") != _SAMPLING_ALGORITHM
        or sampling.get("setup_mask_hash_algorithm") != _MASK_HASH_ALGORITHM
        or not isinstance(candidate_counts, Mapping)
        or set(candidate_counts) != symbols
        or not isinstance(eligible_counts, Mapping)
        or set(eligible_counts) != symbols
    ):
        raise ValueError("raw-control replay sampling metadata differs from the registered signal trace")
    if any(type(count) is not int or count < 0 for count in setup_counts_by_symbol.values()):
        raise ValueError("registered signal setup counts are malformed")
    if (
        not isinstance(trusted_eligible_bar_counts_by_symbol, Mapping)
        or set(trusted_eligible_bar_counts_by_symbol) != symbols
        or any(
            type(count) is not int or count < 0
            for count in trusted_eligible_bar_counts_by_symbol.values()
        )
    ):
        raise ValueError("trusted raw-bar eligibility counts are malformed")
    if any(type(count) is not int or count < 0 for count in candidate_counts.values()):
        raise ValueError("raw-control replay candidate setup counts are malformed")
    if dict(candidate_counts) != dict(setup_counts_by_symbol):
        raise ValueError("raw-control replay candidate setup counts disagree with registered signals")
    if any(type(count) is not int or count < 0 for count in eligible_counts.values()):
        raise ValueError("raw-control replay eligible-bar counts are malformed")
    if dict(eligible_counts) != dict(trusted_eligible_bar_counts_by_symbol):
        raise ValueError("raw-control eligible-bar counts disagree with verified raw frames")

    expected_infeasible = {
        symbol for symbol in symbols
        if setup_counts_by_symbol[symbol] > trusted_eligible_bar_counts_by_symbol[symbol]
    }
    declared_infeasible: dict[str, tuple[int, int]] = {}
    for reason in reasons:
        if not isinstance(reason, Mapping) or not isinstance(reason.get("code"), str):
            raise ValueError("raw-control replay contains a malformed reason")
        if reason.get("code") != "NO_FEASIBLE_RANDOM_PLACEMENTS":
            continue
        symbol = reason.get("symbol")
        candidate_count = reason.get("candidate_setup_count")
        eligible_count = reason.get("eligible_bar_count")
        if (
            not isinstance(symbol, str)
            or symbol not in symbols
            or symbol in declared_infeasible
            or type(candidate_count) is not int
            or type(eligible_count) is not int
            or candidate_count != setup_counts_by_symbol[symbol]
            or eligible_count != trusted_eligible_bar_counts_by_symbol[symbol]
            or candidate_count <= eligible_count
        ):
            raise ValueError("raw-control replay infeasible-placement reason contradicts registered counts")
        declared_infeasible[symbol] = (candidate_count, eligible_count)
    if set(declared_infeasible) != expected_infeasible:
        raise ValueError("raw-control replay infeasible-placement reasons do not cover the actual infeasible symbols")
    has_infeasible_clock = bool(expected_infeasible)
    if payload["random_runs_completed"] < contract["random_runs"] and not has_infeasible_clock:
        raise ValueError("incomplete raw-control replay requires a verified infeasible-placement reason")
    if has_infeasible_clock and payload["random_runs_completed"] != 0:
        raise ValueError("infeasible raw-control placement must not publish a partial random batch")

    def validate_scenario(scenario: Any, *, config: Mapping[str, Any], base: bool = False) -> None:
        if not isinstance(scenario, Mapping) or scenario.get("engine_config") != dict(config):
            raise ValueError("raw-control replay scenario configuration is invalid")
        hashes = scenario.get("setup_mask_hashes")
        if (
            not isinstance(hashes, Mapping)
            or not isinstance(hashes.get("by_symbol"), Mapping)
            or set(hashes["by_symbol"]) != symbols
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value)
                for value in hashes["by_symbol"].values()
            )
            or not isinstance(hashes.get("aggregate"), str)
            or len(hashes["aggregate"]) != 64
            or any(ch not in "0123456789abcdef" for ch in hashes["aggregate"])
        ):
            raise ValueError("raw-control replay setup-mask hashes are malformed")
        result = scenario.get("result")
        if not isinstance(result, Mapping):
            raise ValueError("raw-control replay scenario result is missing")
        for hash_key in (
            "engine_input_hash", "engine_result_hash", "decision_rows_hash",
            "event_rows_hash", "order_rows_hash",
        ):
            value = result.get(hash_key)
            if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise ValueError(f"raw-control replay result has malformed {hash_key}")
        if type(result.get("decision_count")) is not int or result["decision_count"] != decision_count:
            raise ValueError("raw-control replay decision count differs from registered trace")
        trades = result.get("trades")
        if not isinstance(trades, list):
            raise ValueError("raw-control replay trade rows are malformed")
        for index, trade in enumerate(trades):
            if not isinstance(trade, Mapping) or not _finite_number(trade.get("net_return_bps")):
                raise ValueError(f"raw-control replay trade[{index}] has no finite net return")
        unfinished = result.get("unfinished")
        if (
            not isinstance(unfinished, Mapping)
            or set(unfinished) != {"open", "pending", "broker_positions"}
            or not isinstance(unfinished.get("open"), list)
            or not isinstance(unfinished.get("pending"), list)
            or not isinstance(unfinished.get("broker_positions"), Mapping)
        ):
            raise ValueError("raw-control replay unfinished lifecycle state is malformed")
        if payload["status"] == "COMPARABLE" and (
            unfinished["open"] or unfinished["pending"] or unfinished["broker_positions"]
        ):
            raise ValueError("comparable raw-control replay contains an unfinished lifecycle")
        if not _finite_number(result.get("broker_gross_cash_pnl")) or not _finite_number(
            result.get("reconstructed_gross_cash_pnl")
        ):
            raise ValueError("raw-control replay cash reconciliation is malformed")
        if result.get("broker_cash_match") not in {True, False, None}:
            raise ValueError("raw-control replay broker-cash status is malformed")
        if payload["status"] == "COMPARABLE" and result.get("broker_cash_match") is not True:
            raise ValueError("comparable raw-control replay lacks a broker-cash reconciliation")
        if base and result.get("engine_input_hash") != actual_engine_input_hash:
            raise ValueError("raw-control base replay differs from the registered engine inputs")

    base = payload.get("base")
    shifted = payload.get("shifted_entry")
    if not isinstance(base, Mapping) or not isinstance(shifted, Mapping):
        raise ValueError("raw-control replay requires base and shifted scenarios")
    expected_config = dict(expected_engine_config)
    validate_scenario(base, config=expected_config, base=True)
    shifted_config = dict(expected_config)
    shifted_config["delay"] = int(shifted_config.get("delay", 0)) + contract["extra_latency_bars"]
    validate_scenario(shifted, config=shifted_config)
    if base.get("setup_mask_hashes") != shifted.get("setup_mask_hashes"):
        raise ValueError("raw-control shifted scenario changed the candidate signal mask")
    if shifted["result"]["engine_input_hash"] != actual_engine_input_hash:
        raise ValueError("raw-control shifted scenario changed the registered engine inputs")

    random_runs = payload.get("random_runs")
    if not isinstance(random_runs, list):
        raise ValueError("raw-control random run list is malformed")
    for run_index, run in enumerate(random_runs):
        if (
            not isinstance(run, Mapping)
            or run.get("run_index") != run_index
            or run.get("setup_counts_by_symbol") != dict(setup_counts_by_symbol)
        ):
            raise ValueError("raw-control random run roster or per-symbol setup count is invalid")
        validate_scenario(
            {"engine_config": expected_config, "setup_mask_hashes": run.get("setup_mask_hashes"), "result": run.get("result")},
            config=expected_config,
        )


__all__ = [
    "available_setup_counts_by_symbol",
    "replay_registered_controls",
    "validate_control_replay_payload",
]
