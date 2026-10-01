"""Compare shadow paper-entry signal identities with frozen Backtrader signals.

This read-only audit compares ``(candidate_id, symbol, side, signal_time)``.
The backtest source is each candidate variant's accepted ``events`` signal
stream, so a signal is included even if its backtest lifecycle is still open
and it has no completed trade row. Runtime entries are read from SQLite in
read-only mode; no server, exchange, or runtime control endpoint is contacted.

Example::

    python -m analysis.strategy_factory.three_reference_signal_membership_audit \
        --runtime-db analysis/input/runtime.sqlite3 \
        --backtest-dir analysis/reports/three_reference_backtrader_current \
        --candidate-variant LONG_FROZEN_CORE_69K=analysis/reports/run/long_frozen_core_69k_accepted_lifecycle_close.json \
        --candidate-variant SHORT_CAUSAL_RANKER_SIDEWAYS_H96=analysis/reports/run/short_causal_ranker_sideways_h96_runtime_frozen_close.json \
        --candidate-variant SHORT_CAUSAL_RANKER_TRANSITION_H96=analysis/reports/run/short_causal_ranker_transition_h96_runtime_frozen_close.json \
        --start 2026-09-08T17:00:00Z --end 2026-09-21T17:00:00Z \
        --output-dir analysis/reports/three_reference_signal_membership_20260921

The output is signal-membership evidence only. It is not fill, economic,
scientific, or live-execution validation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Mapping, Sequence

import pandas as pd

from analysis.strategy_factory.three_reference_live_trade_match import (
    FROZEN_CANDIDATES,
    _readonly_connection,
    canonical_time,
    normalize_candidate_id,
    normalize_side,
    normalize_symbol,
    parse_runtime_event,
)


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_SIDE = {
    "LONG_FROZEN_CORE_69K": "LONG",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": "SHORT",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": "SHORT",
}
ONE_HOUR_NS = 60 * 60 * 1_000_000_000
DISCLAIMER = (
    "This is signal-membership comparison only. It does not validate fills, "
    "execution parity, costs, profitability, scientific validity, or permission "
    "for live trading."
)

# Internal identity: candidate, canonical symbol, normalized side, UTC epoch ns.
Identity = tuple[str, str, str, int]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_ns(value: Any) -> tuple[str, int] | None:
    normalized = canonical_time(value)
    if normalized is None:
        return None
    try:
        stamp = pd.Timestamp(normalized)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(stamp):
        return None
    return stamp.isoformat(), int(stamp.value)


def _identity(
    candidate_id: Any, symbol: Any, side: Any, signal_time: Any
) -> tuple[Identity, str] | None:
    candidate = normalize_candidate_id(candidate_id)
    normalized_symbol = normalize_symbol(symbol)
    normalized_side = normalize_side(side)
    parsed_time = _canonical_ns(signal_time)
    if not candidate or candidate not in CANDIDATE_SIDE:
        return None
    if not normalized_symbol or not normalized_side or parsed_time is None:
        return None
    return (
        (candidate, normalized_symbol, normalized_side, parsed_time[1]),
        parsed_time[0],
    )


def _identity_json(key: Identity) -> dict[str, str]:
    candidate, symbol, side, signal_ns = key
    return {
        "candidate_id": candidate,
        "symbol": symbol,
        "side": side,
        "signal_time": pd.Timestamp(signal_ns, tz="UTC").isoformat(),
    }


def _resolve_runtime_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.is_dir():
        resolved = (resolved / "runtime.sqlite3").resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"runtime SQLite snapshot not found: {resolved}")
    return resolved


def _payload_sources(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Normalize direct and ``{pending, open, event}`` payload envelopes.

    This is used for setup-decision reason/signal fields not exposed by the
    common paper-fill parser. Event-body values take precedence, then the
    direct payload, lifecycle context, and SQLite columns.
    """

    value = row.get("payload_json")
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            return [row]
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return [row]
    if not isinstance(value, Mapping):
        return [row]
    sources: list[Mapping[str, Any]] = []
    for name in ("event",):
        nested = value.get(name)
        if isinstance(nested, Mapping):
            sources.append(nested)
    sources.append(value)
    for name in ("open", "pending"):
        nested = value.get(name)
        if isinstance(nested, Mapping):
            sources.append(nested)
    sources.append(row)
    return sources


def _first_value(sources: Sequence[Mapping[str, Any]], *names: str) -> Any:
    for source in sources:
        for name in names:
            if source.get(name) is not None:
                return source[name]
    return None


def _decision_classification(
    reason: Any, signal: Any, recovery_mode: Any
) -> str:
    reason_text = str(reason or "").strip().upper()
    recovery_text = str(recovery_mode or "").strip().upper()
    if "RECOVERED_HYPOTHETICAL_NO_NEW_ENTRY" in reason_text or "RECOVERED_HYPOTHETICAL" in recovery_text:
        return "RECOVERED_ONLY"
    if reason_text in {"SETUP_FALSE", "NO_SIGNAL", "SIGNAL_NONE"}:
        return "LIVE_DECISION_NO_SIGNAL"
    if signal is False:
        return "LIVE_DECISION_NO_SIGNAL"
    if isinstance(signal, str) and signal.strip().upper() in {"FALSE", "NO_SIGNAL", "NONE"}:
        return "LIVE_DECISION_NO_SIGNAL"
    if signal is True or reason_text == "FROZEN_REFERENCE_SETUP":
        return "LIVE_SIGNAL_NO_ENTRY"
    return "OTHER_RUNTIME_DECISION"


def _read_runtime_entries(
    runtime_db: str | Path,
    start_ns: int,
    end_ns: int,
) -> dict[str, Any]:
    """Read concrete, non-recovered entry events without any SQLite writes."""

    resolved = _resolve_runtime_path(runtime_db)
    connection = _readonly_connection(resolved)
    by_key: dict[Identity, list[dict[str, Any]]] = defaultdict(list)
    decisions_by_key: dict[Identity, list[dict[str, Any]]] = defaultdict(list)
    after_end: list[dict[str, Any]] = []
    candidate_version_counts: dict[str, Counter[str]] = {
        candidate: Counter() for candidate in FROZEN_CANDIDATES
    }
    classification: Counter[str] = Counter()
    try:
        try:
            rows = connection.execute(
                "SELECT * FROM runtime_events "
                "ORDER BY monotonic_sequence, event_time, event_id"
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError(
                "runtime SQLite snapshot has no readable runtime_events table"
            ) from exc

        for row_number, row in enumerate(rows):
            raw = dict(row)
            sources = _payload_sources(raw)
            event_type = str(_first_value(sources, "event_type") or "").strip().lower()
            if event_type == "research_paper_entry":
                classification["entry_rows_seen"] += 1
                event = parse_runtime_event(raw, row_number)
                if event.get("parse_status") != "OK":
                    classification["invalid_entry_payload"] += 1
                    continue
                if event.get("snapshot_only"):
                    classification["lifecycle_snapshot_excluded"] += 1
                    continue
                if event.get("recovered") or not event.get("observed"):
                    classification["recovered_or_non_observed_entry_excluded"] += 1
                    continue

                identity_data = event.get("identity") or {}
                identity_result = _identity(
                    identity_data.get("candidate_id"),
                    identity_data.get("symbol"),
                    identity_data.get("side"),
                    identity_data.get("signal_time"),
                )
                if identity_result is None:
                    classification["entry_missing_or_unknown_identity"] += 1
                    continue
                key, canonical_signal = identity_result
                candidate, _symbol, _side, signal_ns = key
                candidate_version = str(event.get("candidate_version") or "UNKNOWN")
                candidate_version_counts[candidate][candidate_version] += 1
                record = {
                    "event_id": event.get("event_id"),
                    "candidate_version": event.get("candidate_version"),
                    "identity": _identity_json(key),
                    "signal_time": canonical_signal,
                    "entry_time": event.get("actual_entry_time"),
                    "entry_price": event.get("entry_price"),
                    "fill_quality": event.get("fill_quality"),
                }
                if signal_ns < start_ns:
                    classification["eligible_entry_before_start"] += 1
                elif signal_ns >= end_ns:
                    classification["eligible_entry_at_or_after_end"] += 1
                    after_end.append(record)
                else:
                    classification["eligible_entry_in_window"] += 1
                    by_key[key].append(record)
            elif event_type in {"reference_setup_decision", "reference_recovered_decision"}:
                identity_result = _identity(
                    _first_value(sources, "candidate_id"),
                    _first_value(sources, "symbol") or raw.get("symbol"),
                    _first_value(sources, "side")
                    or CANDIDATE_SIDE.get(normalize_candidate_id(_first_value(sources, "candidate_id"))),
                    _first_value(sources, "signal_time", "signal_candle_time", "candle_time"),
                )
                if identity_result is None:
                    classification["decision_missing_or_unknown_identity"] += 1
                    continue
                key, canonical_signal = identity_result
                signal_ns = key[3]
                if not (start_ns <= signal_ns < end_ns):
                    continue
                reason = _first_value(sources, "reason", "decision_reason")
                signal = _first_value(sources, "signal", "hypothetical_signal")
                recovery_mode = _first_value(sources, "recovery_mode", "recovery_status")
                record = {
                    "event_id": raw.get("event_id"),
                    "event_type": event_type,
                    "event_time": canonical_time(_first_value(sources, "event_time") or raw.get("event_time")),
                    "identity": _identity_json(key),
                    "signal_time": canonical_signal,
                    "reason": reason,
                    "signal": signal,
                    "recovery_mode": recovery_mode,
                    "classification": _decision_classification(reason, signal, recovery_mode),
                }
                decisions_by_key[key].append(record)
                classification[f"runtime_decision_{record['classification'].lower()}"] += 1
    finally:
        connection.close()

    return {
        "path": resolved,
        "entries": dict(by_key),
        "decisions": dict(decisions_by_key),
        "after_end": sorted(
            after_end,
            key=lambda row: (
                row["identity"]["candidate_id"],
                row["identity"]["symbol"],
                row["identity"]["side"],
                row["identity"]["signal_time"],
                str(row.get("event_id") or ""),
            ),
        ),
        "classification_counts": dict(classification),
        "candidate_version_counts": {
            candidate: dict(counts)
            for candidate, counts in candidate_version_counts.items()
        },
    }


def _read_backtest_variant(
    candidate_id: str,
    variant_path: Path,
    start_ns: int,
    end_ns: int,
) -> dict[str, Any]:
    try:
        document = json.loads(variant_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read candidate variant JSON {variant_path}: {exc}") from exc
    if not isinstance(document, Mapping) or not isinstance(document.get("events"), list):
        raise ValueError(
            f"candidate variant must be a JSON object with an events array: {variant_path}"
        )

    accepted: dict[Identity, list[dict[str, Any]]] = defaultdict(list)
    counts: Counter[str] = Counter()
    expected_side = CANDIDATE_SIDE[candidate_id]
    for index, event in enumerate(document["events"]):
        if not isinstance(event, Mapping):
            counts["invalid_event_rows"] += 1
            continue
        if event.get("event") != "signal" or event.get("allowed") is not True:
            continue
        counts["accepted_signal_rows_seen"] += 1
        embedded_candidate = event.get("candidate_id")
        if embedded_candidate is not None and normalize_candidate_id(embedded_candidate) != candidate_id:
            counts["candidate_mismatch_rows"] += 1
            continue
        event_side = normalize_side(event.get("side")) if event.get("side") is not None else expected_side
        if event_side != expected_side:
            counts["side_mismatch_rows"] += 1
            continue
        identity_result = _identity(
            candidate_id,
            event.get("symbol"),
            event_side,
            event.get("signal_time"),
        )
        if identity_result is None:
            counts["accepted_signal_missing_identity"] += 1
            continue
        key, canonical_signal = identity_result
        record = {
            "event_index": index,
            "identity": _identity_json(key),
            "signal_time": canonical_signal,
            "backtest_event_time": canonical_time(event.get("time")),
        }
        signal_ns = key[3]
        if signal_ns < start_ns:
            counts["accepted_signal_before_start"] += 1
        elif signal_ns >= end_ns:
            counts["accepted_signal_at_or_after_end"] += 1
        else:
            counts["accepted_signal_in_window"] += 1
            accepted[key].append(record)

    return {"signals": dict(accepted), "counts": dict(counts)}


def _entry_identity_rows(key: Identity, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "identity": _identity_json(key),
        "row_count": len(records),
        "event_ids": [row.get("event_id") for row in records],
        "candidate_versions": sorted(
            {str(row.get("candidate_version") or "UNKNOWN") for row in records}
        ),
    }


def _backtest_identity_rows(key: Identity, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "identity": _identity_json(key),
        "event_count": len(records),
        "event_indices": [row.get("event_index") for row in records],
        "backtest_event_times": [row.get("backtest_event_time") for row in records],
    }


def _compare_sets(
    live: Mapping[Identity, Sequence[Mapping[str, Any]]],
    backtest: Mapping[Identity, Sequence[Mapping[str, Any]]],
    runtime_decisions: Mapping[Identity, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    live_keys, backtest_keys = set(live), set(backtest)
    exact_keys = sorted(live_keys & backtest_keys)
    live_remaining = live_keys - set(exact_keys)
    backtest_remaining = backtest_keys - set(exact_keys)

    # Decide recovery/conflict status before searching for one-hour neighbors.
    # Otherwise a recovered historical signal can consume an unrelated live
    # entry one bar away and hide both the live-only entry and the recovery.
    preclassified: dict[Identity, str] = {}
    realtime_classes = {"LIVE_DECISION_NO_SIGNAL", "LIVE_SIGNAL_NO_ENTRY"}
    for key in backtest_remaining:
        classes = {
            str(row.get("classification"))
            for row in runtime_decisions.get(key, ())
        }
        if "RECOVERED_ONLY" in classes:
            if classes & realtime_classes:
                preclassified[key] = "CONFLICTING_RUNTIME_DECISIONS"
            else:
                preclassified[key] = "RECOVERED_ONLY"
    backtest_near_pool = backtest_remaining - set(preclassified)

    # A one-hour offset is treated as a near miss only when candidate, symbol,
    # and side agree. Greedy pairing is deterministic and one-to-one.
    candidates: list[tuple[int, Identity, Identity, int]] = []
    live_by_profile: dict[tuple[str, str, str], list[Identity]] = defaultdict(list)
    backtest_by_profile: dict[tuple[str, str, str], list[Identity]] = defaultdict(list)
    for key in live_remaining:
        live_by_profile[key[:3]].append(key)
    for key in backtest_near_pool:
        backtest_by_profile[key[:3]].append(key)
    for profile, profile_live in live_by_profile.items():
        profile_backtest = backtest_by_profile.get(profile, ())
        for live_key in profile_live:
            for backtest_key in profile_backtest:
                delta = backtest_key[3] - live_key[3]
                if abs(delta) == ONE_HOUR_NS:
                    candidates.append((abs(delta), live_key, backtest_key, delta))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    near_pairs: list[dict[str, Any]] = []
    paired_live: set[Identity] = set()
    paired_backtest: set[Identity] = set()
    for _abs_delta, live_key, backtest_key, delta_ns in candidates:
        if live_key in paired_live or backtest_key in paired_backtest:
            continue
        paired_live.add(live_key)
        paired_backtest.add(backtest_key)
        near_pairs.append(
            {
                "live": _entry_identity_rows(live_key, live[live_key]),
                "backtest": _backtest_identity_rows(backtest_key, backtest[backtest_key]),
                "backtest_minus_live_seconds": int(delta_ns // 1_000_000_000),
            }
        )

    exact = [
        {
            "live": _entry_identity_rows(key, live[key]),
            "backtest": _backtest_identity_rows(key, backtest[key]),
        }
        for key in exact_keys
    ]
    live_only_keys = sorted(live_remaining - paired_live)
    residual_backtest_keys = sorted(backtest_remaining - paired_backtest)
    recovered_only: list[dict[str, Any]] = []
    backtest_only: list[dict[str, Any]] = []
    for key in residual_backtest_keys:
        rows = list(runtime_decisions.get(key, ()))
        decision_classes = {str(row.get("classification")) for row in rows}
        detail = _backtest_identity_rows(key, backtest[key])
        preclassified_status = preclassified.get(key)
        if preclassified_status == "RECOVERED_ONLY":
            recovered_only.append(
                {
                    **detail,
                    "classification": "RECOVERED_ONLY",
                    "runtime_decisions": rows,
                }
            )
            continue
        if preclassified_status == "CONFLICTING_RUNTIME_DECISIONS":
            category = "CONFLICTING_RUNTIME_DECISIONS"
        elif "LIVE_DECISION_NO_SIGNAL" in decision_classes:
            category = "LIVE_DECISION_NO_SIGNAL"
        elif "LIVE_SIGNAL_NO_ENTRY" in decision_classes:
            category = "LIVE_SIGNAL_NO_ENTRY"
        elif rows:
            category = "OTHER_RUNTIME_DECISION"
        else:
            category = "NO_RUNTIME_DECISION"
        backtest_only.append(
            {
                **detail,
                "classification": category,
                "runtime_decisions": rows,
            }
        )
    backtest_only_keys = {
        tuple(
            (
                item["identity"]["candidate_id"],
                item["identity"]["symbol"],
                item["identity"]["side"],
                int(pd.Timestamp(item["identity"]["signal_time"]).value),
            )
        )
        for item in backtest_only
    }
    recovered_only_keys = {
        tuple(
            (
                item["identity"]["candidate_id"],
                item["identity"]["symbol"],
                item["identity"]["side"],
                int(pd.Timestamp(item["identity"]["signal_time"]).value),
            )
        )
        for item in recovered_only
    }
    return {
        "exact": exact,
        "one_hour_near_non_exact": near_pairs,
        "live_only": [_entry_identity_rows(key, live[key]) for key in live_only_keys],
        "backtest_only": backtest_only,
        "recovered_only": recovered_only,
        "exact_keys": set(exact_keys),
        "near_live_keys": paired_live,
        "near_backtest_keys": paired_backtest,
        "live_only_keys": set(live_only_keys),
        "backtest_only_keys": set(backtest_only_keys),
        "recovered_only_keys": recovered_only_keys,
        "residual_backtest_keys": set(residual_backtest_keys),
        "preclassified_backtest_keys": set(preclassified),
    }


def _parse_window_value(value: str, option_name: str) -> tuple[str, int]:
    result = _canonical_ns(value)
    if result is None:
        raise ValueError(f"{option_name} must be a valid ISO-8601 timestamp: {value!r}")
    return result


def _parse_candidate_variants(items: Sequence[str], backtest_dir: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for item in items:
        candidate_text, separator, path_text = str(item).partition("=")
        candidate = normalize_candidate_id(candidate_text)
        path_text = path_text.strip()
        if not separator or not candidate or not path_text:
            raise ValueError("--candidate-variant must use CANDIDATE=PATH")
        if candidate not in CANDIDATE_SIDE:
            raise ValueError(f"unknown frozen candidate: {candidate}")
        if candidate in result:
            raise ValueError(f"duplicate --candidate-variant for {candidate}")
        provided = Path(path_text).expanduser()
        if provided.is_absolute():
            path = provided.resolve()
        else:
            cwd_path = provided.resolve()
            path = cwd_path if cwd_path.is_file() else (backtest_dir / provided).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"candidate variant JSON not found: {path}")
        result[candidate] = path
    missing = sorted(set(FROZEN_CANDIDATES) - set(result))
    extra = sorted(set(result) - set(FROZEN_CANDIDATES))
    if missing or extra:
        raise ValueError(
            "exactly one --candidate-variant is required for each frozen candidate; "
            f"missing={missing}, extra={extra}"
        )
    return result


def build_report(
    *,
    runtime_db: str | Path,
    backtest_dir: str | Path,
    candidate_variants: Mapping[str, str | Path],
    start: str,
    end: str,
) -> dict[str, Any]:
    """Build an in-memory read-only signal membership report."""

    start_iso, start_ns = _parse_window_value(start, "--start")
    end_iso, end_ns = _parse_window_value(end, "--end")
    if end_ns <= start_ns:
        raise ValueError("--end must be later than --start")
    for candidate in FROZEN_CANDIDATES:
        if candidate not in candidate_variants:
            raise ValueError(f"missing candidate variant input: {candidate}")

    runtime = _read_runtime_entries(runtime_db, start_ns, end_ns)
    backtest_path = Path(backtest_dir).expanduser().resolve()
    if not backtest_path.is_dir():
        raise NotADirectoryError(f"backtest directory not found: {backtest_path}")

    variant_paths: dict[str, Path] = {}
    for candidate in FROZEN_CANDIDATES:
        raw_path = Path(candidate_variants[candidate]).expanduser()
        if raw_path.is_absolute():
            resolved = raw_path.resolve()
        else:
            cwd_path = raw_path.resolve()
            resolved = cwd_path if cwd_path.is_file() else (backtest_path / raw_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"candidate variant JSON not found: {resolved}")
        variant_paths[candidate] = resolved

    candidate_data: dict[str, dict[str, Any]] = {}
    all_backtest: dict[Identity, list[dict[str, Any]]] = {}
    backtest_variant_counts: dict[str, dict[str, int]] = {}
    for candidate, path in variant_paths.items():
        loaded = _read_backtest_variant(candidate, path, start_ns, end_ns)
        candidate_data[candidate] = loaded
        all_backtest.update(loaded["signals"])
        backtest_variant_counts[candidate] = loaded["counts"]

    comparison = _compare_sets(runtime["entries"], all_backtest, runtime["decisions"])
    profile_counts: dict[str, dict[str, Any]] = {}
    for candidate in FROZEN_CANDIDATES:
        live_keys = {key for key in runtime["entries"] if key[0] == candidate}
        backtest_keys = {key for key in all_backtest if key[0] == candidate}
        profile_counts[candidate] = {
            "backtest_variant_sha256": _sha256(variant_paths[candidate]),
            "runtime_candidate_version_counts": runtime["candidate_version_counts"][candidate],
            "live_entry_rows_in_window": sum(
                len(runtime["entries"][key]) for key in live_keys
            ),
            "live_unique_identities_in_window": len(live_keys),
            "live_entries_at_or_after_end": sum(
                1 for row in runtime["after_end"]
                if row["identity"]["candidate_id"] == candidate
            ),
            "accepted_backtest_signal_rows_in_window": sum(
                len(all_backtest[key]) for key in backtest_keys
            ),
            "accepted_backtest_unique_identities_in_window": len(backtest_keys),
            "exact_matches": sum(1 for key in comparison["exact_keys"] if key[0] == candidate),
            "one_hour_near_non_exact": sum(
                1 for item in comparison["one_hour_near_non_exact"]
                if item["live"]["identity"]["candidate_id"] == candidate
            ),
            "live_only_after_near_matching": sum(
                1 for key in comparison["live_only_keys"] if key[0] == candidate
            ),
            "backtest_only_after_near_matching": sum(
                1 for key in comparison["backtest_only_keys"] if key[0] == candidate
            ),
            "recovered_only_backtest_signals": sum(
                1 for key in comparison["recovered_only_keys"] if key[0] == candidate
            ),
            "backtest_only_live_decision_no_signal": sum(
                1 for item in comparison["backtest_only"]
                if item["identity"]["candidate_id"] == candidate
                and item["classification"] == "LIVE_DECISION_NO_SIGNAL"
            ),
            "backtest_only_live_signal_without_entry": sum(
                1 for item in comparison["backtest_only"]
                if item["identity"]["candidate_id"] == candidate
                and item["classification"] == "LIVE_SIGNAL_NO_ENTRY"
            ),
            "backtest_only_conflicting_runtime_decisions": sum(
                1 for item in comparison["backtest_only"]
                if item["identity"]["candidate_id"] == candidate
                and item["classification"] == "CONFLICTING_RUNTIME_DECISIONS"
            ),
            "backtest_only_no_runtime_decision": sum(
                1 for item in comparison["backtest_only"]
                if item["identity"]["candidate_id"] == candidate
                and item["classification"] == "NO_RUNTIME_DECISION"
            ),
            "backtest_event_profile_counts": backtest_variant_counts[candidate],
        }

    live_entry_rows = sum(len(records) for records in runtime["entries"].values())
    accepted_backtest_rows = sum(len(records) for records in all_backtest.values())
    exact_count = len(comparison["exact"])
    near_count = len(comparison["one_hour_near_non_exact"])
    live_only_count = len(comparison["live_only"])
    backtest_only_count = len(comparison["backtest_only"])
    recovered_only_count = len(comparison["recovered_only"])
    after_end = runtime["after_end"]

    return {
        "schema_version": "three_reference_signal_membership_audit_v1",
        "audit_type": "signal_membership_only",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window": {
            "start_inclusive_utc": start_iso,
            "end_exclusive_utc": end_iso,
        },
        "method": {
            "identity": ["candidate_id", "symbol", "side", "signal_time"],
            "live_source": (
                "Concrete research_paper_entry runtime events only; lifecycle-only snapshots "
                "and recovered/non-observed entries are excluded."
            ),
            "backtest_source": (
                "Each required candidate variant JSON events[] rows with event='signal' "
                "and allowed=true; completed trade rows are not required."
            ),
            "one_hour_near_definition": (
                "One-to-one deterministic pair with identical candidate, symbol, and side, "
                "and signal_time exactly 3600 seconds apart; near pairs are excluded from "
                "the residual live_only/backtest_only counts."
            ),
            "disclaimer": DISCLAIMER,
            "read_only": True,
            "server_or_exchange_contacted": False,
        },
        "inputs": {
            "runtime_db": {
                "path": str(runtime["path"]),
                "sha256": _sha256(runtime["path"]),
            },
            "backtest_dir": str(backtest_path),
            "candidate_variants": {
                candidate: {
                    "path": str(path),
                    "sha256": _sha256(path),
                }
                for candidate, path in variant_paths.items()
            },
        },
        "totals": {
            "runtime_entry_rows_seen": runtime["classification_counts"].get("entry_rows_seen", 0),
            "runtime_entry_rows_in_window": live_entry_rows,
            "runtime_unique_entry_identities_in_window": len(runtime["entries"]),
            "runtime_duplicate_identity_rows_in_window": live_entry_rows - len(runtime["entries"]),
            "runtime_entries_at_or_after_end": len(after_end),
            "backtest_accepted_signal_rows_in_window": accepted_backtest_rows,
            "backtest_accepted_unique_signal_identities_in_window": len(all_backtest),
            "backtest_duplicate_signal_rows_in_window": accepted_backtest_rows - len(all_backtest),
            "exact_match_count": exact_count,
            "one_hour_near_non_exact_pair_count": near_count,
            "live_only_count_after_near_matching": live_only_count,
            "backtest_only_raw_count_after_near_matching": len(comparison["residual_backtest_keys"]),
            "backtest_only_count_after_near_matching": backtest_only_count,
            "recovered_only_backtest_signal_count": recovered_only_count,
            "backtest_only_live_decision_no_signal_count": sum(
                1 for item in comparison["backtest_only"]
                if item["classification"] == "LIVE_DECISION_NO_SIGNAL"
            ),
            "backtest_only_live_signal_without_entry_count": sum(
                1 for item in comparison["backtest_only"]
                if item["classification"] == "LIVE_SIGNAL_NO_ENTRY"
            ),
            "backtest_only_conflicting_runtime_decisions_count": sum(
                1 for item in comparison["backtest_only"]
                if item["classification"] == "CONFLICTING_RUNTIME_DECISIONS"
            ),
            "backtest_only_no_runtime_decision_count": sum(
                1 for item in comparison["backtest_only"]
                if item["classification"] == "NO_RUNTIME_DECISION"
            ),
        },
        "runtime_entry_classification_counts": runtime["classification_counts"],
        "profile_counts": profile_counts,
        "matches": {
            "exact": comparison["exact"],
            "one_hour_near_non_exact": comparison["one_hour_near_non_exact"],
            "live_only": comparison["live_only"],
            "backtest_only": comparison["backtest_only"],
            "recovered_only": comparison["recovered_only"],
            "live_entries_at_or_after_end": after_end,
        },
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    totals = report["totals"]
    lines = [
        "# Three-reference shadow signal membership audit",
        "",
        f"Window: `{report['window']['start_inclusive_utc']}` ≤ signal time < `{report['window']['end_exclusive_utc']}`",
        "",
        "| Candidate | Live entries | Backtest accepted signals | Exact | ±1h near | Live only | Backtest only | After end |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for candidate, item in report["profile_counts"].items():
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
                candidate,
                item["live_unique_identities_in_window"],
                item["accepted_backtest_unique_identities_in_window"],
                item["exact_matches"],
                item["one_hour_near_non_exact"],
                item["live_only_after_near_matching"],
                item["backtest_only_after_near_matching"],
                item["live_entries_at_or_after_end"],
            )
        )
    lines.extend(
        [
            "",
            "## Totals",
            "",
            f"- Runtime entry rows in window: **{totals['runtime_entry_rows_in_window']}** "
            f"({totals['runtime_unique_entry_identities_in_window']} unique identities).",
            f"- Accepted Backtrader signal rows in window: **{totals['backtest_accepted_signal_rows_in_window']}** "
            f"({totals['backtest_accepted_unique_signal_identities_in_window']} unique identities).",
            f"- Exact: **{totals['exact_match_count']}**; one-hour offset: **{totals['one_hour_near_non_exact_pair_count']}**; "
            f"remaining live-only: **{totals['live_only_count_after_near_matching']}**; "
            f"actionable backtest-only: **{totals['backtest_only_count_after_near_matching']}** "
            f"({totals['backtest_only_live_decision_no_signal_count']} runtime setup_false/no-signal; "
            f"{totals['backtest_only_no_runtime_decision_count']} with no runtime decision; "
            f"{totals['backtest_only_conflicting_runtime_decisions_count']} conflicting runtime decisions); "
            f"recovered-only backtest signals excluded: **{totals['recovered_only_backtest_signal_count']}**.",
            f"- Live entries at/after replay end, reported separately: **{totals['runtime_entries_at_or_after_end']}**.",
            "",
            "## Scope and limitations",
            "",
            f"- {DISCLAIMER}",
            "- Open/unclosed Backtrader lifecycles still count when their accepted signal event is present.",
            "- A same-key recovered hypothetical decision is listed as `recovered_only`, not as an actionable backtest-only mismatch.",
            "- When recovered and real-time setup/signal decisions coexist for a key, it is classified as `CONFLICTING_RUNTIME_DECISIONS` and excluded from near matching.",
            "- Near pairs are exactly ±3600 seconds and are not exact matches; they are excluded from residual-only counts.",
            "- SQLite is opened read-only. No server or exchange is contacted.",
            "- Input SHA-256 values are recorded in `report.json`.",
            "",
        ]
    )
    if report["matches"]["live_only"]:
        lines.extend(["## Live-only identities (first 50)", ""])
        for item in report["matches"]["live_only"][:50]:
            identity = item["identity"]
            lines.append(
                f"- `{identity['candidate_id']}` `{identity['symbol']}` `{identity['side']}` `{identity['signal_time']}`"
            )
        if len(report["matches"]["live_only"]) > 50:
            lines.append(f"- … {len(report['matches']['live_only']) - 50} more in JSON.")
        lines.append("")
    if report["matches"]["backtest_only"]:
        lines.extend(["## Backtest-only identities (first 50)", ""])
        for item in report["matches"]["backtest_only"][:50]:
            identity = item["identity"]
            lines.append(
                f"- `{identity['candidate_id']}` `{identity['symbol']}` `{identity['side']}` `{identity['signal_time']}`"
            )
        if len(report["matches"]["backtest_only"]) > 50:
            lines.append(f"- … {len(report['matches']['backtest_only']) - 50} more in JSON.")
        lines.append("")
    return "\n".join(lines)


def write_report(report: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir).expanduser().resolve()
    backtest_dir = Path(report["inputs"]["backtest_dir"]).resolve()
    if output == backtest_dir or backtest_dir in output.parents:
        raise ValueError("--output-dir must not be inside --backtest-dir")
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "report.json"
    markdown_path = output / "report.md"
    existing = [path.name for path in (json_path, markdown_path) if path.exists()]
    if existing:
        raise FileExistsError(
            f"refusing to overwrite existing audit output(s): {', '.join(existing)}"
        )
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-db", required=True, help="Read-only runtime SQLite snapshot or its directory.")
    parser.add_argument("--backtest-dir", required=True, help="Directory containing the frozen Backtrader run artifacts.")
    parser.add_argument(
        "--candidate-variant",
        action="append",
        required=True,
        metavar="CANDIDATE=PATH",
        help="Accepted-signal variant JSON; repeat once for each of the three candidates.",
    )
    parser.add_argument("--start", required=True, help="Inclusive ISO-8601 signal-time window start.")
    parser.add_argument("--end", required=True, help="Exclusive ISO-8601 signal-time window end.")
    parser.add_argument("--output-dir", required=True, help="New directory for report.json and report.md.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    backtest_dir = Path(args.backtest_dir).expanduser().resolve()
    try:
        variants = _parse_candidate_variants(args.candidate_variant, backtest_dir)
        report = build_report(
            runtime_db=args.runtime_db,
            backtest_dir=backtest_dir,
            candidate_variants=variants,
            start=args.start,
            end=args.end,
        )
        outputs = write_report(report, args.output_dir)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"signal membership audit failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": "AUDIT_COMPLETE",
                "exact": report["totals"]["exact_match_count"],
                "one_hour_near": report["totals"]["one_hour_near_non_exact_pair_count"],
                "live_only": report["totals"]["live_only_count_after_near_matching"],
                "backtest_only": report["totals"]["backtest_only_count_after_near_matching"],
                "report": outputs["json"],
                "markdown": outputs["markdown"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
