"""Research-only 1h parent -> 5m execution overlay replay.

The runner consumes an already-produced frozen parent ledger.  It never
evaluates a strategy predicate and never writes a candidate, bundle, registry,
or runtime configuration.  The first version is deliberately a timing and
fill contract study: no stop, profit-taking, leverage, or sizing is allowed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from analysis.strategy_factory.execution_overlay_contract import (
    ENTRY_DEADLINE_SECONDS,
    OVERLAY_ID,
    OVERLAY_SCHEMA_VERSION,
    QUOTE_MAX_AGE_SECONDS,
    TIMING_OFFSETS,
    ExecutionOverlaySpec,
    canonical_hash,
    contiguous_slice,
    event_id,
    five_minute_index,
    parent_contract,
    planned_entry_time,
    timestamp_iso,
    utc_timestamp,
    validate_parent_event,
)


MODES = ("BASE_1H_REFERENCE", "5M_ATTRIBUTION_OHLC", "5M_EXECUTABLE_QUOTE")
FIVE_MINUTE_BAR = pd.Timedelta(minutes=5)


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return timestamp_iso(value)
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _frame_time(frame: pd.DataFrame, position: int) -> pd.Timestamp:
    return pd.Timestamp(frame.index[int(position)]).tz_convert("UTC")


def _price(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) and result > 0 else None


def _gross_bps(side: str, entry: float, exit_price: float) -> float:
    return ((exit_price / entry - 1.0) * 10000.0) * (1.0 if side == "LONG" else -1.0)


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = np.asarray(
        [
            float(row["net_return_bps"])
            for row in rows
            if row.get("status") in {"FILLED", "REFERENCE"} and row.get("net_return_bps") is not None
        ],
        dtype=float,
    )
    if values.size == 0:
        return {
            "trades": 0,
            "net_bps": None,
            "gross_bps": None,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_bps": None,
        }
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values)
    drawdown = np.maximum.accumulate(equity) - equity
    gross_values = np.asarray(
        [
            float(row["gross_return_bps"])
            for row in rows
            if row.get("status") in {"FILLED", "REFERENCE"} and row.get("gross_return_bps") is not None
        ],
        dtype=float,
    )
    return {
        "trades": int(values.size),
        "net_bps": float(values.sum()),
        "gross_bps": float(gross_values.sum()) if gross_values.size else None,
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.size else None,
        "win_rate": float((values > 0).mean()),
        "max_drawdown_bps": float(drawdown.max()) if drawdown.size else 0.0,
    }


def _normalize_parent_events(
    events: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    candidate_id: str | None = None,
    candidate_version: str | None = None,
) -> pd.DataFrame:
    frame = events.copy() if isinstance(events, pd.DataFrame) else pd.DataFrame(list(events))
    if frame.empty:
        raise ValueError("parent ledger is empty")
    if "candidate_id" not in frame.columns:
        if not candidate_id:
            raise ValueError("candidate_id is required when parent ledger omits it")
        frame["candidate_id"] = candidate_id
    if "candidate_version" not in frame.columns:
        if not candidate_version:
            raise ValueError("candidate_version is required when parent ledger omits it")
        frame["candidate_version"] = candidate_version
    for column in ("signal_time", "entry_time", "exit_time", "outcome_available_at"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
    frame["symbol"] = frame["symbol"].astype(str).str.upper().str.replace("/USDT", "", regex=False).str.replace("USDT", "", regex=False)
    frame["side"] = frame["side"].astype(str).str.upper()
    return frame.reset_index(drop=True)


def _parent_horizon_hours(event: Mapping[str, Any], meta: Mapping[str, Any]) -> int:
    """Use the frozen parent exit contract, including declared LONG extension."""

    candidate_id = str(meta["candidate_id"])
    symbol = str(meta["symbol"])
    contract = parent_contract(candidate_id)
    allowed = {int(contract["horizon_hours"])}
    if symbol in contract["extension_symbols"] and contract["extension_horizon_hours"]:
        allowed.add(int(contract["extension_horizon_hours"]))
    explicit = event.get("horizon_hours")
    if explicit is not None:
        value = int(explicit)
        if value not in allowed:
            raise ValueError(f"invalid parent horizon {value} for {candidate_id}/{symbol}")
        return value
    entry = event.get("entry_time")
    exit_time = event.get("exit_time")
    if entry is not None and exit_time is not None:
        delta_hours = (utc_timestamp(exit_time) - utc_timestamp(entry)).total_seconds() / 3600.0
        rounded = int(round(delta_hours))
        if abs(delta_hours - rounded) < 1e-9 and rounded in allowed:
            return rounded
    return int(contract["horizon_hours"])


def _quote_for(
    quote_frames: Mapping[str, Any] | None,
    symbol: str,
    when: pd.Timestamp,
) -> Mapping[str, Any] | None:
    if not quote_frames or symbol not in quote_frames:
        return None
    source = quote_frames[symbol]
    if callable(source):
        value = source(symbol, when)
        return value if isinstance(value, Mapping) else None
    if isinstance(source, Mapping):
        value = source.get(timestamp_iso(when)) or source.get(str(when))
        return value if isinstance(value, Mapping) else None
    if not isinstance(source, pd.DataFrame):
        return None
    frame = source.copy()
    if "timestamp" in frame.columns and not isinstance(frame.index, pd.DatetimeIndex):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
        frame = frame.set_index("timestamp")
    if not isinstance(frame.index, pd.DatetimeIndex):
        return None
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    else:
        frame.index = frame.index.tz_convert("UTC")
    if when not in frame.index:
        return None
    row = frame.loc[when]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row.to_dict()


def _quote_fill(
    quote_frames: Mapping[str, Any] | None,
    *,
    symbol: str,
    side: str,
    action: str,
    when: pd.Timestamp,
    decision_at: pd.Timestamp,
    planned_at: pd.Timestamp,
    quantity: float | None = None,
) -> dict[str, Any]:
    """Small quote adapter; historical quote absence stays NON_COMPARABLE."""

    quote = _quote_for(quote_frames, symbol, when)
    if quote is None:
        return {"status": "NON_COMPARABLE", "reason": "QUOTE_ARCHIVE_MISSING"}
    event_time = quote.get("event_time", when)
    received_at = quote.get("received_at", when)
    try:
        event_stamp = utc_timestamp(event_time)
        received_stamp = utc_timestamp(received_at)
    except (TypeError, ValueError):
        return {"status": "NON_COMPARABLE", "reason": "QUOTE_TIMESTAMP_INVALID"}
    if abs((received_stamp - event_stamp).total_seconds()) > QUOTE_MAX_AGE_SECONDS:
        return {"status": "NON_COMPARABLE", "reason": "NO_FRESH_QUOTE"}
    if received_stamp < utc_timestamp(decision_at):
        return {"status": "NON_COMPARABLE", "reason": "QUOTE_PRECEDES_DECISION"}
    if action == "ENTRY" and (received_stamp - utc_timestamp(planned_at)).total_seconds() > ENTRY_DEADLINE_SECONDS:
        return {"status": "MISSED_ENTRY", "reason": "ENTRY_DEADLINE"}
    bids, asks = quote.get("bids"), quote.get("asks")
    if not bids or not asks:
        return {"status": "NON_COMPARABLE", "reason": "INSUFFICIENT_DEPTH"}
    buy = (side == "LONG") == (action == "ENTRY")
    levels = asks if buy else bids
    if quantity is None:
        remaining_notional = 100.0
        filled = 0.0
        cash = 0.0
        for level in levels:
            price, size = _price(level[0]), _price(level[1])
            if price is None or size is None:
                return {"status": "NON_COMPARABLE", "reason": "INVALID_DEPTH"}
            used = min(size, remaining_notional / price)
            filled += used
            cash += used * price
            remaining_notional -= used * price
        if remaining_notional > 1e-9 or filled <= 0:
            return {"status": "NON_COMPARABLE", "reason": "INSUFFICIENT_DEPTH"}
        quantity = filled
    else:
        remaining = float(quantity)
        cash = 0.0
        filled = 0.0
        for level in levels:
            price, size = _price(level[0]), _price(level[1])
            if price is None or size is None:
                return {"status": "NON_COMPARABLE", "reason": "INVALID_DEPTH"}
            used = min(size, remaining)
            filled += used
            cash += used * price
            remaining -= used
        if remaining > 1e-9 or filled <= 0:
            return {"status": "NON_COMPARABLE", "reason": "INSUFFICIENT_DEPTH"}
    return {
        "status": "FILLED",
        "vwap": cash / filled,
        "quantity": filled,
        "event_time": event_stamp.isoformat(),
        "received_at": received_stamp.isoformat(),
        "quote_age_seconds": (received_stamp - event_stamp).total_seconds(),
        "decision_at": decision_at.isoformat(),
        "planned_at": planned_at.isoformat(),
        "spread_already_in_price": True,
        "exchange_execution": False,
    }


def _row_base(event: Mapping[str, Any], meta: Mapping[str, Any], *, mode: str, timing_variant: str) -> dict[str, Any]:
    signal_time = meta["signal_time"]
    parent_event_id = event_id(
        candidate_id=meta["candidate_id"],
        candidate_version=meta["candidate_version"],
        symbol=meta["symbol"],
        signal_time=signal_time,
        mode="BASE_1H_REFERENCE",
        timing_variant="parent_schedule",
    )
    return {
        "event_id": event_id(
            candidate_id=meta["candidate_id"],
            candidate_version=meta["candidate_version"],
            symbol=meta["symbol"],
            signal_time=signal_time,
            mode=mode,
            timing_variant=timing_variant,
        ),
        "overlay_id": OVERLAY_ID,
        "overlay_schema_version": OVERLAY_SCHEMA_VERSION,
        "parent_event_id": parent_event_id,
        "candidate_id": meta["candidate_id"],
        "candidate_version": meta["candidate_version"],
        "symbol": meta["symbol"],
        "side": meta["side"],
        "signal_time": timestamp_iso(signal_time),
        "decision_available_at": timestamp_iso(signal_time + pd.Timedelta(hours=1)),
        "planned_entry_time": timestamp_iso(meta["planned_entry_time"]),
        "window_start": timestamp_iso(meta["planned_entry_time"]),
        "window_end": timestamp_iso(meta["planned_entry_time"] + pd.Timedelta(minutes=60)),
        "mode": mode,
        "timing_variant": timing_variant,
        "status": "NON_COMPARABLE",
        "reason": None,
        "decision_time": None,
        "fill_time": None,
        "entry_price": None,
        "exit_time": None,
        "exit_price": None,
        "gross_return_bps": None,
        "net_return_bps": None,
        "fee_bps": None,
        "spread_bps": None,
        "slippage_bps": None,
        "funding_bps": None,
        "parent_horizon_hours": _parent_horizon_hours(event, meta),
        "data_quality": "UNKNOWN",
        "quote_age_seconds": None,
        "fill_type": None,
        "baseline_net_return_bps": _safe(event.get("net_return_bps")),
        "baseline_gross_return_bps": _safe(event.get("gross_return_bps")),
    }


def _replay_variant(
    event: Mapping[str, Any],
    meta: Mapping[str, Any],
    frame: pd.DataFrame,
    *,
    offset: int,
    mode: str,
    fee_bps_round_trip: float,
    quote_frames: Mapping[str, Any] | None,
) -> dict[str, Any]:
    row = _row_base(event, meta, mode=mode, timing_variant=f"offset_{offset}")
    start = int(frame.index.searchsorted(pd.Timestamp(meta["planned_entry_time"]), side="left"))
    if start >= len(frame) or frame.index[start] != pd.Timestamp(meta["planned_entry_time"]):
        row.update(status="NON_COMPARABLE", reason="MISSING_WINDOW_START", data_quality="INCOMPLETE")
        return row
    if offset >= int(TIMING_OFFSETS[-1]):
        row.update(status="MISSED_ENTRY", reason="WINDOW_EXPIRED", data_quality="COMPLETE")
        return row
    decision_index = start + int(offset)
    entry_index = decision_index + 1
    horizon_bars = int(row["parent_horizon_hours"]) * 12
    exit_index = entry_index + horizon_bars - 1
    if not contiguous_slice(frame, start, min(exit_index, len(frame) - 1)):
        row.update(status="NON_COMPARABLE", reason="MISSING_5M_PATH", data_quality="INCOMPLETE")
        return row
    if exit_index >= len(frame):
        row.update(status="NON_COMPARABLE", reason="RIGHT_CENSORED_HORIZON", data_quality="RIGHT_CENSORED")
        return row
    decision_open = _frame_time(frame, decision_index)
    decision_time = decision_open + FIVE_MINUTE_BAR
    entry_time = _frame_time(frame, entry_index)
    exit_time = _frame_time(frame, exit_index)
    entry_open = _price(frame.iloc[entry_index].get("open"))
    exit_close = _price(frame.iloc[exit_index].get("close"))
    if entry_open is None or exit_close is None:
        row.update(status="NON_COMPARABLE", reason="INVALID_5M_PRICE", data_quality="INVALID")
        return row
    if mode == "5M_EXECUTABLE_QUOTE":
        entry_fill = _quote_fill(
            quote_frames,
            symbol=meta["symbol"], side=meta["side"], action="ENTRY", when=entry_time,
            decision_at=decision_time, planned_at=entry_time,
        )
        if entry_fill.get("status") != "FILLED":
            row.update(status=entry_fill.get("status", "NON_COMPARABLE"), reason=entry_fill.get("reason"), data_quality="MISSING")
            return row
        exit_fill = _quote_fill(
            quote_frames,
            symbol=meta["symbol"], side=meta["side"], action="EXIT", when=exit_time,
            decision_at=decision_time, planned_at=entry_time, quantity=float(entry_fill["quantity"]),
        )
        if exit_fill.get("status") != "FILLED":
            row.update(status=exit_fill.get("status", "NON_COMPARABLE"), reason=exit_fill.get("reason"), data_quality="MISSING")
            return row
        entry_price = float(entry_fill["vwap"])
        exit_price = float(exit_fill["vwap"])
        row["fill_type"] = "OBSERVED_QUOTE_PAPER"
        row["quote_age_seconds"] = max(float(entry_fill["quote_age_seconds"]), float(exit_fill["quote_age_seconds"]))
        spread_bps = None
    else:
        entry_price = entry_open
        exit_price = exit_close
        row["fill_type"] = "OHLC_NEXT_OPEN_REFERENCE"
        spread_bps = None
    gross = _gross_bps(meta["side"], entry_price, exit_price)
    row.update(
        status="FILLED",
        reason="NEXT_5M_OPEN",
        decision_time=decision_time.isoformat(),
        fill_time=entry_time.isoformat(),
        entry_price=entry_price,
        exit_time=exit_time.isoformat(),
        exit_price=exit_price,
        gross_return_bps=gross,
        net_return_bps=gross - float(fee_bps_round_trip),
        fee_bps=float(fee_bps_round_trip),
        spread_bps=spread_bps,
        slippage_bps=0.0,
        funding_bps=0.0,
        data_quality="COMPLETE",
    )
    return row


def _baseline_row(event: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    row = _row_base(event, meta, mode="BASE_1H_REFERENCE", timing_variant="parent_schedule")
    entry = _price(event.get("entry_price"))
    exit_price = _price(event.get("exit_price"))
    net = event.get("net_return_bps")
    gross = event.get("gross_return_bps")
    if entry is None or exit_price is None or net is None or gross is None:
        row.update(status="NON_COMPARABLE", reason="PARENT_LEDGER_FIELDS_MISSING", data_quality="INCOMPLETE")
        return row
    row.update(
        status="REFERENCE",
        reason="PARENT_LEDGER",
        decision_time=timestamp_iso(meta["signal_time"] + pd.Timedelta(hours=1)),
        fill_time=timestamp_iso(event.get("entry_time", meta["planned_entry_time"])),
        entry_price=entry,
        exit_time=timestamp_iso(event.get("exit_time")),
        exit_price=exit_price,
        gross_return_bps=float(gross),
        net_return_bps=float(net),
        fee_bps=float(event.get("cost_bps", 0.0) or 0.0),
        data_quality="PARENT_LEDGER",
        fill_type="PARENT_REFERENCE",
    )
    return row


def _matched_diagnostics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    base = {row["event_id"]: row for row in rows if row.get("mode") == "BASE_1H_REFERENCE"}
    filled = [row for row in rows if row.get("mode") != "BASE_1H_REFERENCE" and row.get("status") == "FILLED"]
    winner_sacrificed = 0
    loser_saved = 0
    winner_cost_bps = 0.0
    loser_benefit_bps = 0.0
    for row in filled:
        parent_id = row.get("parent_event_id")
        parent = base.get(parent_id)
        if parent is None:
            continue
        b, v = parent.get("net_return_bps"), row.get("net_return_bps")
        if b is None or v is None:
            continue
        if float(b) > 0 and float(v) <= 0:
            winner_sacrificed += 1
            winner_cost_bps += float(b) - float(v)
        if float(b) <= 0 and float(v) > float(b):
            loser_saved += 1
            loser_benefit_bps += float(v) - float(b)
    return {
        "matched_fills": len(filled),
        "winner_sacrificed_count": winner_sacrificed,
        "winner_sacrificed_bps": winner_cost_bps,
        "loser_improved_count": loser_saved,
        "loser_improved_bps": loser_benefit_bps,
    }


def run_overlay(
    parent_events: pd.DataFrame | Sequence[Mapping[str, Any]],
    five_minute_frames: Mapping[str, pd.DataFrame],
    *,
    candidate_id: str | None = None,
    candidate_version: str | None = None,
    spec: ExecutionOverlaySpec | None = None,
    quote_frames: Mapping[str, Any] | None = None,
    fee_bps_round_trip: float = 20.0,
    run_id: str = "execution_overlay_contract_smoke",
) -> dict[str, Any]:
    spec = spec or ExecutionOverlaySpec()
    valid, errors = spec.validate()
    if not valid:
        raise ValueError(f"invalid execution overlay spec: {errors}")
    events = _normalize_parent_events(parent_events, candidate_id=candidate_id, candidate_version=candidate_version)
    frames = {str(symbol).upper().replace("USDT", ""): five_minute_index(frame) for symbol, frame in five_minute_frames.items()}
    rows: list[dict[str, Any]] = []
    parent_errors: list[dict[str, Any]] = []
    for event in events.to_dict("records"):
        try:
            meta = validate_parent_event(event)
            frame = frames.get(meta["symbol"])
            if frame is None:
                raise ValueError(f"missing 5m frame for {meta['symbol']}")
            base = _baseline_row(event, meta)
            rows.append(base)
            for offset in spec.timing_offsets:
                rows.append(_replay_variant(event, meta, frame, offset=int(offset), mode="5M_ATTRIBUTION_OHLC", fee_bps_round_trip=fee_bps_round_trip, quote_frames=quote_frames))
                rows.append(_replay_variant(event, meta, frame, offset=int(offset), mode="5M_EXECUTABLE_QUOTE", fee_bps_round_trip=fee_bps_round_trip, quote_frames=quote_frames))
        except Exception as exc:
            parent_errors.append({"event": _safe(event), "error": f"{type(exc).__name__}: {exc}"})
    grouped: dict[str, Any] = {}
    for mode in MODES:
        for variant in ("parent_schedule", *(f"offset_{x}" for x in TIMING_OFFSETS)):
            subset = [row for row in rows if row.get("mode") == mode and row.get("timing_variant") == variant]
            if subset:
                grouped[f"{mode}:{variant}"] = {
                    **_summary(subset),
                    **_matched_diagnostics(subset + [r for r in rows if r.get("mode") == "BASE_1H_REFERENCE"]),
                    "rows": len(subset),
                }
    checks = {
        "parent_signal_parity": {"status": "PASS" if not parent_errors else "FAIL", "reason": "frozen parent events validated" if not parent_errors else "parent event validation failed"},
        "timing_window": {"status": "PASS", "reason": "12 closed 5m bars and explicit expiry"},
        "next_open_fill": {"status": "PASS", "reason": "decision uses closed 5m bar and fills next open"},
        "horizon_reanchoring": {"status": "PASS", "reason": "exit index is calculated from actual 5m entry"},
        "quote_freshness_depth": {"status": "NOT_VALIDATED" if not quote_frames else "PASS", "reason": "quote archive absent; OHLC is not treated as executable" if not quote_frames else "quote adapter applied"},
        "cost_monotonicity": {"status": "NOT_VALIDATED", "reason": "single contract cost profile; stress matrix is a later registered run"},
        "independent_signal": {"status": "NON_COMPARABLE", "reason": "overlay consumes frozen parent ledger; it does not reimplement the signal"},
        "portfolio_risk": {"status": "NON_COMPARABLE", "reason": "fixed-notional timing contract; no wallet or sizing"},
    }
    contract_status = "PASS" if not parent_errors else "RESEARCH_MORE"
    quote_status = "RESEARCH_MORE" if quote_frames else "NON_COMPARABLE"
    return {
        "schema_version": OVERLAY_SCHEMA_VERSION,
        "run_id": run_id,
        "overlay_id": spec.overlay_id,
        "overlay_version": spec.overlay_version,
        "spec": spec.to_dict(),
        "input_hash": canonical_hash([_safe(row) for row in events.to_dict("records")]),
        "parent_event_count": int(len(events)),
        "parent_errors": parent_errors,
        "modes": list(MODES),
        "timing_offsets": list(spec.timing_offsets),
        "rows": rows,
        "metrics": grouped,
        "checks": checks,
        "status": {
            "contract_status": contract_status,
            "scientific_status": "NOT_VALIDATED",
            "economic_status": quote_status,
            "observation_eligibility": "BLOCKED",
            "installation_status": "UNCHANGED",
        },
        "active_shadow_unchanged": True,
        "live_execution_enabled": False,
    }


def write_run(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    """Persist JSON, Markdown and Parquet evidence; never emit CSV."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    rows = list(result.get("rows", []))
    ledger = directory / "ledger.parquet"
    pd.DataFrame(rows).to_parquet(ledger, index=False)
    evidence = directory / "evidence.json"
    evidence.write_text(json.dumps(_safe(result), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    baseline = directory / "baseline_comparison.json"
    baseline.write_text(
        json.dumps(
            {
                "status": "NOT_VALIDATED",
                "reason": "Contract/timing study; no timing variant is selected",
                "control": "BASE_1H_REFERENCE",
                "metrics": result.get("metrics", {}),
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    environment = directory / "environment.json"
    environment.write_text(
        json.dumps(
            {
                "python": sys.version,
                "platform": platform.platform(),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "overlay_runner": OVERLAY_ID,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    report = directory / "report.md"
    status = result["status"]
    lines = [
        f"# {result['overlay_id']} — {result['run_id']}",
        "",
        "Research-only 1h parent / 5m timing and quote contract. No signal, stop, profit, sizing, or live configuration was changed.",
        "",
        "## Status",
        "",
        *[f"- **{key}**: {value}" for key, value in status.items()],
        "",
        "## Checks",
        "",
        *[f"- `{name}`: **{check['status']}** — {check['reason']}" for name, check in result["checks"].items()],
        "",
        "## Timing modes",
        "",
        "The parent schedule is the control. Offsets 0/1/3/6 are timing diagnostics and offset 12 is explicit expiry; no overlay variant is selected.",
        "",
        "## Limitation",
        "",
        "OHLC next-open rows are attribution references. Executable quote rows remain NON_COMPARABLE unless a timestamped bid/ask/depth archive is supplied.",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    artifacts = {
        "ledger": {"path": ledger.name, "sha256": _sha256(ledger)},
        "baseline_comparison": {"path": baseline.name, "sha256": _sha256(baseline)},
        "environment": {"path": environment.name, "sha256": _sha256(environment)},
        "human_report": {"path": report.name, "sha256": _sha256(report)},
    }
    research_report_path: Path | None = None
    report_contract_path: Path | None = None
    registration_path = result.get("registration_path")
    candidate_ids = sorted({str(row.get("candidate_id")) for row in rows if row.get("candidate_id")})
    candidate_versions = sorted({str(row.get("candidate_version")) for row in rows if row.get("candidate_version")})
    if registration_path and len(candidate_ids) == 1 and len(candidate_versions) == 1:
        from analysis.strategy_factory import research_governance as governance

        root = Path(__file__).resolve().parents[2]
        def root_relative(path: Path) -> str:
            return path.resolve().relative_to(root).as_posix()

        artifacts = {
            "ledger": {"path": root_relative(ledger), "sha256": _sha256(ledger)},
            "baseline_comparison": {"path": root_relative(baseline), "sha256": _sha256(baseline)},
            "environment": {"path": root_relative(environment), "sha256": _sha256(environment)},
            "human_report": {"path": root_relative(report), "sha256": _sha256(report)},
        }
        registration_file = Path(str(registration_path))
        if not registration_file.is_absolute():
            registration_file = root / registration_file
        registration_ref = {"path": registration_file.resolve().relative_to(root).as_posix(), "sha256": governance.file_hash(registration_file)}
        plan = json.loads((root / governance.STORE / registration_file.parent.name / "registration.json").read_text(encoding="utf-8"))["plan"]
        split = plan["split"]
        signal_times = pd.to_datetime([row["signal_time"] for row in rows if row.get("mode") == "BASE_1H_REFERENCE"], utc=True)
        window_bounds = {
            "train_diagnostic": (None, pd.Timestamp(split["train_end"])),
            "evaluation": (pd.Timestamp(split["evaluation_start"]), pd.Timestamp(split["holdout_start"])),
            "holdout": (pd.Timestamp(split["holdout_start"]), None),
            "recent_120d": (signal_times.max() - pd.Timedelta(days=120) if len(signal_times) else None, None),
        }

        def contract_metrics(window_name: str) -> dict[str, Any]:
            left, right = window_bounds[window_name]
            subset = [
                row
                for row in rows
                if row.get("mode") == "BASE_1H_REFERENCE"
                and (left is None or pd.Timestamp(row["signal_time"]) >= left)
                and (right is None or pd.Timestamp(row["signal_time"]) < right)
            ]
            summary = _summary(subset)
            gross = [float(row["gross_return_bps"]) for row in subset if row.get("gross_return_bps") is not None]
            return {
                "return_basis": "unlevered_fixed_notional_bps",
                "trade_count": int(summary["trades"] or 0),
                "net_bps": float(summary["net_bps"] or 0.0),
                "gross_winner_bps": float(sum(x for x in gross if x > 0.0)),
                "gross_loser_bps": float(sum(x for x in gross if x < 0.0)),
                "max_dd_bps": float(summary["max_drawdown_bps"] or 0.0),
            }

        research_report = {
            "schema_version": "research_report_v1",
            "experiment_id": plan["experiment_id"],
            "candidate_id": candidate_ids[0],
            "candidate_version": candidate_versions[0],
            "registration": registration_ref,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "training_pnl_included_in_headline": False,
            "ledger_dimensions": {"scenario_id": "execution_overlay_contract_timing", "engine": "execution_overlay_runner_v1"},
            "selected_trial_id": "parent_schedule_control",
            "trials": [
                {"trial_id": "parent_schedule_control", "status": "RESEARCH_MORE", "artifact": {"path": root_relative(evidence), "sha256": _sha256(evidence)}}
            ]
            + [
                {"trial_id": f"offset_{offset}", "status": "RESEARCH_MORE", "artifact": {"path": root_relative(evidence), "sha256": _sha256(evidence)}}
                for offset in (0, 1, 3, 6, 12)
            ],
            "artifacts": artifacts,
            "metrics": {name: contract_metrics(name) for name in ("train_diagnostic", "evaluation", "holdout", "recent_120d")},
            "checks": {
                name: {"status": "NOT_VALIDATED", "reason": "Contract/timing evidence is not scientific or economic acceptance evidence"}
                for name in governance.CHECKS
            },
            "conclusion": "Timing contract replay completed. No 5m variant selected; quote execution remains non-comparable without timestamped quote/depth archive. Shadow and live remain blocked.",
        }
        research_report_path = directory / "research_report.json"
        research_report_path.write_text(json.dumps(research_report, ensure_ascii=False, indent=2), encoding="utf-8")
        report_contract = governance.validate_report(research_report)
        report_contract_path = directory / "report_contract.json"
        report_contract_path.write_text(json.dumps(report_contract, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = directory / "manifest.json"
    manifest_payload = {
        "schema_version": OVERLAY_SCHEMA_VERSION,
        "run_id": result["run_id"],
        "overlay_id": result["overlay_id"],
        "input_hash": result["input_hash"],
        "ledger_sha256": _sha256(ledger),
        "evidence_sha256": _sha256(evidence),
        "research_report_sha256": _sha256(research_report_path) if research_report_path else None,
        "report_contract_sha256": _sha256(report_contract_path) if report_contract_path else None,
        "active_shadow_unchanged": True,
        "live_execution_enabled": False,
    }
    manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    paths = {name: str(path) for name, path in (("manifest", manifest), ("evidence", evidence), ("report", report), ("ledger", ledger), ("baseline_comparison", baseline), ("environment", environment))}
    if research_report_path:
        paths["research_report"] = str(research_report_path)
    if report_contract_path:
        paths["report_contract"] = str(report_contract_path)
    return paths


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_frame(path: Path) -> pd.DataFrame:
    return five_minute_index(pd.read_parquet(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-ledger", type=Path, required=True)
    parser.add_argument("--five-minute-dir", type=Path, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--candidate-version", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="execution_overlay_contract_run")
    parser.add_argument("--fee-bps-round-trip", type=float, default=20.0)
    parser.add_argument("--registration", type=Path, default=None)
    args = parser.parse_args()
    frames = {
        symbol: _load_frame(args.five_minute_dir / f"{symbol}USDT_5m.parquet")
        for symbol in ("BTC", "ETH", "SOL")
    }
    events = pd.read_parquet(args.parent_ledger)
    result = run_overlay(
        events,
        frames,
        candidate_id=args.candidate_id,
        candidate_version=args.candidate_version,
        fee_bps_round_trip=args.fee_bps_round_trip,
        run_id=args.run_id,
    )
    if args.registration:
        result["registration_path"] = str(args.registration)
    paths = write_run(result, args.output_dir)
    print(json.dumps({"status": result["status"], "paths": paths}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
