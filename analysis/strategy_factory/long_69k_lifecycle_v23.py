# -*- coding: utf-8 -*-
"""Execution-grade lifecycle research for the frozen 69k LONG parent.

This runner is intentionally an *overlay laboratory*.  It never alters the
frozen parent source signal, writes no active strategy and cannot create a
shadow bundle.  Its purpose is to move the remaining lifecycle questions onto
one explicit 5m execution contract:

    parent entry -> closed-bar continuation -> add -> independent add exit
                 -> partial de-risk / parent exit -> wallet risk replay

The report labels every scenario ``RESEARCH_MORE`` until its own walk-forward,
lockbox, stress and independent-engine parity have passed.  In particular, a
large 1h MFE is never treated as an executable take-profit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import weakref

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.lifecycle_contract import (  # noqa: E402
    AddAllocationRule,
    DeRiskRule,
    ExtensionRule,
    LegResult,
    LegSpec,
    LifecycleDataError,
    allocate_add,
    path_state,
    replay_long_leg,
)
from analysis.strategy_factory.lifecycle_reference import replay_fixed_long_reference  # noqa: E402
from analysis.strategy_factory.long_69k_overlay_budget_replay_v21 import (  # noqa: E402
    DEFAULT_ADD_OVERLAY_BUDGET_PCT,
    _replay,
)


VERSION = "long_69k_lifecycle_v23"
SYMBOLS = ("BTC", "ETH", "SOL")
PARENT_HORIZON_HOURS = 48
EXTENSION_HOURS = 24
MAX_PARENT_EXTENSIONS = 2
ADD_HORIZON_HOURS = (12, 24, 36, 48)
ADD_STOP_BPS = 1000.0
PARENT_STOP_BPS = 600.0
BASE_COST_BPS = 20.0
FIVE_MINUTES_PER_HOUR = 12
PARENT_RISK_MULTIPLE = 0.05 / (0.06 + 0.004)
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_lifecycle_v23_5m_20260831.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_lifecycle_v23_5m_ledger_20260831.csv"
SOURCE_LEDGER = ROOT / "analysis/reports/long_69k_asymmetric_pyramid_v20_ledger_730d_20260830.csv"
SOURCE_VARIANT = "first4_second5_add075_025"
_TIMESTAMP_LOOKUPS: dict[int, tuple[weakref.ReferenceType[pd.DataFrame], dict[int, int]]] = {}


@dataclass(frozen=True)
class LifecycleProfile:
    profile_id: str
    parent_execution: str
    add_horizon_hours: int
    add_de_risk: bool
    dynamic_add_size: bool


PROFILES: tuple[LifecycleProfile, ...] = (
    LifecycleProfile("frozen_parent_add_h12_fixed", "FROZEN_REFERENCE", 12, False, False),
    LifecycleProfile("frozen_parent_add_h24_fixed", "FROZEN_REFERENCE", 24, False, False),
    LifecycleProfile("frozen_parent_add_h36_fixed", "FROZEN_REFERENCE", 36, False, False),
    LifecycleProfile("frozen_parent_add_h48_fixed", "FROZEN_REFERENCE", 48, False, False),
    LifecycleProfile("frozen_parent_add_h24_partial_derisk", "FROZEN_REFERENCE", 24, True, False),
    LifecycleProfile("frozen_parent_add_h24_dynamic_size", "FROZEN_REFERENCE", 24, False, True),
    LifecycleProfile("frozen_parent_add_h24_dynamic_size_derisk", "FROZEN_REFERENCE", 24, True, True),
    LifecycleProfile("parent_dynamic_48_72_96_add_h24_dynamic_size_derisk", "DYNAMIC_5M", 24, True, True),
)


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_naive(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _iso(value: Any) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _locate(frame: pd.DataFrame, value: Any) -> int | None:
    target = _utc_naive(value)
    index = frame.index
    if index.tz is not None:
        target = target.tz_localize("UTC")
    cached = _TIMESTAMP_LOOKUPS.get(id(frame))
    lookup = cached[1] if cached is not None and cached[0]() is frame else None
    if lookup is None:
        # Pandas ``get_indexer`` coerces the complete 700k-row DatetimeIndex
        # for every scalar query on this runtime.  A one-time integer-ns map
        # preserves exact-match semantics and keeps the research replay usable.
        lookup = {int(stamp.value): int(position) for position, stamp in enumerate(index)}
        _TIMESTAMP_LOOKUPS[id(frame)] = (weakref.ref(frame), lookup)
    return lookup.get(int(target.value))


def _require_contiguous(frame: pd.DataFrame, *, start: int, end: int) -> None:
    """Reject a leg path crossing a missing 5m candle instead of bridging it."""

    if start < 0 or end >= len(frame) or end < start:
        raise LifecycleDataError("requested 5m path is outside archive coverage")
    stamps = frame.index[start : end + 1]
    intervals = stamps[1:] - stamps[:-1]
    if len(intervals) and not bool(np.all(intervals == pd.Timedelta(minutes=5))):
        raise LifecycleDataError("5m candle continuity gap inside lifecycle path")


def _summary(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    positive, negative = array[array > 0.0], array[array < 0.0]
    equity = np.cumsum(array)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    drawdown = float(np.max(peak[1:] - equity)) if len(array) else 0.0
    return {
        "closed_trades": int(len(array)),
        "positive_trades": int(len(positive)),
        "negative_trades": int(len(negative)),
        "net_return_bps": float(array.sum()) if len(array) else 0.0,
        "winner_bps": float(positive.sum()) if len(positive) else 0.0,
        "loser_bps": float(negative.sum()) if len(negative) else 0.0,
        "profit_factor": float(positive.sum() / abs(negative.sum())) if len(negative) else None,
        "max_drawdown_bps": drawdown,
        "worst_return_bps": float(array.min()) if len(array) else None,
        "median_return_bps": float(np.median(array)) if len(array) else None,
    }


def _load_five_minute_frames() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        path = ROOT / "data/historical" / f"{symbol}USDT_5m.parquet"
        if not path.exists():
            raise LifecycleDataError(f"missing 5m archive: {path}")
        frame = pd.read_parquet(path)
        if "timestamp" not in frame.columns:
            raise LifecycleDataError(f"{symbol} 5m archive has no timestamp column")
        stamps = pd.to_datetime(frame.pop("timestamp"), unit="ms", errors="coerce", utc=True)
        if stamps.isna().any():
            raise LifecycleDataError(f"{symbol} 5m archive has invalid timestamps")
        frame.index = pd.DatetimeIndex(stamps).tz_localize(None)
        frame = frame.sort_index()
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise LifecycleDataError(f"{symbol} 5m index is not datetime")
        # The data loader normally returns UTC-naive bars.  Keep one standard
        # here so a missing exact bar is surfaced as non-comparable, not
        # silently rounded to a neighbouring candle.
        if frame.index.tz is not None:
            frame = frame.copy()
            frame.index = frame.index.tz_convert("UTC").tz_localize(None)
        frames[symbol] = frame
    return frames


def _source_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the immutable v20 source ledger instead of rebuilding the core.

    Rebuilding the frozen 250-parent source runs several old research layers
    and is both slow and a reproducibility risk.  The selected v20 ledger is
    the explicit source input for v21, so it is the correct versioned event
    source for lifecycle research too.
    """

    if not SOURCE_LEDGER.exists():
        raise LifecycleDataError(f"missing frozen source ledger: {SOURCE_LEDGER}")
    frame = pd.read_csv(SOURCE_LEDGER)
    selected = frame.loc[frame["variant"].astype(str).eq(SOURCE_VARIANT)].copy()
    if len(selected) != 250 or selected["trade_id"].duplicated().any():
        raise LifecycleDataError(
            f"expected exactly 250 unique frozen source rows for {SOURCE_VARIANT}, got {len(selected)}"
        )
    bool_columns = ("add1_triggered", "add2_triggered", "parent_protected", "future_mfe_used")
    for column in bool_columns:
        if column in selected.columns:
            selected[column] = selected[column].astype(str).str.lower().eq("true")
    for column in selected.columns:
        if column.endswith("_fraction") or column.endswith("_bps") or column.endswith("_price"):
            selected[column] = pd.to_numeric(selected[column], errors="coerce")
    selected = selected.sort_values(["signal_time", "symbol", "trade_id"], kind="stable")
    return selected.to_dict(orient="records"), {
        "source_ledger": str(SOURCE_LEDGER.relative_to(ROOT)).replace("\\", "/"),
        "source_ledger_sha256": _sha256(SOURCE_LEDGER),
        "source_variant": SOURCE_VARIANT,
        "source_trade_count": int(len(selected)),
    }


def _parent_spec(dynamic: bool) -> LegSpec:
    extension = (
        ExtensionRule(
            extension_bars=EXTENSION_HOURS * FIVE_MINUTES_PER_HOUR,
            min_return_bps=0.0,
            max_bars_since_high=36,  # 3 hours without a high is already weak.
            min_efficiency=0.10,
            min_momentum_bps=0.0,
        )
        if dynamic
        else None
    )
    return LegSpec(
        leg_id="parent",
        max_horizon_bars=PARENT_HORIZON_HOURS * FIVE_MINUTES_PER_HOUR,
        hard_stop_bps=PARENT_STOP_BPS,
        fees_bps=BASE_COST_BPS,
        extension_rule=extension,
        max_extensions=MAX_PARENT_EXTENSIONS if dynamic else 0,
    )


def _add_spec(profile: LifecycleProfile, leg_no: int) -> LegSpec:
    de_risk = DeRiskRule(
        enabled=profile.add_de_risk,
        activation_mfe_bps=300.0,
        stale_bars=12 * FIVE_MINUTES_PER_HOUR,
        giveback_fraction=0.70,
        max_recent_momentum_bps=0.0,
        reduce_fraction=0.50,
    )
    return LegSpec(
        leg_id=f"add{leg_no}",
        max_horizon_bars=int(profile.add_horizon_hours * FIVE_MINUTES_PER_HOUR),
        hard_stop_bps=ADD_STOP_BPS,
        fees_bps=BASE_COST_BPS,
        decision_lookback_bars=6 * FIVE_MINUTES_PER_HOUR,
        de_risk_rule=de_risk,
    )


def _allocate_fraction(
    frame: pd.DataFrame,
    entry_index: int,
    *,
    parent_entry_index: int,
    parent_fraction: float,
) -> tuple[float, dict[str, Any]]:
    """Produce a transparent 5m state allocation at the add decision point."""

    decision_index = max(0, entry_index - 1)
    state = path_state(
        frame,
        entry_index=parent_entry_index,
        index=decision_index,
        lookback_bars=6 * FIVE_MINUTES_PER_HOUR,
    )
    allocation = allocate_add(
        state,
        parent_notional_usd=PARENT_RISK_MULTIPLE,
        parent_wallet_usd=1.0,
        rule=AddAllocationRule(),
    )
    # The allocator uses a normalized parent path starting at its own entry.
    # It is a conservative cap: a 5m state can never enlarge the existing
    # causal 1h add fraction until its score mapping is independently proven.
    fraction = min(float(parent_fraction), float(allocation.actual_parent_notional_fraction)) if allocation.eligible else 0.0
    return fraction, {**asdict(allocation), "state": asdict(state)}


def _result_row(result: LegResult) -> dict[str, Any]:
    payload = result.as_dict()
    payload["partial_exit_count"] = len(result.partial_exits)
    return payload


def _replay_trade(
    source: dict[str, Any],
    frame: pd.DataFrame,
    profile: LifecycleProfile,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Run one parent plus its source-authorized add legs on the 5m contract."""

    errors: list[str] = []
    row = dict(source)
    parent_entry = _locate(frame, source["parent_entry_time"])
    if parent_entry is None:
        return row, [], ["PARENT_ENTRY_5M_MISSING"]
    if profile.parent_execution == "FROZEN_REFERENCE":
        parent_exit_index = _locate(frame, source["parent_exit_time"])
        if parent_exit_index is None:
            return row, [], ["PARENT_EXIT_5M_MISSING"]
        parent_exit_price = float(frame["open"].iloc[parent_exit_index])
        ledger = [{
            "trade_id": source["trade_id"], "symbol": source["symbol"], "profile": profile.profile_id,
            "leg": "parent", "status": "REFERENCE", "entry_index": parent_entry,
            "entry_time": _iso(frame.index[parent_entry]), "entry_price": float(frame["open"].iloc[parent_entry]),
            "exit_index": parent_exit_index, "exit_time": _iso(frame.index[parent_exit_index]),
            "exit_price": parent_exit_price, "exit_reason": str(source["parent_exit_reason"]),
            "net_return_bps": float(source["parent_net_return_bps"]), "gross_return_bps": None,
            "partial_exit_count": 0, "parent_execution": "FROZEN_REFERENCE",
        }]
    elif profile.parent_execution == "DYNAMIC_5M":
        try:
            _require_contiguous(
                frame,
                start=parent_entry,
                end=min(
                    len(frame) - 1,
                    parent_entry + (PARENT_HORIZON_HOURS + EXTENSION_HOURS * MAX_PARENT_EXTENSIONS) * FIVE_MINUTES_PER_HOUR + 1,
                ),
            )
        except LifecycleDataError as exc:
            return row, [], [f"PARENT_PATH:{exc}"]
        parent = replay_long_leg(frame, entry_index=parent_entry, spec=_parent_spec(True))
        ledger = [{"trade_id": source["trade_id"], "symbol": source["symbol"], "profile": profile.profile_id, "leg": "parent", **_result_row(parent), "parent_execution": "DYNAMIC_5M"}]
        if parent.status != "CLOSED" or parent.exit_index is None or parent.exit_price is None:
            return row, ledger, [f"PARENT_{parent.status}"]
        parent_exit_index = int(parent.exit_index)
        parent_exit_price = float(parent.exit_price)
        row.update(
            {
                "parent_exit_time": _iso(frame.index[parent_exit_index]),
                "parent_net_return_bps": float(parent.net_return_bps or 0.0),
                "parent_exit_reason": parent.exit_reason,
            }
        )
    else:
        return row, [], [f"UNKNOWN_PARENT_EXECUTION:{profile.parent_execution}"]
    for leg_no in (1, 2):
        key = f"add{leg_no}"
        if not bool(source.get(f"{key}_triggered")):
            row[f"{key}_triggered"] = False
            row[f"{key}_fraction"] = 0.0
            continue
        entry = _locate(frame, source.get(f"{key}_trigger_time"))
        if entry is None:
            errors.append(f"{key.upper()}_ENTRY_5M_MISSING")
            continue
        if entry >= parent_exit_index:
            row[f"{key}_triggered"] = False
            row[f"{key}_fraction"] = 0.0
            ledger.append({
                "trade_id": source["trade_id"], "symbol": source["symbol"], "profile": profile.profile_id,
                "leg": key, "status": "SKIPPED", "exit_reason": "PARENT_ALREADY_CLOSED", "entry_index": entry,
            })
            continue
        try:
            _require_contiguous(
                frame,
                start=entry,
                end=min(
                    parent_exit_index,
                    entry + profile.add_horizon_hours * FIVE_MINUTES_PER_HOUR + 1,
                ),
            )
        except LifecycleDataError as exc:
            errors.append(f"{key.upper()}_PATH:{exc}")
            continue
        result = replay_long_leg(
            frame,
            entry_index=entry,
            spec=_add_spec(profile, leg_no),
            forced_exit_index=parent_exit_index,
            forced_exit_price=parent_exit_price,
            forced_exit_reason="PARENT_EXIT",
        )
        ledger.append({"trade_id": source["trade_id"], "symbol": source["symbol"], "profile": profile.profile_id, "leg": key, **_result_row(result)})
        if result.status != "CLOSED" or result.exit_index is None:
            errors.append(f"{key.upper()}_{result.status}")
            continue
        fraction = float(source.get(f"{key}_fraction", 0.0) or 0.0)
        allocation: dict[str, Any] | None = None
        if profile.dynamic_add_size:
            try:
                fraction, allocation = _allocate_fraction(
                    frame,
                    entry,
                    parent_entry_index=parent_entry,
                    parent_fraction=fraction,
                )
            except LifecycleDataError as exc:
                errors.append(f"{key.upper()}_ALLOCATION_STATE:{exc}")
                continue
        if fraction <= 0.0:
            row[f"{key}_triggered"] = False
            row[f"{key}_fraction"] = 0.0
            ledger[-1]["allocation"] = allocation
            ledger[-1]["status"] = "SKIPPED"
            ledger[-1]["exit_reason"] = "DYNAMIC_ALLOCATION_VETO"
            continue
        row.update(
            {
                f"{key}_triggered": True,
                f"{key}_trigger_time": _iso(frame.index[entry]),
                f"{key}_exit_time": _iso(frame.index[result.exit_index]),
                f"{key}_net_return_bps": float(result.net_return_bps or 0.0),
                f"{key}_fraction": fraction,
                f"{key}_exit_reason": result.exit_reason,
            }
        )
        ledger[-1]["allocation"] = allocation
        if not profile.add_de_risk:
            reference = replay_fixed_long_reference(
                frame,
                entry_index=entry,
                horizon_bars=_add_spec(profile, leg_no).max_horizon_bars,
                hard_stop_bps=ADD_STOP_BPS,
                fees_bps=BASE_COST_BPS,
                forced_exit_index=parent_exit_index,
                forced_exit_price=parent_exit_price,
                forced_exit_reason="PARENT_EXIT",
            )
            ledger[-1]["independent_reference"] = reference
            ledger[-1]["independent_parity"] = bool(
                int(reference["exit_index"]) == int(result.exit_index)
                and str(reference["exit_reason"]) == str(result.exit_reason)
                and math.isclose(float(reference["net_return_bps"]), float(result.net_return_bps or 0.0), abs_tol=1e-9)
            )
    return row, ledger, errors


def _leg_metrics(ledger: list[dict[str, Any]], leg: str) -> dict[str, Any]:
    rows = [item for item in ledger if item.get("leg") == leg and item.get("status") in {"CLOSED", "REFERENCE"}]
    values = [float(item["net_return_bps"]) for item in rows if item.get("net_return_bps") is not None]
    reasons: dict[str, int] = {}
    for item in rows:
        reason = str(item.get("exit_reason", "UNKNOWN"))
        reasons[reason] = reasons.get(reason, 0) + 1
    return {"summary": _summary(values), "exit_reasons": reasons, "partial_exit_count": int(sum(item.get("partial_exit_count", 0) or 0 for item in rows))}


def _independent_parity(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [item for item in ledger if item.get("leg") in {"add1", "add2"} and item.get("independent_parity") is not None]
    if not rows:
        return {"status": "NOT_APPLICABLE", "checked_legs": 0, "mismatch_count": 0}
    mismatch = [item for item in rows if item.get("independent_parity") is not True]
    return {
        "status": "PASS" if not mismatch else "FAIL",
        "checked_legs": len(rows),
        "mismatch_count": len(mismatch),
        "examples": [
            {"trade_id": item.get("trade_id"), "leg": item.get("leg"), "contract": {"exit_index": item.get("exit_index"), "exit_reason": item.get("exit_reason"), "net_return_bps": item.get("net_return_bps")}, "reference": item.get("independent_reference")}
            for item in mismatch[:10]
        ],
    }


def _trade_level_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one auditable parent/add result per source trade.

    This deliberately does not call the compounded wallet curve a trade-level
    backtest.  The two are reported separately: these rows support temporal
    validation; the wallet replay captures overlap and shared risk capacity.
    """

    output: list[dict[str, Any]] = []
    for row in rows:
        parent = float(row.get("parent_net_return_bps", 0.0) or 0.0)
        add1 = float(row.get("add1_net_return_bps", 0.0) or 0.0) * float(row.get("add1_fraction", 0.0) or 0.0)
        add2 = float(row.get("add2_net_return_bps", 0.0) or 0.0) * float(row.get("add2_fraction", 0.0) or 0.0)
        output.append(
            {
                "trade_id": str(row["trade_id"]),
                "signal_time": _utc_naive(row["signal_time"]),
                "symbol": str(row["symbol"]),
                "parent_net_return_bps": parent,
                "add_incremental_bps": add1 + add2,
                "combined_net_return_bps": parent + add1 + add2,
            }
        )
    return sorted(output, key=lambda item: (item["signal_time"], item["symbol"], item["trade_id"]))


def _temporal_validation(rows: list[dict[str, Any]], *, seed: int = 20260831) -> dict[str, Any]:
    if not rows:
        return {"status": "NO_ROWS"}
    n = len(rows)
    train_end, tune_end = int(n * 0.60), int(n * 0.80)
    recent_start = rows[-1]["signal_time"] - pd.Timedelta(days=120)

    def metrics(selection: list[dict[str, Any]]) -> dict[str, Any]:
        parent = _summary(item["parent_net_return_bps"] for item in selection)
        combined = _summary(item["combined_net_return_bps"] for item in selection)
        incremental = _summary(item["add_incremental_bps"] for item in selection)
        return {"parent": parent, "combined": combined, "add_incremental": incremental}

    folds: list[dict[str, Any]] = []
    for fold in range(5):
        start, end = int(n * fold / 5), int(n * (fold + 1) / 5)
        sample = rows[start:end]
        value = metrics(sample)
        folds.append({"fold": fold + 1, "trade_count": len(sample), **value})
    rng = np.random.default_rng(seed)
    increments = np.asarray([item["add_incremental_bps"] for item in rows], dtype=float)
    bootstrap = np.asarray([rng.choice(increments, size=len(increments), replace=True).sum() for _ in range(1000)], dtype=float)
    return {
        "full": metrics(rows),
        "train": metrics(rows[:train_end]),
        "tune": metrics(rows[train_end:tune_end]),
        "lockbox": metrics(rows[tune_end:]),
        "recent_120d": metrics([item for item in rows if item["signal_time"] >= recent_start]),
        "walk_forward": {
            "folds": folds,
            "positive_add_incremental_folds": int(sum(fold["add_incremental"]["net_return_bps"] > 0.0 for fold in folds)),
        },
        "monte_carlo_add_incremental": {
            "runs": 1000,
            "p05_bps": float(np.percentile(bootstrap, 5)),
            "median_bps": float(np.percentile(bootstrap, 50)),
            "p95_bps": float(np.percentile(bootstrap, 95)),
        },
        "scope_note": "trade-level direct-return validation; wallet overlap/compounding is reported separately",
    }


def _timing_controls(
    source_rows: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    profile: LifecycleProfile,
    *,
    random_runs: int = 20,
    seed: int = 20260831,
) -> dict[str, Any]:
    """Test whether a fixed add trigger beats nearby/random timing.

    This is deliberately a *control*, never an alternative executable rule.
    It keeps the source-authorized parent and leg size fixed, then asks whether
    moving the same add one hour early/late or to a random eligible 5m point in
    the parent lifetime does better.  A timing claim must beat these controls.
    """

    if profile.parent_execution != "FROZEN_REFERENCE" or profile.add_de_risk or profile.dynamic_add_size:
        return {
            "status": "NOT_APPLICABLE",
            "reason": "controls are first run only on fixed-size, no-de-risk frozen-parent profiles",
        }

    def replay_at_offset(row: dict[str, Any], leg_no: int, offset: int) -> float | None:
        key, frame = f"add{leg_no}", frames[str(row["symbol"])]
        if not bool(row.get(f"{key}_triggered")):
            return None
        entry = _locate(frame, row.get(f"{key}_trigger_time"))
        parent_entry = _locate(frame, row["parent_entry_time"])
        parent_exit = _locate(frame, row["parent_exit_time"])
        if entry is None or parent_entry is None or parent_exit is None:
            return None
        entry += int(offset)
        if entry <= parent_entry or entry >= parent_exit:
            return None
        end = min(parent_exit, entry + profile.add_horizon_hours * FIVE_MINUTES_PER_HOUR + 1)
        try:
            _require_contiguous(frame, start=entry, end=end)
            result = replay_long_leg(
                frame,
                entry_index=entry,
                spec=_add_spec(profile, leg_no),
                forced_exit_index=parent_exit,
                forced_exit_price=float(frame["open"].iloc[parent_exit]),
                forced_exit_reason="PARENT_EXIT",
            )
        except LifecycleDataError:
            return None
        if result.status != "CLOSED" or result.net_return_bps is None:
            return None
        return float(result.net_return_bps) * float(row.get(f"{key}_fraction", 0.0) or 0.0)

    actual: list[float] = []
    shifted: dict[str, list[float]] = {"minus_1h": [], "plus_1h": []}
    random_totals: list[float] = []
    rng = np.random.default_rng(seed)
    for row in source_rows:
        for leg_no in (1, 2):
            value = replay_at_offset(row, leg_no, 0)
            if value is None:
                continue
            actual.append(value)
            for label, offset in (("minus_1h", -FIVE_MINUTES_PER_HOUR), ("plus_1h", FIVE_MINUTES_PER_HOUR)):
                shifted_value = replay_at_offset(row, leg_no, offset)
                if shifted_value is not None:
                    shifted[label].append(shifted_value)
    # Sample one random entry for each original add per run.  It preserves the
    # parent lifetime but destroys the discovered trigger timing.
    for _ in range(random_runs):
        total = 0.0
        count = 0
        for row in source_rows:
            for leg_no in (1, 2):
                key, frame = f"add{leg_no}", frames[str(row["symbol"])]
                if not bool(row.get(f"{key}_triggered")):
                    continue
                parent_entry = _locate(frame, row["parent_entry_time"])
                parent_exit = _locate(frame, row["parent_exit_time"])
                if parent_entry is None or parent_exit is None:
                    continue
                latest = min(parent_exit - 1, parent_entry + 12 * FIVE_MINUTES_PER_HOUR)
                if latest <= parent_entry + 1:
                    continue
                random_entry = int(rng.integers(parent_entry + 1, latest + 1))
                original_entry = _locate(frame, row.get(f"{key}_trigger_time"))
                if original_entry is None:
                    continue
                value = replay_at_offset(row, leg_no, random_entry - original_entry)
                if value is not None:
                    total += value
                    count += 1
        if count:
            random_totals.append(total)
    actual_total = float(sum(actual))
    shifted_total = {name: float(sum(values)) for name, values in shifted.items()}
    random_p90 = float(np.percentile(random_totals, 90)) if random_totals else None
    passed = bool(
        actual
        and all(actual_total > value for value in shifted_total.values())
        and random_p90 is not None
        and actual_total > random_p90
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "actual_add_incremental_bps": actual_total,
        "actual_leg_count": len(actual),
        "shifted_add_incremental_bps": shifted_total,
        "random": {
            "runs": random_runs,
            "p05_bps": float(np.percentile(random_totals, 5)) if random_totals else None,
            "median_bps": float(np.percentile(random_totals, 50)) if random_totals else None,
            "p90_bps": random_p90,
        },
        "policy": "same source legs; +/- 1h controls and random 5m timing inside first 12 parent hours",
    }


def run(
    *,
    quick: bool = False,
    profile_ids: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_rows, source_diagnostics = _source_rows()
    frames = _load_five_minute_frames()
    profiles = PROFILES[:3] if quick else PROFILES
    if profile_ids:
        requested = set(profile_ids)
        profiles = tuple(profile for profile in profiles if profile.profile_id in requested)
        missing = requested.difference(profile.profile_id for profile in profiles)
        if missing:
            raise LifecycleDataError(f"unknown lifecycle profile(s): {sorted(missing)}")
    summaries: list[dict[str, Any]] = []
    report_ledger: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {
        symbol: {"rows": len(frame), "start": _iso(frame.index.min()), "end": _iso(frame.index.max())}
        for symbol, frame in frames.items()
    }
    for profile in profiles:
        lifecycle_rows: list[dict[str, Any]] = []
        leg_ledger: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for source in source_rows:
            row, legs, errors = _replay_trade(source, frames[str(source["symbol"])], profile)
            lifecycle_rows.append(row)
            leg_ledger.extend(legs)
            if errors:
                failures.append({"trade_id": source["trade_id"], "errors": errors})
        base: dict[str, Any] | None = None
        stress: dict[str, Any] | None = None
        wallet_ledger: list[dict[str, Any]] = []
        if not failures:
            base, base_ledger = _replay(lifecycle_rows, overlay_budget_pct=DEFAULT_ADD_OVERLAY_BUDGET_PCT, stress=False)
            stress, stress_ledger = _replay(lifecycle_rows, overlay_budget_pct=DEFAULT_ADD_OVERLAY_BUDGET_PCT, stress=True)
            wallet_ledger.extend([{"wallet_scenario": "base", **item} for item in base_ledger])
            wallet_ledger.extend([{"wallet_scenario": "stress", **item} for item in stress_ledger])
        temporal = (
            _temporal_validation(_trade_level_rows(lifecycle_rows))
            if not failures
            else {"status": "NON_COMPARABLE_INPUT", "reason": "one or more source events lack a complete 5m lifecycle path"}
        )
        input_comparability = "COMPARABLE" if not failures else "NON_COMPARABLE"
        comparison_scope = (
            "FROZEN_PARENT_ADD_OVERLAY"
            if profile.parent_execution == "FROZEN_REFERENCE"
            else "PARENT_CONTRACT_CHANGED_EXPLORATORY"
        )
        controls = _timing_controls(source_rows, frames, profile) if not failures else {"status": "NON_COMPARABLE_INPUT"}
        independent_parity = _independent_parity(leg_ledger)
        profile_summary = {
            "profile": asdict(profile),
            "comparability": input_comparability,
            "comparison_scope": comparison_scope,
            "frozen_parent_parity": profile.parent_execution == "FROZEN_REFERENCE",
            "non_comparable_count": len(failures),
            "non_comparable_examples": failures[:20],
            "parent": _leg_metrics(leg_ledger, "parent"),
            "add1": _leg_metrics(leg_ledger, "add1"),
            "add2": _leg_metrics(leg_ledger, "add2"),
            "wallet_base": base,
            "wallet_stress": stress,
            "temporal_validation": temporal,
            "acceptance_gate": {
                "input_comparable": input_comparability == "COMPARABLE",
                "frozen_parent_parity": profile.parent_execution == "FROZEN_REFERENCE",
                "stress_wallet_positive": bool(stress and stress.get("net_profit_usd", 0.0) > 0.0),
                "lockbox_add_incremental_positive": temporal.get("lockbox", {}).get("add_incremental", {}).get("net_return_bps", 0.0) > 0.0,
                "walk_forward_positive_folds": temporal.get("walk_forward", {}).get("positive_add_incremental_folds"),
                "monte_carlo_p05_add_incremental_bps": temporal.get("monte_carlo_add_incremental", {}).get("p05_bps"),
                "shifted_random_timing_control": controls.get("status", "PENDING"),
                "independent_engine_parity": independent_parity["status"],
                "shadow_fill_reconciliation": "PENDING",
                "decision": "RESEARCH_MORE",
            },
            "decision": "RESEARCH_MORE",
            "timing_controls": controls,
            "independent_parity": independent_parity,
        }
        summaries.append(profile_summary)
        report_ledger.extend(leg_ledger)
        report_ledger.extend([{"profile": profile.profile_id, "leg": "wallet", **item} for item in wallet_ledger])
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_5M_EXECUTION_LIFECYCLE_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": "frozen 69k parent source signal; management scenarios are independent overlays",
        "execution_contract": {
            "decision": "closed 5m candle",
            "discretionary_fill": "next 5m open",
            "protective_stop": "intra-bar low, gap filled at open",
            "same_bar_target_assumption": "prohibited",
            "parent_add_lifecycle": "separate; parent external close forces same-direction add closure",
            "frozen_parent_overlay": "uses the immutable v20 parent return and exit timestamp; only add legs are re-executed on 5m",
            "dynamic_parent": "a separate exploratory parent-management branch, never compared as unchanged core",
            "future_outcome_used_for_decision": False,
        },
        "coverage": coverage,
        "source_diagnostics": source_diagnostics,
        "profiles": summaries,
        "required_before_shadow": [
            "exact 5m coverage for every referenced parent/add event",
            "rolling walk-forward selection using only prior folds",
            "untouched chronological lockbox",
            "base and stress wallet replay",
            "independent engine parity on the leg ledger",
            "runtime shadow fill reconciliation",
        ],
        "decision": {"status": "RESEARCH_MORE", "reason": "Execution contract completed; no profile is promoted from this report."},
        "ledger": {"row_count": len(report_ledger), "one_row_per_leg_or_wallet_close": True},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, report_ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="run the first three horizon profiles only")
    parser.add_argument(
        "--profile",
        action="append",
        choices=[profile.profile_id for profile in PROFILES],
        help="run only a named profile; repeat to compare a small set",
    )
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, ledger = run(
        quick=bool(args.quick),
        profile_ids=tuple(args.profile) if args.profile else None,
    )
    report_path, ledger_path = Path(args.save).resolve(), Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ledger).to_csv(ledger_path, index=False, encoding="utf-8-sig")
    report["ledger"].update({"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger_path)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    concise = [
        {
            "profile": item["profile"]["profile_id"],
            "comparability": item["comparability"],
            "parent_bps": item["parent"]["summary"]["net_return_bps"],
            "add1_bps": item["add1"]["summary"]["net_return_bps"],
            "add2_bps": item["add2"]["summary"]["net_return_bps"],
            "wallet_return_pct": item["wallet_base"]["total_return_pct"] if item["wallet_base"] else None,
        }
        for item in report["profiles"]
    ]
    print(json.dumps({"profiles": concise, "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
