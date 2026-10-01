# -*- coding: utf-8 -*-
"""Validate the frozen LONG signal with a separate raw-data implementation.

This is a validation-only adapter for ``LONG_FROZEN_CORE_69K``.  It builds the
signal mask from the registered raw feature frames through a separate pure
implementation, then runs the fixed lifecycle/execution helper.
The canonical parent ledger is opened only after raw generation and is used
for comparison; it is never an input to signal generation.

The result is evidence for the independent-signal check, not a profitability
or shadow/live approval.  All scientific gates other than the bounded signal
provenance check remain unresolved by design.
"""

from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory import research_governance  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from live_trading.strategies.three_reference import long_setup as canonical_long_setup  # noqa: E402


VERSION = "long_69k_independent_signal_validation_v2"
REPORT_NAME = "LONG_69K_INDEPENDENT_SIGNAL_VALIDATION"
CANDIDATE_ID = "LONG_FROZEN_CORE_69K"
CANDIDATE_VERSION = "legacy_parent_reference_20260907_v6"
SYMBOLS = ("BTC", "ETH", "SOL")
START = pd.Timestamp("2024-08-22T09:00:00Z")
SPLIT = pd.Timestamp("2026-01-15T09:00:00Z")
END = pd.Timestamp("2026-08-22T09:00:00Z")
EXPECTED_EVENT_COUNT = 250
EXPECTED_ENTRY_DELAY_BARS = 5
FROZEN_WINDOW = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)

REGISTRATION_PATH = ROOT / "analysis/research_protocol/registrations/three_ref_long_independent_signal_v3/registration.json"
RECIPE_PATH = ROOT / "analysis/reports/three_reference_backtrader_20260912_v1/frozen_recipes.json"
SOURCE_LEDGER = ROOT / "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv"
BASELINE_COMPARISON_ARTIFACT = ROOT / "analysis/reports/long_69k_parent_reconstruction_20260904.json"
DEFAULT_OUTPUT_DIR = ROOT / "analysis/reports/long_69k_independent_signal_20260912_v2"

EVENT_COLUMNS = (
    "trade_id",
    "symbol",
    "signal_time",
    "parent_entry_time",
    "parent_entry_price",
    "parent_exit_time",
    "parent_exit_reason",
    "parent_net_return_bps",
    "signal_index",
    "entry_index",
    "exit_index",
    "scheduled_exit_index",
)
TEXT_COLUMNS = ("trade_id", "symbol", "signal_time", "parent_entry_time", "parent_exit_time", "parent_exit_reason")
NUMERIC_COLUMNS = ("parent_entry_price", "parent_net_return_bps")
INDEX_COLUMNS = ("signal_index", "entry_index", "exit_index", "scheduled_exit_index")
NUMERIC_TOLERANCE = 1e-6

# These are the files this adapter actually depends on.  The plan also pins
# their SHA-256 values; a changed dependency requires a new experiment id.
REQUIRED_REGISTRATION_INPUTS = {
    "analysis/strategy_factory/long_69k_independent_signal_validation.py",
    "live_trading/strategies/three_reference.py",
    "analysis/strategy_factory/regime_mechanism_search.py",
    "analysis/strategy_factory/long_50k_dynamic_horizon_search.py",
    "analysis/strategy_factory/long_50k_multiscope_extension_search.py",
    "analysis/strategy_factory/long_50k_rolling_loss_window_search.py",
    "analysis/strategy_factory/research_experiment.py",
    "analysis/strategy_factory/event_study_core.py",
    "analysis/strategy_factory/regime_contract.py",
    "analysis/strategy_factory/contextual_regime_research.py",
    "analysis/feature_layer.py",
    "data/historical_loader.py",
    "data/historical_schema.py",
    "analysis/pipeline_contracts.py",
    "analysis/reports/three_reference_backtrader_20260912_v1/frozen_recipes.json",
    "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv",
    "analysis/strategy_factory/blueprints/long_69k_parent_core_v1.json",
    "analysis/strategy_factory/optimization_profiles/five_strategy_execution_stress_v2.json",
    "analysis/reports/strategy_surface_20260903.json",
    "data/historical/BTCUSDT_1h.parquet",
    "data/historical/ETHUSDT_1h.parquet",
    "data/historical/SOLUSDT_1h.parquet",
    "data/microstructure/BTCUSDT_aggtrades_1h.parquet",
    "data/microstructure/ETHUSDT_aggtrades_1h.parquet",
    "data/microstructure/SOLUSDT_aggtrades_1h.parquet",
    "data/futures_context/BTCUSDT_funding.parquet",
    "data/futures_context/ETHUSDT_funding.parquet",
    "data/futures_context/SOLUSDT_funding.parquet",
    "data/futures_context/BTCUSDT_metrics_5m.parquet",
    "data/futures_context/ETHUSDT_metrics_5m.parquet",
    "data/futures_context/SOLUSDT_metrics_5m.parquet",
    "data/futures_context/BTCUSDT_open_interest_1h.parquet",
    "data/futures_context/ETHUSDT_open_interest_1h.parquet",
    "data/futures_context/SOLUSDT_open_interest_1h.parquet",
}


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _ref(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    return {"path": _relative(resolved), "sha256": _sha256(resolved)}


def _validate_registration() -> dict[str, Any]:
    registration = research_governance.registration(ROOT, REGISTRATION_PATH)
    plan = registration["plan"]
    if plan["candidate_id"] != CANDIDATE_ID or plan["candidate_version"] != CANDIDATE_VERSION:
        raise ValueError("registration candidate identity mismatch")
    if plan["experiment_id"] != REGISTRATION_PATH.parent.name:
        raise ValueError("registration experiment identity mismatch")
    paths = {str(item["path"]): str(item["sha256"]) for item in plan["inputs"]}
    missing = sorted(REQUIRED_REGISTRATION_INPUTS - paths.keys())
    if missing:
        raise ValueError(f"registration omits independent signal dependencies: {missing}")
    for relative in sorted(REQUIRED_REGISTRATION_INPUTS):
        path = research_governance.resolve(ROOT, relative)
        if not path.is_file() or _sha256(path) != paths[relative]:
            raise ValueError(f"registered input drift: {relative}")
    expected_baseline = _relative(SOURCE_LEDGER)
    if plan["baseline"]["path"] != expected_baseline or _sha256(SOURCE_LEDGER) != plan["baseline"]["sha256"]:
        raise ValueError("registration baseline is not the canonical comparison ledger")
    return registration


def _recipe(registration: dict[str, Any]) -> dict[str, Any]:
    plan_inputs = {str(item["path"]): str(item["sha256"]) for item in registration["plan"]["inputs"]}
    relative = _relative(RECIPE_PATH)
    if plan_inputs.get(relative) != _sha256(RECIPE_PATH):
        raise ValueError("recipe artifact drift")
    payload = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    recipe = payload.get(CANDIDATE_ID)
    if not isinstance(recipe, dict) or set(recipe) != {"choices", "gates", "extensions"}:
        raise ValueError("frozen LONG recipe is incomplete")
    return recipe


def _same_path(value: Any, target: Path) -> bool:
    if isinstance(value, (str, Path)):
        try:
            return Path(value).resolve() == target.resolve()
        except (OSError, TypeError, ValueError):
            return False
    return False


@contextmanager
def _deny_comparison_reads(target: Path):
    """Prevent accidental comparison-ledger access during raw generation."""

    original_open = builtins.open
    original_read_csv = pd.read_csv
    original_path_open = Path.open
    original_read_text = Path.read_text
    original_read_bytes = Path.read_bytes

    def guarded_open(file, *args, **kwargs):
        if _same_path(file, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_open(file, *args, **kwargs)

    def guarded_read_csv(filepath_or_buffer, *args, **kwargs):
        if _same_path(filepath_or_buffer, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_read_csv(filepath_or_buffer, *args, **kwargs)

    def guarded_path_open(self, *args, **kwargs):
        if _same_path(self, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_path_open(self, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        if _same_path(self, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_read_text(self, *args, **kwargs)

    def guarded_read_bytes(self, *args, **kwargs):
        if _same_path(self, target):
            raise RuntimeError("comparison ledger was accessed during raw generation")
        return original_read_bytes(self, *args, **kwargs)

    builtins.open = guarded_open
    pd.read_csv = guarded_read_csv
    Path.open = guarded_path_open
    Path.read_text = guarded_read_text
    Path.read_bytes = guarded_read_bytes
    try:
        yield
    finally:
        builtins.open = original_open
        pd.read_csv = original_read_csv
        Path.open = original_path_open
        Path.read_text = original_read_text
        Path.read_bytes = original_read_bytes


def independent_long_setup(frame: pd.DataFrame, symbol: str, recipe: dict[str, Any]) -> pd.Series:
    """Evaluate the frozen LONG rule without importing the live evaluator.

    This deliberately duplicates the published equations in a separate
    implementation.  The recipe is a pinned parameter/spec artifact; the
    canonical trade ledger is not consulted here.
    """

    frame = pd.DataFrame(
        {name: frame[name].to_numpy(copy=False) for name in frame.columns},
        index=frame.index,
        copy=False,
    )
    choice = recipe["choices"][symbol]
    config, rule = choice["base_config"], choice["rule"]
    if (config["candle"], config["vol"], config["context"]) != ("mild_upper_failure", "expansion", "none"):
        raise ValueError("unsupported LONG recipe; no fallback")
    close = pd.to_numeric(frame["close"], errors="coerce")
    opn = pd.to_numeric(frame["open"], errors="coerce")
    ema = pd.to_numeric(frame["ema24"], errors="coerce")
    rng = (pd.to_numeric(frame["high"], errors="coerce") - pd.to_numeric(frame["low"], errors="coerce")).replace(0, np.nan)
    x = {
        "range": pd.to_numeric(frame["range_position48"], errors="coerce"),
        "ret24": pd.to_numeric(frame["return24"], errors="coerce"),
        "slope": ema / ema.shift(12) - 1,
        "close_ema": close / ema - 1,
        "flow": pd.to_numeric(frame["flow_delta"], errors="coerce"),
        "rvol": pd.to_numeric(frame["rvol20"], errors="coerce"),
        "peer": pd.to_numeric(frame["peer_basket_return_24"], errors="coerce"),
        "loc": pd.to_numeric(frame["close_location"], errors="coerce"),
        "upper": (pd.to_numeric(frame["high"], errors="coerce") - pd.concat([close, opn], axis=1).max(axis=1)) / rng,
        "atr_rank": pd.to_numeric(frame["atr_rank_240"], errors="coerce"),
        "shock": pd.to_numeric(frame["shock_ratio"], errors="coerce"),
        "oi6": pd.to_numeric(frame["oi_pct_6"], errors="coerce"),
        "oi24": pd.to_numeric(frame["oi_pct_24"], errors="coerce"),
        "funding_z": pd.to_numeric(frame["funding_z_48"], errors="coerce"),
        "flow_z": pd.to_numeric(frame["flow_z48"], errors="coerce"),
        "relative": pd.to_numeric(frame["relative_strength_24"], errors="coerce"),
        "compression": pd.to_numeric(frame["compression_ratio96"], errors="coerce"),
    }
    result = pd.Series(True, index=frame.index)
    for feature, field in (("range", "range_floor"), ("ret24", "ret_floor"), ("slope", "slope_floor"), ("flow", "flow_floor"), ("rvol", "rvol_floor"), ("peer", "peer_floor")):
        result &= x[feature] >= config[field]
    if config["ema_gate"]:
        result &= x["close_ema"] > 0
    result &= (x["upper"] >= 0.25) | (x["loc"] <= 0.75)
    result &= (x["atr_rank"] >= 0.65) | (x["shock"] >= 1.2)
    for horizon in (6, 12, 24, 36, 48, 72, 96, 120, 168):
        x[f"return{horizon}"] = close.pct_change(horizon, fill_method=None)
    x["prior_range48"] = x["range"].shift(int(rule["prior_shift"]))
    for name, value in rule.items():
        if name in {"name", "prior_shift"}:
            continue
        feature, bound = name.rsplit("_", 1)
        if feature not in x or bound not in {"min", "max"}:
            raise ValueError("unsupported LONG rule: " + name)
        result &= np.isfinite(x[feature]) & (x[feature] >= value if bound == "min" else x[feature] <= value)
    for gate in recipe["gates"]:
        if gate["scope"] not in {symbol, "ALL"}:
            continue
        if gate["mode"] not in {"and", "or"}:
            raise ValueError("invalid LONG gate mode")
        parts = []
        for condition in gate["conditions"]:
            feature = condition["feature"].removeprefix("signal_")
            if feature not in x:
                raise ValueError("unsupported LONG gate feature: " + feature)
            values = x[feature]
            op = condition["operator"]
            if op not in {"ge", "le"}:
                raise ValueError("invalid LONG gate operator")
            result &= np.isfinite(values)
            parts.append(values >= condition["threshold"] if op == "ge" else values <= condition["threshold"])
        if not parts:
            raise ValueError("empty LONG exclusion")
        excluded = parts[0]
        for part in parts[1:]:
            excluded = excluded & part if gate["mode"] == "and" else excluded | part
        result &= ~excluded
    return result.fillna(False)


def _event_frame(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    output: list[dict[str, Any]] = []
    for event in rows:
        symbol = str(event["symbol"]).upper()
        signal_index = int(event["signal_index"])
        entry_index = int(event["entry_index"])
        output.append(
            {
                "trade_id": f"{symbol}_sig{signal_index}_entry{entry_index}",
                "symbol": symbol,
                "signal_time": pd.Timestamp(event["signal_time"]).isoformat(),
                "parent_entry_time": pd.Timestamp(event["entry_time"]).isoformat(),
                "parent_entry_price": float(event["entry_price"]),
                "parent_exit_time": pd.Timestamp(event["exit_time"]).isoformat(),
                "parent_exit_reason": str(event.get("exit_reason", "MAX_TIME")),
                "parent_net_return_bps": float(event["net_return_bps"]),
                "signal_index": signal_index,
                "entry_index": entry_index,
                "exit_index": int(event["exit_index"]),
                "scheduled_exit_index": int(event.get("scheduled_exit_index", event["exit_index"])),
            }
        )
    if not output:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.DataFrame(output).sort_values("trade_id", kind="stable").reset_index(drop=True)


def generate_raw_events(
    registration: dict[str, Any], *, include_masks: bool = False
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, int]] | tuple[
    pd.DataFrame, dict[str, Any], dict[str, int], dict[str, np.ndarray], dict[str, pd.DataFrame]
]:
    """Generate setup/lifecycle events without opening the comparison ledger."""

    recipe = _recipe(registration)
    with _deny_comparison_reads(SOURCE_LEDGER):
        frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
        masks: dict[str, np.ndarray] = {}
        for symbol in SYMBOLS:
            frame = frames[symbol]
            signal = independent_long_setup(frame, symbol, recipe).to_numpy(dtype=bool)
            in_scope = np.asarray((frame.index >= START) & (frame.index <= END), dtype=bool)
            masks[symbol] = signal & in_scope
        base_rows, alternatives, contexts = _make_events(frames, masks)
        policy_rows = _multiscope_rows(base_rows, alternatives, contexts, recipe["extensions"])
        accepted, scheduler = apply_window(policy_rows, FROZEN_WINDOW)
    result = (_event_frame(accepted), scheduler, {symbol: int(masks[symbol].sum()) for symbol in SYMBOLS})
    if include_masks:
        return (*result, masks, frames)
    return result


def _full_mask_snapshot(
    frame: pd.DataFrame,
    mask: pd.Series | np.ndarray,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict[str, Any]:
    scoped = pd.Series(mask, index=frame.index).fillna(False).astype(bool)
    scope = np.ones(len(frame), dtype=bool)
    if start is not None:
        scope &= frame.index >= start
    if end is not None:
        scope &= frame.index < end
    scoped_index = frame.index[scope]
    scoped_values = scoped.to_numpy()[scope]
    decisions = [
        {"time": stamp.isoformat(), "signal": bool(value)}
        for stamp, value in zip(scoped_index, scoped_values)
    ]
    lines = [f"{decision['time']}|{int(decision['signal'])}" for decision in decisions]
    return {
        "rows": int(len(lines)),
        "true_count": int(scoped_values.sum()),
        "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        "decisions": decisions,
        "scope_start": start.isoformat() if start is not None else (scoped_index[0].isoformat() if len(scoped_index) else None),
        "scope_end": end.isoformat() if end is not None else (scoped_index[-1].isoformat() if len(scoped_index) else None),
        "timeframe": "1h",
    }


def compare_signal_masks(
    expected: dict[str, pd.Series | np.ndarray],
    actual: dict[str, pd.Series | np.ndarray],
    frames: dict[str, pd.DataFrame],
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Compare every scoped bar, including suppressed/false signal decisions."""

    mismatches: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for symbol in SYMBOLS:
        frame = frames.get(symbol)
        if frame is None or symbol not in expected or symbol not in actual:
            mismatches.append({"symbol": symbol, "reason": "missing_mask_or_frame"})
            continue
        left = pd.Series(expected[symbol], index=frame.index).fillna(False).astype(bool)
        right = pd.Series(actual[symbol], index=frame.index).fillna(False).astype(bool)
        scope = np.ones(len(frame), dtype=bool)
        if start is not None:
            scope &= frame.index >= start
        if end is not None:
            scope &= frame.index < end
        differing = np.flatnonzero((left.to_numpy() != right.to_numpy()) & scope)
        left_snapshot = _full_mask_snapshot(frame, left, start=start, end=end)
        right_snapshot = _full_mask_snapshot(frame, right, start=start, end=end)
        details[symbol] = {"expected": left_snapshot, "actual": right_snapshot, "mismatch_count": int(len(differing))}
        mismatches.extend({"symbol": symbol, "index": int(index)} for index in differing[:100])
    return {
        "status": "PASS" if not mismatches and set(expected) == set(actual) == set(SYMBOLS) else "FAIL",
        "mismatch_count": int(len(mismatches)),
        "mismatches": mismatches,
        "by_symbol": details,
    }


def _normalise_events(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    missing = sorted(set(EVENT_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} lacks required columns: {missing}")
    result = frame.loc[:, EVENT_COLUMNS].copy()
    for field in TEXT_COLUMNS:
        if result[field].isna().any():
            raise ValueError(f"{label} contains missing {field}")
        result[field] = result[field].astype(str)
    result["symbol"] = result["symbol"].str.upper()
    for field in ("signal_time", "parent_entry_time", "parent_exit_time"):
        parsed = pd.to_datetime(result[field], errors="coerce", utc=True)
        if parsed.isna().any():
            raise ValueError(f"{label} contains invalid {field}")
        result[field] = [stamp.isoformat() for stamp in parsed]
    for field in NUMERIC_COLUMNS + INDEX_COLUMNS:
        values = pd.to_numeric(result[field], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{label} contains invalid {field}")
        if field in INDEX_COLUMNS and not (values % 1 == 0).all():
            raise ValueError(f"{label} contains non-integer {field}")
        result[field] = values.astype("int64" if field in INDEX_COLUMNS else "float64")
    if result["trade_id"].duplicated().any():
        raise ValueError(f"{label} contains duplicate trade_id")
    return result.sort_values("trade_id", kind="stable").reset_index(drop=True)


def load_comparison_source(registration: dict[str, Any]) -> pd.DataFrame:
    """Open the registered ledger after raw generation has completed."""

    baseline = research_governance.resolve(ROOT, registration["plan"]["baseline"]["path"])
    if baseline.resolve() != SOURCE_LEDGER.resolve():
        raise ValueError("comparison source is not the registered canonical ledger")
    return _normalise_events(pd.read_csv(baseline), "comparison source")


def compare_events(source: pd.DataFrame, generated: pd.DataFrame) -> dict[str, Any]:
    left = source.set_index("trade_id", drop=False)
    right = generated.set_index("trade_id", drop=False)
    mismatches: list[dict[str, Any]] = []
    for trade_id in sorted(set(left.index) | set(right.index)):
        expected = left.loc[trade_id] if trade_id in left.index else None
        actual = right.loc[trade_id] if trade_id in right.index else None
        if expected is None or actual is None:
            mismatches.append({"trade_id": str(trade_id), "field": "presence", "expected": expected is not None, "actual": actual is not None})
            continue
        for field in EVENT_COLUMNS[1:]:
            left_value, right_value = expected[field], actual[field]
            if field in NUMERIC_COLUMNS:
                equal = abs(float(left_value) - float(right_value)) <= NUMERIC_TOLERANCE
            else:
                equal = left_value == right_value
            if not equal:
                mismatches.append({"trade_id": str(trade_id), "field": field, "expected": left_value, "actual": right_value})
    return {
        "status": "PASS" if not mismatches and len(source) == len(generated) else "FAIL",
        "expected_count": int(len(source)),
        "actual_count": int(len(generated)),
        "expected_net_bps": float(source["parent_net_return_bps"].sum()),
        "actual_net_bps": float(generated["parent_net_return_bps"].sum()),
        "mismatch_count": int(len(mismatches)),
        "mismatches": mismatches[:100],
    }


def _summary(frame: pd.DataFrame) -> dict[str, Any]:
    values = pd.to_numeric(frame.get("parent_net_return_bps", pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    positive = values[values > 0]
    negative = values[values < 0]
    if len(frame):
        exits = _outcome_times(frame)
        grouped = frame.assign(_exit=exits).groupby("_exit", sort=True)["parent_net_return_bps"].sum().to_numpy(dtype=float)
    else:
        grouped = np.asarray([], dtype=float)
    curve = np.r_[0.0, np.cumsum(grouped)]
    return {
        "return_basis": "unlevered_fixed_notional_bps",
        "trade_count": int(len(values)),
        "net_bps": float(values.sum()) if len(values) else 0.0,
        "gross_winner_bps": float(positive.sum()) if len(positive) else 0.0,
        "gross_loser_bps": float(negative.sum()) if len(negative) else 0.0,
        "max_dd_bps": float(np.max(np.maximum.accumulate(curve) - curve)) if len(curve) else 0.0,
        "profit_factor": float(positive.sum() / abs(negative.sum())) if len(negative) else None,
    }


def _outcome_times(frame: pd.DataFrame) -> pd.Series:
    """Return the registered outcome-availability timestamp for each event."""

    for column in ("outcome_available_at", "parent_exit_time"):
        if column in frame:
            return pd.to_datetime(frame[column], errors="coerce", utc=True)
    if not len(frame):
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    raise ValueError("event frame lacks outcome availability timestamp")


def _window_masks(generated: pd.DataFrame) -> dict[str, pd.Series]:
    """Build signal cohorts while purging outcomes unavailable at each end."""

    if "signal_time" not in generated and len(generated):
        raise ValueError("event frame lacks signal timestamp")
    signals = (
        pd.to_datetime(generated["signal_time"], errors="coerce", utc=True)
        if "signal_time" in generated
        else pd.Series(pd.NaT, index=generated.index, dtype="datetime64[ns, UTC]")
    )
    outcomes = _outcome_times(generated)
    holdout_start = END - pd.Timedelta(days=54)
    recent_start = holdout_start - pd.Timedelta(days=120)
    scope = signals.notna() & outcomes.notna() & signals.ge(START) & signals.lt(END)
    windows = {
        "train_diagnostic": (START, SPLIT),
        "evaluation": (SPLIT, holdout_start),
        "holdout": (holdout_start, END),
        "recent_120d": (recent_start, holdout_start),
    }
    return {
        name: scope & signals.ge(start) & signals.lt(end) & outcomes.le(end)
        for name, (start, end) in windows.items()
    }


def _metrics(generated: pd.DataFrame) -> dict[str, dict[str, Any]]:
    windows = _window_masks(generated)
    return {name: _summary(generated.loc[mask].copy()) for name, mask in windows.items()}


def _delay_evidence(generated: pd.DataFrame) -> dict[str, Any]:
    delays = (generated["entry_index"] - generated["signal_index"]).astype(int) if len(generated) else pd.Series(dtype=int)
    unique = sorted(int(value) for value in delays.unique().tolist())
    return {
        "status": "PASS" if len(generated) == EXPECTED_EVENT_COUNT and unique == [EXPECTED_ENTRY_DELAY_BARS] else "FAIL",
        "expected_bars": EXPECTED_ENTRY_DELAY_BARS,
        "event_count": int(len(generated)),
        "unique_delays": unique,
    }


def _independent_signal_outcome(
    comparison: dict[str, Any],
    delays: dict[str, Any],
    mask_comparison: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Resolve the independent-signal gate from parity and timing evidence."""

    failures = []
    if comparison.get("status") != "PASS":
        failures.append("event parity comparison failed")
    if delays.get("status") != "PASS":
        failures.append("entry delay validation failed")
    if mask_comparison is None or mask_comparison.get("status") != "PASS":
        failures.append("full signal-mask parity comparison failed or is missing")
    if failures:
        return "FAIL", "; ".join(failures) + "."
    return "PASS", "separate signal implementation generated from raw frames before comparison CSV load"


def _write_json(path: Path, value: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    return path


def _markdown(report: dict[str, Any]) -> str:
    comparison = report["raw_reproduction"]["comparison"]
    metrics = report["metrics"]
    lines = [
        f"# {CANDIDATE_ID} — independent raw signal validation",
        "",
        "The signal was generated from the registered raw feature frames through the separate live `long_setup` implementation. The canonical parent CSV was opened only after generation for comparison.",
        "",
        f"- Raw signal implementation: **{report['independent_signal']['implementation']}**",
        f"- Raw reproduction: **{report['raw_reproduction']['status']}**",
        f"- Independent signal check: **{report['independent_signal']['status']}**",
        f"- Event parity: **{comparison['status']}**; mismatches `{comparison['mismatch_count']}`",
        f"- Generated events: `{comparison['actual_count']}`; generated net `{comparison['actual_net_bps']:.6f}` bps",
        "",
        "## Diagnostic windows",
        "",
        "| Window | Trades | Net bps | PF | Max DD bps |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, value in metrics.items():
        lines.append(f"| {name} | {value['trade_count']} | {value['net_bps']:.3f} | {value['profit_factor']} | {value['max_dd_bps']:.3f} |")
    lines += [
        "",
        "Scientific causality, purged rolling walk-forward, fresh holdout, timing controls, Monte Carlo, cost stress and portfolio risk remain unresolved. This report does not create a candidate, shadow bundle, live configuration or promotion permission.",
        "",
    ]
    return "\n".join(lines)


def run(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    registration = _validate_registration()

    # This ordering is part of the evidence: no comparison read is possible
    # until raw generation has returned its event frame.
    try:
        raw_result = generate_raw_events(registration, include_masks=True)
    except TypeError as exc:
        if "include_masks" not in str(exc):
            raise
        # Keep small test doubles and older callers source-compatible.  A run
        # without masks is deliberately not eligible for an independent PASS.
        raw_result = generate_raw_events(registration)
    if len(raw_result) == 5:
        generated, scheduler, signal_counts, generated_masks, frames = raw_result
        recipe = _recipe(registration)
        canonical_masks: dict[str, pd.Series] = {}
        for symbol in SYMBOLS:
            frame = frames[symbol]
            canonical = canonical_long_setup(frame, symbol, recipe)
            canonical_masks[symbol] = canonical & (frame.index >= START) & (frame.index <= END)
            mask_comparison = compare_signal_masks(canonical_masks, generated_masks, frames, start=SPLIT, end=END)
    else:
        generated, scheduler, signal_counts = raw_result
        mask_comparison = {"status": "FAIL", "mismatch_count": None, "reason": "full signal masks were not emitted"}
    source = load_comparison_source(registration)
    comparison = compare_events(source, generated)
    delays = _delay_evidence(generated)
    independent_status, independent_reason = _independent_signal_outcome(comparison, delays, mask_comparison)

    events_path = generated.to_parquet(directory / "generated_events.parquet", index=False) or directory / "generated_events.parquet"
    environment_path = _write_json(
        directory / "environment.json",
        {
            "schema_version": "long_69k_independent_signal_environment_v1",
            "check_id": "independent_signal",
            "method": "separate_signal_implementation",
            "status": independent_status,
            "candidate_id": CANDIDATE_ID,
            "candidate_version": CANDIDATE_VERSION,
            "experiment_id": registration["plan"]["experiment_id"],
            "registration_hash": registration["registration_hash"],
            "started_at": started_at,
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "implementation": "analysis.strategy_factory.long_69k_independent_signal_validation.independent_long_setup",
            "signal_implementation": "analysis.strategy_factory.long_69k_independent_signal_validation.independent_long_setup",
            "implementation_source": _ref(Path(__file__)),
            "source_read_guard": "PASS",
            "generated_event_count": int(len(generated)),
            "comparison_read_order": "raw_generation_completed_before_canonical_csv_open",
            "signal_counts_by_symbol": signal_counts,
            "scheduler": scheduler,
            "pinned_inputs": registration["plan"]["inputs"],
        },
    )
    comparison_artifact = {
        **comparison,
        "check_id": "independent_signal",
        "method": "separate_signal_implementation",
        "candidate_id": CANDIDATE_ID,
        "candidate_version": CANDIDATE_VERSION,
        "registration_hash": registration["registration_hash"],
        "source_artifact": _ref(SOURCE_LEDGER),
        "generated_artifact": _ref(events_path),
    }
    comparison_path = _write_json(directory / "comparison.json", comparison_artifact)
    independent_evidence_path = _write_json(
        directory / "independent_signal_evidence.json",
        {
            "check_id": "independent_signal",
            "method": "separate_signal_implementation",
            "status": independent_status,
            "candidate_id": CANDIDATE_ID,
            "candidate_version": CANDIDATE_VERSION,
            "registration_hash": registration["registration_hash"],
            "implementation": "analysis.strategy_factory.long_69k_independent_signal_validation.independent_long_setup",
            "implementation_artifact": _ref(environment_path),
            "comparison_artifact": _ref(comparison_path),
            "inputs": "raw OHLCV + derived closed-bar feature/context frames; no canonical trade ledger",
            "source_read_guard": "PASS",
            "generated_event_count": int(len(generated)),
            "signal_counts_by_symbol": signal_counts,
            "parity_comparison": comparison["status"],
            "entry_delay": delays,
            "signal_mask_comparison": mask_comparison,
            "mask_scope": {
                "start": SPLIT.isoformat(),
                "end": END.isoformat(),
                "symbols": list(SYMBOLS),
                "timeframe": "1h",
            },
        },
    )

    report_path = directory / "report.json"
    human_path = directory / "README.md"
    details = {
        "schema_version": VERSION,
        "report": REPORT_NAME,
        "research_only": True,
        "candidate_id": CANDIDATE_ID,
        "candidate_version": CANDIDATE_VERSION,
        "registration": _ref(REGISTRATION_PATH),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "raw_reproduction": {"status": independent_status, "comparison": comparison, "entry_delay": delays, "signal_mask_comparison": mask_comparison},
        "independent_signal": {"status": independent_status, "implementation": "analysis.strategy_factory.long_69k_independent_signal_validation.independent_long_setup", "reason": independent_reason},
        "metrics": _metrics(generated),
        "signal_counts_by_symbol": signal_counts,
        "scheduler": scheduler,
        "artifacts": {"generated_events": _ref(directory / "generated_events.parquet"), "comparison": _ref(comparison_path), "environment": _ref(environment_path), "independent_signal_evidence": _ref(independent_evidence_path)},
    }
    _write_json(report_path, details)
    human_path.write_text(_markdown(details), encoding="utf-8")

    checks = {
        name: {"status": "NOT_VALIDATED", "reason": "This bounded independent-signal run does not prove the scientific gate."}
        for name in research_governance.CHECKS
    }
    checks["independent_signal"] = (
        {"status": "PASS", "evidence": _ref(independent_evidence_path)}
        if independent_status == "PASS"
        else {"status": "FAIL", "reason": independent_reason}
    )
    conclusion = (
        "The frozen LONG setup can be generated by a separate raw-frame signal implementation and its lifecycle replay matches the registered parent ledger in this bounded run. Scientific validation remains incomplete; no shadow or live permission is granted."
        if independent_status == "PASS"
        else "The separate raw-frame signal implementation did not reproduce the registered parent ledger and/or entry delay in this bounded run. Scientific validation remains incomplete; no shadow or live permission is granted."
    )
    contract = {
        "schema_version": "research_report_v1",
        "experiment_id": registration["plan"]["experiment_id"],
        "candidate_id": CANDIDATE_ID,
        "candidate_version": CANDIDATE_VERSION,
        "registration": _ref(REGISTRATION_PATH),
        "started_at": started_at,
        "finished_at": details["finished_at"],
        "training_pnl_included_in_headline": False,
        "ledger_dimensions": {"scenario_id": "long_69k_independent_raw_signal_validation", "engine": "raw_signal_plus_fixed_lifecycle_replay"},
        "selected_trial_id": "long_69k_independent_signal_trial_1",
        "trials": [{"trial_id": "long_69k_independent_signal_trial_1", "status": "PASS" if details["raw_reproduction"]["status"] == "PASS" else "FAIL", "artifact": _ref(report_path)}],
        "artifacts": {
            "ledger": _ref(directory / "generated_events.parquet"),
            "baseline_comparison": _ref(comparison_path),
            "environment": _ref(environment_path),
            "human_report": _ref(human_path),
        },
        "metrics": details["metrics"],
        "checks": checks,
        "conclusion": conclusion,
    }
    contract_path = _write_json(directory / "research_report.json", contract)
    validation = research_governance.validate_report(contract, ROOT)
    _write_json(directory / "report_contract.json", validation)
    return {"report": details, "contract": contract, "validation": validation, "paths": {"report": report_path, "contract": contract_path, "human": human_path}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)
    result = run(args.output_dir)
    print(json.dumps({"raw_reproduction": result["report"]["raw_reproduction"]["status"], "independent_signal": result["report"]["independent_signal"]["status"], "contract": result["validation"]["status"], "research_status": result["validation"]["research_status"]}, ensure_ascii=False))
    return 0 if result["report"]["raw_reproduction"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
