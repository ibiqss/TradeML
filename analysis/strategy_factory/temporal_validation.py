"""Availability-aware boundaries; no selection rule or new alpha lives here."""
from __future__ import annotations

import hashlib
import json

import pandas as pd


WALK_FORWARD_SCHEDULE_SCHEMA = "registered_walk_forward_schedule_v1"
WALK_FORWARD_SCHEDULE_METHOD = "purged_rolling_raw_execution_v1"
FIXED_RULE_FORWARD_METHOD = "fixed_rule_forward_raw_execution_v1"
CONTINUOUS_FORWARD_POLICY = "continuous_shared_engine_v1"
WALK_FORWARD_RAW_REPLAY_CAPABILITY = "registered_raw_input_fold_execution_replay_v1"
WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS = (
    "raw_input_manifest",
    "signal_rows",
    "decision_trace",
    "shared_engine_execution",
    "trade_ledger",
)
WALK_FORWARD_REQUIRED_FOLD_BINDINGS = (
    "candidate_id",
    "candidate_version",
    "strategy_identity_hash",
    "registration_hash",
    "selected_trial_id",
    "selected_receipt_hash",
    "selected_result_sha256",
    "fold_id",
    "fold_schedule_sha256",
    "raw_input_hashes",
)


def normalize_walk_forward_schedule(schedule):
    """Validate and canonicalize an explicit, preregistered fold schedule.

    Train and test intervals are half-open. The schedule contains boundaries,
    not rows selected after observing a run; its order is part of the hash.
    """
    import math

    from datetime import timedelta

    if not isinstance(schedule, dict):
        raise ValueError("walk_forward_schedule must be an object")
    required = {
        "schema_version", "method", "timeframe", "purge_bars", "embargo_bars",
        "label_horizon_bars", "folds",
    }
    if not required.issubset(schedule) or set(schedule) - (required | {"schedule_sha256"}):
        raise ValueError("walk_forward_schedule fields are invalid")
    if schedule.get("schema_version") != WALK_FORWARD_SCHEDULE_SCHEMA:
        raise ValueError("walk_forward_schedule schema_version is unsupported")
    if schedule.get("method") not in {WALK_FORWARD_SCHEDULE_METHOD, FIXED_RULE_FORWARD_METHOD}:
        raise ValueError("walk_forward_schedule method is unsupported")
    timeframe = schedule.get("timeframe")
    if timeframe not in {"1h", "5m"}:
        raise ValueError("walk_forward_schedule timeframe is unsupported")
    bar = pd.Timedelta(1, unit="h") if timeframe == "1h" else pd.Timedelta(5, unit="min")
    bar_seconds = int(bar.total_seconds())
    for key, minimum in (("purge_bars", 0), ("embargo_bars", 0), ("label_horizon_bars", 1)):
        value = schedule.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"walk_forward_schedule {key} is invalid")
    if schedule["purge_bars"] < schedule["label_horizon_bars"]:
        raise ValueError("walk_forward_schedule purge is shorter than its label horizon")
    folds = schedule.get("folds")
    fold_fields = {
        "fold_id", "symbol", "train_start", "train_end_exclusive",
        "test_start", "test_end_exclusive",
    }
    if not isinstance(folds, list) or not folds:
        raise ValueError("walk_forward_schedule requires explicit folds")

    def stamp(value, label):
        try:
            result = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"walk_forward_schedule {label} must be an aware UTC boundary") from exc
        if pd.isna(result) or result.tzinfo is None or result.utcoffset() != timedelta(0):
            raise ValueError(f"walk_forward_schedule {label} must be an aware UTC boundary")
        result = result.tz_convert("UTC")
        if result != result.floor("h" if timeframe == "1h" else "5min"):
            raise ValueError(f"walk_forward_schedule {label} is off the registered bar grid")
        return result

    normalized_folds = []
    fold_ids = set()
    windows = {}
    for index, fold in enumerate(folds):
        if not isinstance(fold, dict) or set(fold) != fold_fields:
            raise ValueError(f"walk_forward_schedule folds[{index}] fields are invalid")
        fold_id = fold.get("fold_id")
        if (
            not isinstance(fold_id, str) or not fold_id.strip() or len(fold_id) > 256
            or any(ord(character) < 32 or ord(character) == 127 for character in fold_id)
            or fold_id in fold_ids
        ):
            raise ValueError("walk_forward_schedule fold IDs must be unique safe text")
        fold_ids.add(fold_id)
        symbol = fold.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip() or symbol != symbol.strip().upper():
            raise ValueError(f"walk_forward_schedule folds[{index}] requires an uppercase symbol")
        train_start = stamp(fold["train_start"], f"fold[{index}].train_start")
        train_end = stamp(fold["train_end_exclusive"], f"fold[{index}].train_end_exclusive")
        test_start = stamp(fold["test_start"], f"fold[{index}].test_start")
        test_end = stamp(fold["test_end_exclusive"], f"fold[{index}].test_end_exclusive")
        if not train_start < train_end <= test_start < test_end:
            raise ValueError(f"walk_forward_schedule folds[{index}] are not chronological")
        gap_seconds = (test_start - train_end).total_seconds()
        if not math.isclose(gap_seconds % bar_seconds, 0.0, abs_tol=1e-9):
            raise ValueError(f"walk_forward_schedule folds[{index}] gap is off the bar grid")
        required_gap = (schedule["purge_bars"] + schedule["embargo_bars"]) * bar_seconds
        if gap_seconds < required_gap:
            raise ValueError(f"walk_forward_schedule folds[{index}] gap is shorter than purge plus embargo")
        windows.setdefault(symbol, []).append((test_start, test_end, fold_id))
        normalized_folds.append({
            "fold_id": fold_id,
            "symbol": symbol,
            "train_start": train_start.isoformat().replace("+00:00", "Z"),
            "train_end_exclusive": train_end.isoformat().replace("+00:00", "Z"),
            "test_start": test_start.isoformat().replace("+00:00", "Z"),
            "test_end_exclusive": test_end.isoformat().replace("+00:00", "Z"),
        })
    for symbol, values in windows.items():
        values.sort()
        if any(previous[1] > current[0] for previous, current in zip(values, values[1:])):
            raise ValueError(f"walk_forward_schedule test windows overlap for {symbol}")
    return {
        "schema_version": WALK_FORWARD_SCHEDULE_SCHEMA,
        "method": schedule["method"],
        "timeframe": timeframe,
        "purge_bars": schedule["purge_bars"],
        "embargo_bars": schedule["embargo_bars"],
        "label_horizon_bars": schedule["label_horizon_bars"],
        "folds": normalized_folds,
    }


def walk_forward_schedule_hash(schedule) -> str:
    """Hash the canonical schedule content, excluding its declared hash field."""
    normalized = normalize_walk_forward_schedule(schedule)
    encoded = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_registered_fold_coverage(schedule, fold_results):
    """Require one result for every scheduled fold, in registered order.

    Fold execution artifacts are evidence only. This helper checks their
    schedule identity and boundaries; it does not assess performance or grant
    a validation status.
    """
    normalized = normalize_walk_forward_schedule(schedule)
    if not isinstance(fold_results, list) or len(fold_results) != len(normalized["folds"]):
        raise ValueError("walk-forward results must cover every registered fold exactly once")
    boundary_fields = (
        ("train_start", "train_start"),
        ("train_end_exclusive", "train_end_exclusive"),
        ("test_start", "test_start"),
        ("test_end_exclusive", "test_end_exclusive"),
    )
    for index, (result, scheduled) in enumerate(zip(fold_results, normalized["folds"], strict=True)):
        if not isinstance(result, dict) or result.get("fold_id") != scheduled["fold_id"]:
            raise ValueError(f"walk-forward result fold[{index}] is missing or out of schedule order")
        if result.get("symbol") != scheduled["symbol"]:
            raise ValueError(f"walk-forward result fold[{index}] symbol differs from the registered schedule")
        for result_key, schedule_key in boundary_fields:
            try:
                actual = pd.Timestamp(result.get(result_key))
                expected = pd.Timestamp(scheduled[schedule_key])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"walk-forward result fold[{index}] has an invalid {result_key}") from exc
            if actual.tzinfo is None or expected.tzinfo is None or actual.tz_convert("UTC") != expected:
                raise ValueError(f"walk-forward result fold[{index}] {result_key} differs from the schedule")
    return normalized


def rolling_refit(features, targets, outcome_available_at, folds, model_factory, *,
                  holdout_start, purge_bars, embargo_bars, timeframe="1h"):
    """Execute new fits, never a six-way split of already selected trade PnL.

    Targets are inaccessible to predict(). Preprocessing belongs INSIDE the
    fresh model (e.g. an sklearn Pipeline). Folds must be preregistered.
    This is an execution proof, not a profitability/strategy readiness gate.
    """
    import hashlib
    import numpy as np
    if timeframe not in {"1h", "5m"} or type(purge_bars) is not int or purge_bars < 0 or type(embargo_bars) is not int or embargo_bars < 0:
        raise ValueError("explicit timeframe/purge/embargo required")
    delta = pd.Timedelta(1, unit="h") if timeframe == "1h" else pd.Timedelta(5, unit="min")
    if not isinstance(features.index, pd.DatetimeIndex) or features.index.tz is None or not features.index.is_unique or not features.index.is_monotonic_increasing:
        raise ValueError("unique sorted timezone-aware feature availability index required")
    if not features.index.equals(targets.index) or not features.index.equals(outcome_available_at.index):
        raise ValueError("feature/target/availability index mismatch")
    if len(features) > 1 and not (features.index[1:] - features.index[:-1] == delta).all():
        raise ValueError("feature grid has a gap")
    availability = pd.to_datetime(outcome_available_at, utc=True)
    if availability.isna().any() or (availability < features.index).any():
        raise ValueError("invalid outcome availability")
    holdout = pd.Timestamp(holdout_start)
    if holdout.tzinfo is None or not folds:
        raise ValueError("explicit untouched holdout boundary and folds required")
    results, models, predictions, prediction_rows = [], [], [], []
    previous_end = None
    for i, fold in enumerate(folds):
        start, test, end = (pd.Timestamp(fold[key]) for key in ("train_start", "test_start", "test_end"))
        if any(stamp.tzinfo is None for stamp in (start, test, end)) or not start < test < end <= holdout:
            raise ValueError("invalid fold or holdout leakage")
        if previous_end is not None and test < previous_end:
            raise ValueError("overlapping test folds")
        if start < features.index[0] or end > features.index[-1] + delta:
            raise ValueError("fold outside feature coverage")
        previous_end = end
        train_mask = (features.index >= start) & (features.index < test - purge_bars * delta) & (availability < test - embargo_bars * delta)
        test_mask = (features.index >= test) & (features.index < end)
        x, y = features.loc[train_mask].copy(), targets.loc[train_mask].copy()
        test_x = features.loc[test_mask].copy()
        if x.empty or test_x.empty or not np.isfinite(x.to_numpy(dtype=float)).all() or not np.isfinite(y.to_numpy(dtype=float)).all() or not np.isfinite(test_x.to_numpy(dtype=float)).all():
            raise ValueError("empty/non-finite fold")
        model = model_factory()
        if any(model is old for old in models):
            raise ValueError("model reused across folds; fresh fit required")
        model.fit(x, y)
        predicted = np.asarray(model.predict(test_x))
        if predicted.shape != (len(test_x),) or not np.isfinite(predicted.astype(float)).all():
            raise ValueError("invalid predictions")
        models.append(model)
        series = pd.Series(predicted, index=test_x.index, name="prediction")
        predictions.append(series)
        prediction_rows.extend(
            {
                "fold": i,
                "decision_at": timestamp.isoformat(),
                "prediction": float(value),
            }
            for timestamp, value in series.items()
        )
        def signature(value):
            return hashlib.sha256(pd.util.hash_pandas_object(value, index=True).values.tobytes()).hexdigest()
        results.append(dict(fold=i, train_start=x.index[0].isoformat(), train_end=x.index[-1].isoformat(),
                            max_training_outcome=availability.loc[train_mask].max().isoformat(),
                            test_start=test.isoformat(), test_end=end.isoformat(), train_rows=len(x), test_rows=len(test_x),
                            train_features_hash=signature(x), train_targets_hash=signature(y),
                            test_features_hash=signature(test_x), prediction_hash=signature(series)))
    return {"method": "purged_rolling_refit", "contract_status": "PASS", "status": "NOT_VALIDATED",
            "reason": (
                "Fresh purged refits and fold-level predictions were produced, but the registered strategy "
                "adapters expose full-scope execution only; exact raw-input fold replay and governance recomputation remain required."
            ),
            "raw_replay_contract": {
                "schema_version": "registered_walk_forward_raw_replay_contract_v1",
                "status": "CAPABILITY_REQUIRED",
                "required_capability": WALK_FORWARD_RAW_REPLAY_CAPABILITY,
                "required_per_fold_artifacts": list(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS),
                "required_per_fold_bindings": list(WALK_FORWARD_REQUIRED_FOLD_BINDINGS),
                "governance_must_recompute_from_registered_inputs": True,
            },
            "folds": results, "predictions": pd.concat(predictions),
            "model_prediction_ledger": pd.DataFrame(
                prediction_rows, columns=("fold", "decision_at", "prediction")
            )}


def purged_training_mask(index: pd.DatetimeIndex, start, split, horizon: int) -> pd.Series:
    """A next-open H-bar target is known at close of candle N+H.

    This project uses 1h open-labelled bars. Purge conservatively even when a
    barrier was hit earlier; a partial terminal label is never admissible.
    """
    if horizon < 1:
        raise ValueError("positive horizon required")
    stamps = pd.Series(pd.to_datetime(index, utc=True), index=index)
    available = stamps.shift(-int(horizon)) + pd.Timedelta(1, unit="h")
    return (stamps >= start) & (stamps < split) & (available < split)


def evaluation_contract(split) -> dict:
    return {
        "method": "purged_fixed_fit_post_train_only",
        "evaluation_start": pd.Timestamp(split).isoformat(),
        "training_pnl_included": False,
        "untouched_holdout": False,
        "walk_forward_refit": False,
        "warning": "Previously inspected historical holdout is not a new lockbox; prospective validation remains required.",
    }
