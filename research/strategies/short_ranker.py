"""Pure rolling signal generator for the registered H96 SHORT ranker.

This module emits research signals only. It does not inspect performance,
select quantiles, register experiments, or create strategy artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from research.strategies.short_features import BASE_FEATURES, _features
from research.strategies.identities import IDS


SHORT_REGISTERED_EXECUTION_VERSION = "short_h96_rolling_raw_v1"
SHORT_REGISTERED_REGIMES = {
    IDS[1]: "SIDEWAYS_LOWVOL",
    IDS[2]: "TRANSITION",
}
HORIZON_BARS = 96
LABEL_AVAILABILITY_BARS = HORIZON_BARS + 1
ROUND_TRIP_COST_BPS = 20.0
MODEL_SEED = 20260901
MIN_TRAIN_ROWS = 40
MIN_CALIBRATION_ROWS = 40
TRAIN_LOOKBACK_BARS = 365 * 24
CALIBRATION_BARS = 30 * 24
INFERENCE_BARS = 30 * 24
MODEL_PARAMETERS = {
    "max_iter": 180,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 5.0,
    "random_state": MODEL_SEED,
}
REQUIRED_COLUMNS = (
    "open", "high", "low", "close", "volume", "ema24", "ema96",
    *BASE_FEATURES, "regime_id",
)


def build_h96_short_labels(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return net short labels and their outcome-availability timestamps.

    A signal at t enters at open[t+1] and exits at open[t+H96+1]. The
    availability timestamp is therefore t+97 hourly bars, independent of
    whether the price at that timestamp is present in the supplied frame.
    """
    if "open" not in frame.columns:
        raise ValueError("frame must contain an open column")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("frame index must be a DatetimeIndex")

    opens = pd.to_numeric(frame["open"], errors="coerce")
    entry = opens.shift(-1)
    exit_price = opens.shift(-LABEL_AVAILABILITY_BARS)
    valid = (
        np.isfinite(entry.to_numpy(dtype=float))
        & np.isfinite(exit_price.to_numpy(dtype=float))
        & (entry.to_numpy(dtype=float) > 0.0)
        & (exit_price.to_numpy(dtype=float) > 0.0)
    )
    values = (entry - exit_price) / entry * 10_000.0 - ROUND_TRIP_COST_BPS
    labels = values.where(valid).astype(float).rename("net_short_return_bps")
    available_at = pd.Series(
        frame.index + pd.Timedelta(LABEL_AVAILABILITY_BARS, unit="h"),
        index=frame.index,
        name="label_available_at",
    )
    return labels, available_at


def _positive_bar_count(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer number of bars")
    return int(value)


def _nonnegative_bar_count(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer number of bars")
    return int(value)


def _validate_frames(frames: Mapping[str, pd.DataFrame]) -> pd.DatetimeIndex:
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("frames must be a non-empty symbol-to-frame mapping")
    if any(not isinstance(symbol, str) or not symbol.strip() for symbol in frames):
        raise ValueError("symbols must be non-empty strings")

    common_index: pd.DatetimeIndex | None = None
    for symbol in sorted(frames):
        frame = frames[symbol]
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{symbol}: frame must be a non-empty DataFrame")
        if not frame.columns.is_unique:
            raise ValueError(f"{symbol}: duplicate column names are not allowed")
        missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{symbol}: missing required columns: {', '.join(missing)}")
        if "setup" in frame.columns:
            raise ValueError(f"{symbol}: input already contains a setup column")
        if "context_available" in frame.columns:
            available = frame["context_available"]
            if not pd.api.types.is_bool_dtype(available.dtype) or available.isna().any():
                raise ValueError(f"{symbol}: context_available must be a complete boolean mask")

        index = frame.index
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError(f"{symbol}: index must be a DatetimeIndex")
        if index.tz is None or str(index.tz) != "UTC":
            raise ValueError(f"{symbol}: index must use the UTC timezone")
        if index.hasnans or not index.is_monotonic_increasing or not index.is_unique:
            raise ValueError(f"{symbol}: index must be strictly increasing and unique")
        if len(index) > 1 and not np.all(np.diff(index.asi8) == pd.Timedelta(1, unit="h").value):
            raise ValueError(f"{symbol}: index must be a complete hourly clock")
        if common_index is None:
            common_index = index
        elif not index.equals(common_index):
            raise ValueError("all symbol frames must have exactly aligned UTC indexes")

    assert common_index is not None
    return common_index


def _validate_quantiles(symbols: list[str], quantiles: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(quantiles, Mapping) or set(quantiles) != set(symbols):
        raise ValueError("quantiles must provide exactly one preregistered value per symbol")
    out: dict[str, float] = {}
    for symbol in symbols:
        value = quantiles[symbol]
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{symbol}: quantile must be finite and in (0, 1)")
        try:
            quantile = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{symbol}: quantile must be finite and in (0, 1)") from exc
        if not np.isfinite(quantile) or not 0.0 < quantile < 1.0:
            raise ValueError(f"{symbol}: quantile must be finite and in (0, 1)")
        out[symbol] = quantile
    return out


def generate_registered_short_signals(
    frames: Mapping[str, pd.DataFrame],
    *,
    regime_id: str,
    quantiles: Mapping[str, float],
    embargo_bars: int,
    train_lookback_bars: int = TRAIN_LOOKBACK_BARS,
    calibration_bars: int = CALIBRATION_BARS,
    inference_bars: int = INFERENCE_BARS,
    step_bars: int = INFERENCE_BARS,
    final_inference_policy: str = "require_complete",
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Generate rolling, per-symbol H96 SHORT setup masks and fold evidence.

    Each fit cutoff is the start of a calibration interval. Training examples
    are drawn from the preceding lookback and are purged unless their labels
    are strictly available before that cutoff. A fixed model scores the next
    calibration interval; its preregistered per-symbol score quantile is then
    frozen for the subsequent inference interval only.

    A complete fold needs at least 40 eligible training and calibration rows.
    Undersized training/calibration folds always raise. An explicitly
    registered score_observed_prefix policy can score the available prefix of
    the last forecast window; it never shortens training or calibration.
    """
    index = _validate_frames(frames)
    symbols = sorted(frames)
    quantile_by_symbol = _validate_quantiles(symbols, quantiles)
    lookback = _positive_bar_count(train_lookback_bars, "train_lookback_bars")
    calibration = _positive_bar_count(calibration_bars, "calibration_bars")
    inference = _positive_bar_count(inference_bars, "inference_bars")
    step = _positive_bar_count(step_bars, "step_bars")
    embargo = _nonnegative_bar_count(embargo_bars, "embargo_bars")
    if final_inference_policy not in {"require_complete", "score_observed_prefix"}:
        raise ValueError("unsupported final_inference_policy")
    if not isinstance(regime_id, str) or not regime_id.strip():
        raise ValueError("regime_id must be a non-empty string")
    if step != inference:
        raise ValueError(
            "step_bars must equal inference_bars so rolling inference windows "
            "cannot overlap or leave unscored gaps"
        )

    fixed_parameters: dict[str, Any] = {
        "horizon_bars": HORIZON_BARS,
        "label_available_after_bars": LABEL_AVAILABILITY_BARS,
        "round_trip_cost_bps": ROUND_TRIP_COST_BPS,
        "train_lookback_bars": lookback,
        "calibration_bars": calibration,
        "inference_bars": inference,
        "step_bars": step,
        "embargo_bars": embargo,
        "minimum_train_rows": MIN_TRAIN_ROWS,
        "minimum_calibration_rows": MIN_CALIBRATION_ROWS,
        "model": "HistGradientBoostingRegressor",
        "model_parameters": dict(MODEL_PARAMETERS),
        "seed": MODEL_SEED,
        "feature_columns": list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"],
        "threshold_operator": "gte",
        "threshold_tie_policy": "include_all_scores_equal_to_threshold",
    }
    if final_inference_policy != "require_complete":
        fixed_parameters["final_inference_policy"] = final_inference_policy

    outputs: dict[str, pd.DataFrame] = {}
    evidence: list[dict[str, Any]] = []
    first_calibration_position = lookback
    fold_positions = range(
        first_calibration_position,
        (len(index) - calibration if final_inference_policy == "score_observed_prefix"
         else len(index) - calibration - inference + 1),
        step,
    )
    positions = list(fold_positions)
    if not positions:
        raise ValueError("no complete rolling calibration/inference fold is available")
    covered_end_pos = positions[-1] + calibration + inference
    if final_inference_policy == "require_complete" and covered_end_pos != len(index):
        raise ValueError(
            "rolling inference schedule leaves trailing bars unscored; "
            "register an evaluation scope ending on a complete inference boundary"
        )

    for symbol in symbols:
        frame = frames[symbol]
        x = _features(frame)
        source_context_available = (
            frame["context_available"].astype(bool)
            if "context_available" in frame.columns
            else pd.Series(True, index=index, dtype=bool)
        )
        feature_ready = (
            x.notna().all(axis=1) & source_context_available
        ).to_numpy(dtype=bool)
        labels, label_available_at = build_h96_short_labels(frame)
        regime_mask = frame["regime_id"].eq(regime_id).fillna(False).to_numpy(dtype=bool)
        output = frame.copy()
        output["setup"] = False
        output["context_available"] = source_context_available.astype(bool)

        for fold_number, calibration_start_pos in enumerate(positions, start=1):
            calibration_end_pos = calibration_start_pos + calibration
            inference_end_pos = min(calibration_end_pos + inference, len(index))
            fit_cutoff = index[calibration_start_pos]
            train_start_pos = max(0, calibration_start_pos - lookback)
            train_positions = np.arange(train_start_pos, calibration_start_pos)
            train_mask = (
                regime_mask[train_positions]
                & feature_ready[train_positions]
                & labels.iloc[train_positions].notna().to_numpy()
                & (
                    label_available_at.iloc[train_positions]
                    + pd.Timedelta(embargo, unit="h")
                ).lt(fit_cutoff).to_numpy()
            )
            selected_train_positions = train_positions[train_mask]
            if len(selected_train_positions) < MIN_TRAIN_ROWS:
                raise ValueError(
                    f"{symbol} fold {fold_number}: insufficient purged training rows "
                    f"({len(selected_train_positions)} < {MIN_TRAIN_ROWS})"
                )
            train_index = index[selected_train_positions]
            medians = x.loc[train_index].median().fillna(0.0)
            x_train = x.loc[train_index].fillna(medians).fillna(0.0)
            model = HistGradientBoostingRegressor(**MODEL_PARAMETERS)
            model.fit(x_train, labels.loc[train_index].to_numpy(dtype=float))

            calibration_positions = np.arange(calibration_start_pos, calibration_end_pos)
            calibration_regime_mask = (
                regime_mask[calibration_positions]
                & feature_ready[calibration_positions]
            )
            calibration_regime_positions = calibration_positions[calibration_regime_mask]
            if len(calibration_regime_positions) < MIN_CALIBRATION_ROWS:
                raise ValueError(
                    f"{symbol} fold {fold_number}: insufficient calibration rows "
                    f"({len(calibration_regime_positions)} < {MIN_CALIBRATION_ROWS})"
                )
            calibration_index = index[calibration_regime_positions]
            calibration_x = x.loc[calibration_index].fillna(medians).fillna(0.0)
            calibration_scores = pd.Series(model.predict(calibration_x), index=calibration_index, dtype=float)
            quantile = quantile_by_symbol[symbol]
            threshold = float(calibration_scores.quantile(quantile, interpolation="linear"))
            if not np.isfinite(threshold):
                raise ValueError(f"{symbol} fold {fold_number}: calibration threshold is not finite")

            inference_positions = np.arange(calibration_end_pos, inference_end_pos)
            inference_regime_positions = inference_positions[regime_mask[inference_positions]]
            incomplete_inference = inference_regime_positions[
                ~feature_ready[inference_regime_positions]
            ]
            output.loc[index[incomplete_inference], "context_available"] = False
            usable_inference_positions = inference_regime_positions[
                feature_ready[inference_regime_positions]
            ]
            inference_index = index[usable_inference_positions]
            if len(inference_index):
                inference_x = x.loc[inference_index].fillna(medians).fillna(0.0)
                inference_scores = model.predict(inference_x)
            else:
                inference_scores = np.empty(0, dtype=float)
            setup_values = inference_scores >= threshold
            output.loc[inference_index, "setup"] = setup_values.astype(bool)

            max_available = label_available_at.loc[train_index].max()
            inference_end_at = index[calibration_end_pos] + pd.Timedelta(inference, unit="h")
            observed_end_at = index[calibration_end_pos] + pd.Timedelta(
                inference_end_pos - calibration_end_pos, unit="h"
            )
            evidence.append(
                {
                    "symbol": symbol,
                    "regime_id": regime_id,
                    "fold": fold_number,
                    "training_rows": int(len(train_index)),
                    "training_interval": {
                        "start": index[train_start_pos].isoformat(),
                        "end_exclusive": fit_cutoff.isoformat(),
                    },
                    "training_max_label_available_at": max_available.isoformat(),
                    "training_max_label_available_at_plus_embargo": (
                        max_available + pd.Timedelta(embargo, unit="h")
                    ).isoformat(),
                    "fit_cutoff": fit_cutoff.isoformat(),
                    "calibration_interval": {
                        "start": index[calibration_start_pos].isoformat(),
                        "end_exclusive": index[calibration_end_pos].isoformat(),
                        "regime_rows": int(np.count_nonzero(regime_mask[calibration_positions])),
                        "rows": int(len(calibration_index)),
                        "feature_missing_regime_rows": int(
                            np.count_nonzero(
                                regime_mask[calibration_positions]
                                & ~feature_ready[calibration_positions]
                            )
                        ),
                    },
                    "quantile": quantile,
                    "threshold": threshold,
                    "calibration_threshold_tie_rows": int(
                        np.count_nonzero(calibration_scores.to_numpy() == threshold)
                    ),
                    "inference_threshold_tie_rows": int(
                        np.count_nonzero(inference_scores == threshold)
                    ),
                    "calibration_label_uses": "none",
                    "inference_interval": {
                        "start": index[calibration_end_pos].isoformat(),
                        "end_exclusive": inference_end_at.isoformat(),
                        "regime_rows": int(len(inference_regime_positions)),
                        "feature_rows": int(len(inference_index)),
                        "feature_unavailable_rows": int(len(incomplete_inference)),
                        "setup_rows": int(np.count_nonzero(setup_values)),
                        **({
                            "observed_end_exclusive": observed_end_at.isoformat(),
                            "observed_rows": int(inference_end_pos - calibration_end_pos),
                            "partial": observed_end_at < inference_end_at,
                        } if final_inference_policy == "score_observed_prefix" else {}),
                    },
                    "fixed_parameters": dict(fixed_parameters),
                }
            )

        outputs[symbol] = output

    return outputs, evidence
