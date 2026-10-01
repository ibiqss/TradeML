"""Independent execution-equivalence oracle for registered H96 SHORT masks.

This module deliberately rebuilds features, outcome availability, rolling
splits, model fitting, calibration thresholds, and full-index masks without
importing the production signal generator or its feature/label helpers. It
uses the repository-pinned scikit-learn estimator and the production model's
fixed parameters so the comparison isolates signal-pipeline implementation.

Agreement is execution-equivalence evidence only. It is not independent
economic validation, a governance result, shadow acceptance, or promotion.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


HORIZON_BARS = 96
LABEL_AVAILABLE_AFTER_BARS = HORIZON_BARS + 1
ROUND_TRIP_COST_BPS = 20.0

TRAIN_LOOKBACK_BARS = 365 * 24
CALIBRATION_BARS = 30 * 24
INFERENCE_BARS = 30 * 24
ROLL_STEP_BARS = INFERENCE_BARS
MIN_TRAIN_ROWS = 40
MIN_CALIBRATION_ROWS = 40

MODEL_PARAMETERS = {
    "max_iter": 180,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 5.0,
    "random_state": 20260901,
}

# These are the source ranker's input columns, restated here so this oracle
# does not depend on its implementation or import its feature builder.
BASE_FEATURE_COLUMNS = (
    "return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta",
    "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "large_delta_ratio_50k",
    "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean",
)
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + (
    "close_ema24_gap", "ema24_ema96_gap", "range_ratio",
)
REQUIRED_COLUMNS = (
    "open", "high", "low", "close", "volume", "ema24", "ema96",
    *BASE_FEATURE_COLUMNS, "regime_id",
)


def _independent_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Construct the fixed H96 feature matrix from raw input columns."""
    matrix = pd.DataFrame(index=frame.index)
    for column in BASE_FEATURE_COLUMNS:
        matrix[column] = pd.to_numeric(frame[column], errors="coerce")

    close = pd.to_numeric(frame["close"], errors="coerce")
    ema24 = pd.to_numeric(frame["ema24"], errors="coerce")
    ema96 = pd.to_numeric(frame["ema96"], errors="coerce")
    matrix["close_ema24_gap"] = close / ema24 - 1.0
    matrix["ema24_ema96_gap"] = ema24 / ema96 - 1.0
    matrix["range_ratio"] = matrix["range"] / matrix["range20_mean"].replace(0.0, np.nan)
    return matrix.replace([np.inf, -np.inf], np.nan)


def _independent_h96_labels(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Build net short labels and their fixed point-in-time availability."""
    opens = pd.to_numeric(frame["open"], errors="coerce")
    entry = opens.shift(-1)
    exit_price = opens.shift(-LABEL_AVAILABLE_AFTER_BARS)
    entry_values = entry.to_numpy(dtype=float)
    exit_values = exit_price.to_numpy(dtype=float)
    usable = (
        np.isfinite(entry_values)
        & np.isfinite(exit_values)
        & (entry_values > 0.0)
        & (exit_values > 0.0)
    )
    net_bps = (entry_values - exit_values) / entry_values * 10_000.0 - ROUND_TRIP_COST_BPS
    labels = pd.Series(net_bps, index=frame.index, dtype=float, name="net_short_return_bps")
    labels = labels.where(usable)
    availability = pd.Series(
        frame.index + pd.Timedelta(LABEL_AVAILABLE_AFTER_BARS, unit="h"),
        index=frame.index,
        name="label_available_at",
    )
    return labels, availability


def _eligible_training_positions(
    index: pd.DatetimeIndex,
    calibration_start_pos: int,
    regime_mask: np.ndarray,
    feature_ready: np.ndarray,
    labels: pd.Series,
    label_available_at: pd.Series,
    embargo_bars: int,
) -> np.ndarray:
    """Select the prior year after outcome-availability purge and embargo."""
    train_start = max(0, calibration_start_pos - TRAIN_LOOKBACK_BARS)
    candidates = np.arange(train_start, calibration_start_pos)
    available_before_cutoff = (
        label_available_at.iloc[candidates] + pd.Timedelta(embargo_bars, unit="h")
    ).lt(index[calibration_start_pos]).to_numpy(dtype=bool)
    eligible = (
        regime_mask[candidates]
        & feature_ready[candidates]
        & labels.iloc[candidates].notna().to_numpy(dtype=bool)
        & available_before_cutoff
    )
    return candidates[eligible]


def _validate_inputs(
    frames: Mapping[str, pd.DataFrame],
    regime_id: str,
    quantiles: Mapping[str, float],
    embargo_bars: int,
) -> tuple[list[str], pd.DatetimeIndex, dict[str, float]]:
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("frames must be a non-empty symbol-to-frame mapping")
    if any(not isinstance(symbol, str) or not symbol.strip() for symbol in frames):
        raise ValueError("symbols must be non-empty strings")
    if not isinstance(regime_id, str) or not regime_id.strip():
        raise ValueError("regime_id must be a non-empty string")
    if (
        isinstance(embargo_bars, (bool, np.bool_))
        or not isinstance(embargo_bars, (int, np.integer))
        or int(embargo_bars) < 0
    ):
        raise ValueError("embargo_bars must be a non-negative integer number of bars")

    symbols = sorted(frames)
    common_index: pd.DatetimeIndex | None = None
    for symbol in symbols:
        frame = frames[symbol]
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{symbol}: frame must be a non-empty DataFrame")
        if not frame.columns.is_unique:
            raise ValueError(f"{symbol}: duplicate column names are not allowed")
        absent = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
        if absent:
            raise ValueError(f"{symbol}: missing required columns: {', '.join(absent)}")
        if "setup" in frame.columns:
            raise ValueError(f"{symbol}: input already contains a setup column")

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
    if not isinstance(quantiles, Mapping) or set(quantiles) != set(symbols):
        raise ValueError("quantiles must provide exactly one preregistered value per symbol")
    normalized_quantiles: dict[str, float] = {}
    for symbol in symbols:
        raw = quantiles[symbol]
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"{symbol}: quantile must be finite and in (0, 1)")
        try:
            quantile = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{symbol}: quantile must be finite and in (0, 1)") from exc
        if not np.isfinite(quantile) or not 0.0 < quantile < 1.0:
            raise ValueError(f"{symbol}: quantile must be finite and in (0, 1)")
        normalized_quantiles[symbol] = quantile
    return symbols, common_index, normalized_quantiles


def generate_reference_short_signal_masks(
    frames: Mapping[str, pd.DataFrame],
    *,
    regime_id: str,
    quantiles: Mapping[str, float],
    embargo_bars: int,
    final_inference_policy: str = "require_complete",
) -> dict[str, pd.Series]:
    """Return an all-bar bool setup mask for each symbol on the fixed schedule.

    The schedule is one year of training, then 30 days of score calibration
    and 30 days of inference per fold; each next fold advances by 30 days.
    Training outcomes must be available strictly before the fit cutoff after
    applying the registered embargo. This implementation is intended only
    for exact execution comparison on raw bars.
    """
    symbols, index, quantile_by_symbol = _validate_inputs(
        frames, regime_id, quantiles, embargo_bars
    )
    if final_inference_policy not in {"require_complete", "score_observed_prefix"}:
        raise ValueError("unsupported final_inference_policy")
    fold_starts = list(
        range(
            TRAIN_LOOKBACK_BARS,
            (len(index) - CALIBRATION_BARS if final_inference_policy == "score_observed_prefix"
             else len(index) - CALIBRATION_BARS - INFERENCE_BARS + 1),
            ROLL_STEP_BARS,
        )
    )
    if not fold_starts:
        raise ValueError("no complete rolling calibration/inference fold is available")
    final_covered_pos = fold_starts[-1] + CALIBRATION_BARS + INFERENCE_BARS
    if final_inference_policy == "require_complete" and final_covered_pos != len(index):
        raise ValueError("rolling inference schedule leaves trailing bars unscored")

    masks: dict[str, pd.Series] = {}
    for symbol in symbols:
        frame = frames[symbol]
        features = _independent_features(frame)
        source_context_available = (
            frame["context_available"].fillna(False).astype(bool)
            if "context_available" in frame.columns
            else pd.Series(True, index=index, dtype=bool)
        )
        feature_ready = (
            features.notna().all(axis=1) & source_context_available
        ).to_numpy(dtype=bool)
        labels, label_available_at = _independent_h96_labels(frame)
        regime_mask = frame["regime_id"].eq(regime_id).fillna(False).to_numpy(dtype=bool)
        setup = np.zeros(len(index), dtype=bool)

        for calibration_start in fold_starts:
            calibration_end = calibration_start + CALIBRATION_BARS
            inference_end = min(calibration_end + INFERENCE_BARS, len(index))
            cutoff = index[calibration_start]
            train_positions = _eligible_training_positions(
                index,
                calibration_start,
                regime_mask,
                feature_ready,
                labels,
                label_available_at,
                int(embargo_bars),
            )
            if len(train_positions) < MIN_TRAIN_ROWS:
                raise ValueError(
                    f"{symbol}: insufficient purged training rows "
                    f"({len(train_positions)} < {MIN_TRAIN_ROWS})"
                )

            train_index = index[train_positions]
            medians = features.loc[train_index].median().fillna(0.0)
            train_matrix = features.loc[train_index].fillna(medians).fillna(0.0)
            estimator = HistGradientBoostingRegressor(**MODEL_PARAMETERS)
            estimator.fit(train_matrix, labels.loc[train_index].to_numpy(dtype=float))

            calibration_positions = np.arange(calibration_start, calibration_end)
            calibration_usable = (
                regime_mask[calibration_positions] & feature_ready[calibration_positions]
            )
            selected_calibration = calibration_positions[calibration_usable]
            if len(selected_calibration) < MIN_CALIBRATION_ROWS:
                raise ValueError(
                    f"{symbol}: insufficient calibration rows "
                    f"({len(selected_calibration)} < {MIN_CALIBRATION_ROWS})"
                )
            calibration_index = index[selected_calibration]
            calibration_matrix = features.loc[calibration_index].fillna(medians).fillna(0.0)
            calibration_scores = pd.Series(
                estimator.predict(calibration_matrix), index=calibration_index, dtype=float
            )
            threshold = float(
                calibration_scores.quantile(
                    quantile_by_symbol[symbol], interpolation="linear"
                )
            )
            if not np.isfinite(threshold):
                raise ValueError(f"{symbol}: calibration threshold is not finite")

            inference_positions = np.arange(calibration_end, inference_end)
            selected_inference = inference_positions[
                regime_mask[inference_positions] & feature_ready[inference_positions]
            ]
            inference_index = index[selected_inference]
            inference_matrix = features.loc[inference_index].fillna(medians).fillna(0.0)
            scores = estimator.predict(inference_matrix) if len(inference_index) else np.empty(0)
            setup[selected_inference] = scores >= threshold

        masks[symbol] = pd.Series(setup, index=index, dtype=bool, name="setup")
    return masks
